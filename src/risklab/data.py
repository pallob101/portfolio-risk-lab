"""Loading price tables from CSV and turning CLI weight specs into weight vectors.

A price table is a "wide" CSV: one date column, then one price column per asset::

    date,EQUITY,BONDS,GOLD
    2024-01-02,100.0,100.0,100.0
    ...

Blank cells (an asset not trading that day, or listed later) are forward-filled;
leading rows where any asset has no price yet are dropped.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass

import numpy as np

from . import optimize as opt
from . import portfolio as pf
from .metrics import TRADING_DAYS

DATE_NAMES = ("date", "datetime", "time", "timestamp", "day")


@dataclass(frozen=True)
class PriceTable:
    """Aligned price matrix with its dates and asset names, as read by :func:`load_price_table`."""
    dates: list[str]
    assets: list[str]
    prices: np.ndarray  # (periods, assets)
    dropped_rows: int = 0  # leading rows dropped because some asset had no price yet

    def returns(self) -> np.ndarray:
        """Simple returns, shaped (periods - 1, assets)."""
        return self.prices[1:] / self.prices[:-1] - 1.0


def load_price_table(path: str, assets: list[str] | None = None) -> PriceTable:
    """Read a wide CSV of prices. ``assets`` selects (and orders) a subset of columns."""
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        try:
            header = [h.strip() for h in next(reader)]
        except StopIteration:
            raise ValueError(f"{path}: empty file") from None
        rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        raise ValueError(f"{path}: no data rows")

    date_idx = next((i for i, h in enumerate(header) if h.lower() in DATE_NAMES), None)
    candidates = [h for i, h in enumerate(header) if i != date_idx and h]
    if assets is None:
        assets = candidates
    missing = [a for a in assets if a not in candidates]
    if missing:
        raise ValueError(f"{path}: unknown asset column(s) {missing}; have {candidates}")
    if not assets:
        raise ValueError(f"{path}: no asset columns")
    cols = [header.index(a) for a in assets]

    values = np.full((len(rows), len(assets)), np.nan)
    for r, row in enumerate(rows):
        if len(row) < len(header):
            row = row + [""] * (len(header) - len(row))
        for c, idx in enumerate(cols):
            cell = row[idx].strip()
            if cell == "":
                continue
            try:
                values[r, c] = float(cell)
            except ValueError:
                raise ValueError(f"{path}: line {r + 2}, column {assets[c]!r}: not a number: {cell!r}") from None
    if np.any(values[~np.isnan(values)] <= 0):
        raise ValueError(f"{path}: prices must be positive")

    # forward-fill gaps, then drop leading rows that still have holes
    for c in range(values.shape[1]):
        col = values[:, c]
        valid = ~np.isnan(col)
        if not valid.any():
            raise ValueError(f"{path}: column {assets[c]!r} has no prices")
        # index of the last valid observation at or before each row (0 before the first)
        last = np.maximum.accumulate(np.where(valid, np.arange(col.size), 0))
        filled = col[last]
        filled[: int(np.argmax(valid))] = np.nan  # nothing to carry forward yet
        values[:, c] = filled
    complete = ~np.isnan(values).any(axis=1)
    first = int(np.argmax(complete))
    values = values[first:]
    if values.shape[0] < 3:
        raise ValueError(f"{path}: need at least 3 rows with prices for every asset")

    dates = [row[date_idx].strip() if date_idx is not None else str(i) for i, row in enumerate(rows)][first:]
    return PriceTable(dates=dates, assets=list(assets), prices=values, dropped_rows=first)


STRATEGIES = ("equal", "min-variance", "max-sharpe", "risk-parity")


def resolve_weights(spec: str, assets: list[str], returns: np.ndarray,
                    risk_free: float = 0.0, shrink: bool = False,
                    periods: int = TRADING_DAYS) -> np.ndarray:
    """Turn a weight spec into a weight vector aligned with ``assets``.

    ``spec`` is either a strategy name (``equal``, ``min-variance``, ``max-sharpe``,
    ``risk-parity``, all long-only and estimated from ``returns``) or explicit
    weights: ``"A=0.6,B=0.4"`` by name, or ``"0.6,0.4"`` in column order. Explicit
    weights must be finite; they are used as given (not renormalized), so a 0.9 total
    means 10% cash.
    """
    spec = spec.strip()
    n = len(assets)
    if spec in STRATEGIES:
        if spec == "equal":
            return np.full(n, 1.0 / n)
        cov = pf.ledoit_wolf_covariance(returns)[0] if shrink else pf.sample_covariance(returns)
        cov = cov * periods
        if spec == "min-variance":
            return opt.min_variance_weights(cov)
        if spec == "risk-parity":
            return opt.risk_parity_weights(cov)
        mu = returns.mean(axis=0) * periods
        return opt.max_sharpe_weights(mu, cov, risk_free=risk_free)

    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        raise ValueError("empty weights")
    if all("=" in p for p in parts):
        w = np.zeros(n)
        seen = set()
        for p in parts:
            name, val = (s.strip() for s in p.split("=", 1))
            if name not in assets:
                raise ValueError(f"unknown asset {name!r} in weights; have {assets}")
            if name in seen:
                raise ValueError(f"asset {name!r} given twice in weights")
            seen.add(name)
            w[assets.index(name)] = _number(val)
        return w
    if any("=" in p for p in parts):
        raise ValueError("mix of named and positional weights")
    if len(parts) != n:
        raise ValueError(f"got {len(parts)} weights for {n} assets {assets}")
    return np.array([_number(p) for p in parts])


def _number(text: str) -> float:
    try:
        x = float(text)
    except ValueError:
        raise ValueError(f"not a number in weights: {text!r}") from None
    if not np.isfinite(x):
        raise ValueError(f"weight must be finite, got {text!r}")
    return x
