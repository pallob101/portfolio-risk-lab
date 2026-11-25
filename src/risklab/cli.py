"""`risklab report prices.csv` — print a risk report for a price column."""

from __future__ import annotations

import argparse
import csv
import sys

from . import metrics as m
from . import var as v


def load_prices(path: str, column: str | None = None) -> list[float]:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"{path}: no rows")
    cols = list(rows[0].keys())
    col = column or next((c for c in cols if c.lower() in ("adj close", "adj_close", "close", "price")), None)
    if col is None or col not in cols:
        raise SystemExit(f"{path}: no price column (have {cols}); pass --column")
    try:
        return [float(r[col]) for r in rows]
    except ValueError as e:
        raise SystemExit(f"{path}: non-numeric value in column {col!r}: {e}") from e


def report(prices: list[float], periods: int = m.TRADING_DAYS, confidence: float = 0.95) -> dict[str, float]:
    r = m.simple_returns(prices)
    return {
        "periods": float(r.size),
        "total_return": float(m.cumulative_returns(r)[-1]),
        "annual_return": m.annualized_return(r, periods),
        "annual_volatility": m.annualized_volatility(r, periods),
        "sharpe": m.sharpe_ratio(r, periods=periods),
        "sortino": m.sortino_ratio(r, periods=periods),
        "max_drawdown": m.max_drawdown(r),
        "calmar": m.calmar_ratio(r, periods),
        f"var_{int(confidence * 100)}": v.historical_var(r, confidence),
        f"cvar_{int(confidence * 100)}": v.cvar(r, confidence),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="risklab")
    sub = p.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("report", help="risk report for a CSV of prices")
    rp.add_argument("csv")
    rp.add_argument("--column")
    rp.add_argument("--periods", type=int, default=m.TRADING_DAYS)
    rp.add_argument("--confidence", type=float, default=0.95)
    a = p.parse_args(argv)
    for k, val in report(load_prices(a.csv, a.column), a.periods, a.confidence).items():
        print(f"{k:>18}: {val:.4f}" if k != "periods" else f"{k:>18}: {int(val)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
