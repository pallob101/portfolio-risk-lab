"""Generate examples/sample_universe.csv: synthetic daily prices for four assets.

The data is simulated (not real market data) so the repo has no licensing issues and
results are reproducible. Three years of correlated daily log returns are drawn with a
calm regime followed by a stressed one (volatility up, correlations up), which gives
the VaR backtest something to catch.

    python examples/make_universe.py
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np

ASSETS = ["EQUITY", "INTL", "BONDS", "GOLD"]
MU = np.array([0.08, 0.06, 0.03, 0.04]) / 252           # annual drift -> daily
VOL_CALM = np.array([0.15, 0.17, 0.05, 0.14]) / np.sqrt(252)
VOL_STRESS = VOL_CALM * np.array([2.2, 2.3, 1.5, 1.4])
CORR_CALM = np.array([
    [1.0, 0.8, -0.2, 0.05],
    [0.8, 1.0, -0.1, 0.10],
    [-0.2, -0.1, 1.0, 0.20],
    [0.05, 0.10, 0.20, 1.0],
])
CORR_STRESS = np.array([
    [1.0, 0.9, 0.1, 0.0],
    [0.9, 1.0, 0.15, 0.05],
    [0.1, 0.15, 1.0, 0.25],
    [0.0, 0.05, 0.25, 1.0],
])
N_CALM, N_STRESS = 560, 196


def business_days(start: date, n: int) -> list[str]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def simulate(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    blocks = []
    for n, vol, corr in ((N_CALM, VOL_CALM, CORR_CALM), (N_STRESS, VOL_STRESS, CORR_STRESS)):
        cov = corr * np.outer(vol, vol)
        # Student-t(5) shocks scaled to unit variance for fat tails
        z = rng.standard_t(5, size=(n, len(ASSETS))) * np.sqrt(3 / 5)
        blocks.append(MU - 0.5 * vol**2 + z @ np.linalg.cholesky(cov).T)
    log_r = np.vstack(blocks)
    return 100.0 * np.exp(np.vstack([np.zeros(len(ASSETS)), np.cumsum(log_r, axis=0)]))


def main() -> None:
    prices = simulate()
    dates = business_days(date(2023, 1, 2), prices.shape[0])
    out = Path(__file__).with_name("sample_universe.csv")
    with out.open("w") as fh:
        fh.write("date," + ",".join(ASSETS) + "\n")
        for d, row in zip(dates, prices):
            fh.write(d + "," + ",".join(f"{p:.4f}" for p in row) + "\n")
    print(f"wrote {out} ({prices.shape[0]} rows)")


if __name__ == "__main__":
    main()
