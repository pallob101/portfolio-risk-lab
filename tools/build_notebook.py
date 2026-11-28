"""Build and execute examples/walkthrough.ipynb.

    pip install nbformat nbclient ipykernel
    python tools/build_notebook.py              # write and execute (stores outputs)
    python tools/build_notebook.py --no-execute # write cells only

The cells live here so the notebook diff stays reviewable. ``tests/test_notebook.py``
runs every code cell without Jupyter, so the walkthrough can't silently break.
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "examples" / "walkthrough.ipynb"

CELLS: list[tuple[str, str]] = [
    ("md", """# portfolio-risk-lab walkthrough

A tour of the library on `sample_universe.csv`: a synthetic 4-asset universe (equities,
international equities, bonds, gold) with three years of daily prices. The first two years
are calm; the last year is a stressed regime with higher volatility and correlation. That
shift is what makes the risk models disagree, which is the interesting part.

Run it from the `examples/` folder after `pip install -e ".[plot]"`."""),
    ("code", """import numpy as np
import matplotlib.pyplot as plt

import risklab
from risklab import data, optimize as opt, portfolio as pf
from risklab import backtest_var, portfolio_mc_var, max_drawdown, sharpe_ratio

np.set_printoptions(precision=4, suppress=True)
print("risklab", risklab.__version__)"""),
    ("md", """## 1. Load prices

`load_price_table` reads a wide CSV (a date column, one price column per asset),
forward-fills gaps and drops leading rows until every asset has a price."""),
    ("code", """table = data.load_price_table("sample_universe.csv")
rets = table.returns()
print(table.assets, rets.shape, f"{table.dates[0]} -> {table.dates[-1]}")

for name, col in zip(table.assets, rets.T):
    print(f"{name:7s} ann.vol {col.std(ddof=1) * np.sqrt(252):6.2%}  "
          f"max DD {max_drawdown(col):6.2%}  Sharpe {sharpe_ratio(col, 0.02):5.2f}")"""),
    ("md", """## 2. Covariance: sample vs Ledoit-Wolf

With four assets the sample covariance is fine, but shrinkage matters as the asset count
grows relative to history. Ledoit-Wolf picks the shrinkage intensity from the data."""),
    ("code", """sample = pf.sample_covariance(rets)
shrunk, delta = pf.ledoit_wolf_covariance(rets)
print(f"shrinkage intensity: {delta:.4f}")
print("condition number  sample:", round(np.linalg.cond(sample), 1),
      " shrunk:", round(np.linalg.cond(shrunk), 1))

vols = np.sqrt(np.diag(sample))
print("correlation:\\n", sample / np.outer(vols, vols))"""),
    ("md", """## 3. Allocations

Long-only min-variance and max-Sharpe come from an exact active-set QP; risk parity from
coordinate descent. Risk contributions show *where* each portfolio's volatility comes from:
a 25/25/25/25 portfolio is equal in dollars, not in risk."""),
    ("code", """mu = rets.mean(axis=0) * 252
cov = shrunk * 252
strategies = {
    "equal": np.full(len(table.assets), 1 / len(table.assets)),
    "min-variance": opt.min_variance_weights(cov),
    "max-sharpe": opt.max_sharpe_weights(mu, cov, risk_free=0.02),
    "risk-parity": opt.risk_parity_weights(cov),
}
print(f"{'':13s}" + "".join(f"{a:>8s}" for a in table.assets) + "    vol   risk share")
for name, w in strategies.items():
    rc = pf.risk_contributions(cov, w)
    print(f"{name:13s}" + "".join(f"{x:8.3f}" for x in w)
          + f"  {np.sqrt(w @ cov @ w):5.1%}  " + " ".join(f"{x:.2f}" for x in rc))"""),
    ("code", """frontier = opt.efficient_frontier(mu, cov, n_points=30)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot([p.volatility for p in frontier], [p.target_return for p in frontier], label="efficient frontier")
for name, w in strategies.items():
    ax.scatter(np.sqrt(w @ cov @ w), mu @ w, label=name, zorder=3)
ax.set_xlabel("annual volatility"); ax.set_ylabel("annual expected return")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
plt.show()"""),
    ("md", """## 4. Value at Risk three ways

For a 60/40 equity/bond portfolio: 1-day parametric and historical VaR, then 10-day
Monte Carlo VaR from a correlated normal model and from a joint block bootstrap. The
bootstrap keeps the fat tails and the stressed-regime correlation that the normal model
smooths away."""),
    ("code", """w = data.resolve_weights("EQUITY=0.6,BONDS=0.4", table.assets, rets)
print("weights:", {a: round(float(x), 2) for a, x in zip(table.assets, w)})
print(f"1-day 99% parametric VaR {pf.parametric_portfolio_var(rets, w, 0.99):.3%}")
print(f"1-day 99% historical VaR {pf.historical_portfolio_var(rets, w, 0.99):.3%}  "
      f"CVaR {pf.historical_portfolio_cvar(rets, w, 0.99):.3%}")
for method in ("normal", "bootstrap"):
    res = portfolio_mc_var(rets, w, 0.99, horizon=10, n_sims=50_000, method=method,
                           block_size=5, seed=7)
    print(f"10-day 99% MC VaR ({method:9s}) {res.var:.3%}  ES {res.cvar:.3%}  s.e. {res.std_error:.3%}")"""),
    ("md", """## 5. Backtest the VaR models

Roll each model through history with a 250-day window (forecast for day *t* uses data up
to *t-1*) and count exceptions. Kupiec tests the exception rate, Christoffersen tests
whether exceptions cluster, and the Basel traffic light scores the count."""),
    ("code", """port = pf.portfolio_returns(rets, w)
results = {m: backtest_var(port, window=250, confidence=0.99, model=m)
           for m in ("historical", "parametric")}
for m, res in results.items():
    s = res.summary()
    print(f"{m:10s} exceptions {s['exceptions']:3d}/{s['observations']}  "
          f"kupiec p {s['kupiec_p']:.4f}  independence p {s['independence_p']:.4f}  zone {s['zone']}")"""),
    ("code", """realized = port[250:]
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(realized, lw=0.6, color="0.4", label="daily P&L")
for (m, res), marker in zip(results.items(), ("o", "x")):
    line, = ax.plot(-res.forecasts, lw=1, label=f"{m} 99% VaR")
    hit = np.flatnonzero(res.hits)
    style = {"facecolors": "none", "edgecolors": line.get_color()} if marker == "o" else {"color": line.get_color()}
    ax.scatter(hit, realized[hit], s=40, marker=marker, zorder=3, label=f"{m} exceptions", **style)
ax.set_xlabel("days after the first 250"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
plt.show()"""),
    ("md", """## Takeaways

- Both models are in the yellow zone because the stressed final year breaks the calm-period
  estimates; the Gaussian model is rejected outright and its exceptions cluster.
- The bootstrap Monte Carlo VaR sits above the normal one for the same portfolio: the
  difference is tail shape, not volatility.
- Next steps a risk desk would take: a shorter or EWMA-weighted window, or filtered
  historical simulation, then rerun the same backtest to see if they fix the coverage.

The same numbers are available from the shell: `risklab portfolio`, `risklab optimize`
and `risklab backtest` (see the README)."""),
]


def build(execute: bool = True) -> Path:
    import nbformat

    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.cells = [nbformat.v4.new_markdown_cell(src) if kind == "md" else nbformat.v4.new_code_cell(src)
                for kind, src in CELLS]
    for i, cell in enumerate(nb.cells):
        cell["id"] = f"cell-{i:02d}"  # deterministic ids instead of random ones
    if execute:
        from nbclient import NotebookClient

        NotebookClient(nb, timeout=300, kernel_name="python3",
                       resources={"metadata": {"path": str(OUT.parent)}}).execute()
        for cell in nb.cells:  # keep diffs stable between runs
            cell.get("metadata", {}).pop("execution", None)
    nbformat.write(nb, OUT)
    return OUT


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="build examples/walkthrough.ipynb")
    ap.add_argument("--no-execute", action="store_true")
    print("wrote", build(execute=not ap.parse_args().no_execute).relative_to(ROOT))
