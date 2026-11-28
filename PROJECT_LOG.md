# PROJECT_LOG — portfolio-risk-lab

## Status
Finished: v1.0.0 released 2026-11-28. Works end to end, 133 passing tests, README with
setup and demo, API reference, executed notebook.

## Goal
A tested, documented portfolio risk toolkit (library + CLI) that shows quantitative
finance and clean Python engineering: single-asset and multi-asset risk metrics,
portfolio optimization, a Monte Carlo VaR engine and a backtest of VaR models.

## Roadmap
- [x] Day 1 — core return/risk metrics, historical/parametric VaR, CVaR, CLI report, tests
- [x] Day 2 — multi-asset: covariance (sample + Ledoit-Wolf shrinkage), portfolio VaR, risk contributions
- [x] Day 3 — optimization: min-variance, max-Sharpe (long-only), risk parity, efficient frontier
- [x] Day 4 — Monte Carlo VaR (GBM + bootstrap) and VaR backtesting (Kupiec POF test)
- [x] Day 5 — CLI for multi-asset CSVs, charts (matplotlib, optional), CI workflow
- [x] Day 6 — polish: docs, example notebook, packaging; mark finished

## Daily log
- 2026-11-25: package skeleton; `metrics.py` (returns, annualized return/vol, Sharpe,
  Sortino, drawdowns, Calmar), `var.py` (historical/parametric VaR, CVaR),
  `risklab report` CLI, sample data, 25 passing tests. Next: day 2.
- 2026-11-26: `portfolio.py` — sample and Ledoit-Wolf covariance, portfolio returns/vol,
  parametric + historical portfolio VaR/CVaR, Euler risk contributions, diversification
  ratio; 13 new tests (38 total). Next: day 3 optimization.
- 2026-11-26 (second run): `optimize.py` — exact active-set QP for long-only problems,
  min-variance and max-Sharpe (long-only and closed-form), risk parity with custom risk
  budgets, long-only efficient frontier; 20 new tests incl. brute-force simplex grids and
  KKT checks (58 total). Next: day 4 Monte Carlo VaR and Kupiec backtest.
- 2026-11-26 (third run): `montecarlo.py` — GBM, moving-block bootstrap and correlated
  multi-asset (MVN via eigen root, or joint bootstrap) Monte Carlo VaR/ES over multi-day
  horizons, with quantile standard errors; `backtest.py` — look-ahead-free rolling VaR,
  Kupiec POF, Christoffersen independence, conditional coverage and Basel traffic light,
  closed-form chi-square/binomial tails (no SciPy). 34 new tests (92 total). Next: day 5
  multi-asset CSV CLI (`risklab portfolio`, `risklab backtest`), optional charts, CI.
- 2026-11-27: `data.py` — wide price-table loader (forward-fill, late listings, asset
  subsets, clear errors) and weight specs (strategy names, named or positional weights);
  `risklab portfolio | optimize | backtest` with table or `--json` output; `plots.py`
  (optional matplotlib: growth/drawdown, VaR backtest with exceptions, efficient frontier);
  synthetic 4-asset regime-switching sample universe; GitHub Actions CI over Python
  3.10-3.13 with and without matplotlib. 29 new tests (121 total). Next: day 6 polish
  (example notebook, API reference in README, version 1.0.0, mark finished).
- 2026-11-28: docstrings on every public name; `tools/gen_api_docs.py` generates
  `docs/API.md` (deterministic, wrapped signatures) and a test fails if it is stale or a
  docstring is missing; `examples/walkthrough.ipynb` built and executed from
  `tools/build_notebook.py`, with a test that runs every cell and one that checks the
  notebook matches its builder; version single-sourced, `risklab --version`, `py.typed`,
  MIT license, metadata; CI adds a notebook job (real kernel) and a package job (build
  sdist/wheel, install in a clean venv, smoke-test); v1.0.0 with CHANGELOG; README with
  feature summary, API table, layout and dev workflow. 12 new tests (133 total).
  Project finished. Next project: `vector-search-lab` (approximate nearest-neighbour search
  from scratch: HNSW and IVF-PQ in Python + NumPy, with recall/latency benchmarks), in
  pallob101/vector-search-lab, or branch new-project/vector-search-lab in true-picks until
  that repo exists.

## Repo
https://github.com/pallob101/portfolio-risk-lab (moved from a temporary branch in pallob101/true-picks on 2026-11-27).
