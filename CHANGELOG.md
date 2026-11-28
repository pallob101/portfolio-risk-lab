# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-11-28

First stable release. The public API is everything documented in
[docs/API.md](docs/API.md).

### Added
- `examples/walkthrough.ipynb`: executed end-to-end tour (data loading, covariance
  shrinkage, allocations and risk contributions, efficient frontier, three VaR methods,
  VaR backtest with exceptions plotted), built from `tools/build_notebook.py` and run in
  the test suite.
- `docs/API.md`: API reference generated from docstrings by `tools/gen_api_docs.py`; a
  test fails if it is stale or if any public name lacks a docstring.
- `risklab --version`, `py.typed` marker, MIT license, package metadata.
- CI builds the sdist and wheel and smoke-tests the installed wheel outside the repo.

### Changed
- Version is single-sourced from `risklab.__version__`.

## [0.1.0] - 2026-11-27

Development milestones, built day by day (see [PROJECT_LOG.md](PROJECT_LOG.md)):

- Risk metrics: returns, annualized return and volatility, Sharpe, Sortino, drawdowns,
  Calmar; historical and parametric VaR, CVaR; `risklab report`.
- Multi-asset risk: sample and Ledoit-Wolf covariance, portfolio VaR/CVaR, Euler risk
  contributions, diversification ratio.
- Optimization without SciPy: exact active-set QP for long-only min-variance, max-Sharpe
  and the efficient frontier; risk parity and risk budgeting.
- Monte Carlo VaR (GBM, moving-block bootstrap, correlated multi-asset) with quantile
  standard errors; rolling VaR backtests with Kupiec, Christoffersen, conditional coverage
  and the Basel traffic light.
- Wide multi-asset CSV loader, weight specs, `risklab portfolio | optimize | backtest`
  with `--json` and optional matplotlib charts; CI on Python 3.10-3.13.
