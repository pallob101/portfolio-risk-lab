# PROJECT_LOG — portfolio-risk-lab

## Goal
A tested, documented portfolio risk toolkit (library + CLI) that shows quantitative
finance and clean Python engineering: single-asset and multi-asset risk metrics,
portfolio optimization, a Monte Carlo VaR engine and a backtest of VaR models.

## Roadmap
- [x] Day 1 — core return/risk metrics, historical/parametric VaR, CVaR, CLI report, tests
- [x] Day 2 — multi-asset: covariance (sample + Ledoit-Wolf shrinkage), portfolio VaR, risk contributions
- [ ] Day 3 — optimization: min-variance, max-Sharpe (long-only), risk parity
- [ ] Day 4 — Monte Carlo VaR (GBM + bootstrap) and VaR backtesting (Kupiec POF test)
- [ ] Day 5 — CLI for multi-asset CSVs, charts (matplotlib, optional), CI workflow
- [ ] Day 6 — polish: docs, example notebook, packaging; mark finished

## Daily log
- 2026-11-25: package skeleton; `metrics.py` (returns, annualized return/vol, Sharpe,
  Sortino, drawdowns, Calmar), `var.py` (historical/parametric VaR, CVaR),
  `risklab report` CLI, sample data, 25 passing tests. Next: day 2.
- 2026-11-26: `portfolio.py` — sample and Ledoit-Wolf covariance, portfolio returns/vol,
  parametric + historical portfolio VaR/CVaR, Euler risk contributions, diversification
  ratio; 13 new tests (38 total). Next: day 3 optimization.

## Repo
Temporarily on branch `new-project/portfolio-risk-lab` of pallob101/true-picks until
pallob101/portfolio-risk-lab exists and is attached.
