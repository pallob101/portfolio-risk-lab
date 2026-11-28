# portfolio-risk-lab

Portfolio risk analytics in plain Python + NumPy: returns, drawdowns, Value at Risk,
expected shortfall, risk-adjusted performance, portfolio optimization, Monte Carlo VaR and
VaR backtesting, with a small CLI.

[![CI](https://github.com/pallob101/portfolio-risk-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/pallob101/portfolio-risk-lab/actions/workflows/ci.yml)

> Status: **v1.0.0, finished.** 133 tests, CI on Python 3.10-3.13, NumPy as the only
> runtime dependency. Full API: [docs/API.md](docs/API.md). Guided tour:
> [examples/walkthrough.ipynb](examples/walkthrough.ipynb). History: [CHANGELOG.md](CHANGELOG.md)
> and the day-by-day [PROJECT_LOG.md](PROJECT_LOG.md).

**What's inside**

- Single-asset metrics: returns, annualized return/volatility, Sharpe, Sortino, drawdowns, Calmar.
- VaR and expected shortfall: historical, parametric, Monte Carlo (GBM, block bootstrap,
  correlated multi-asset) with standard errors on the simulated quantile.
- Multi-asset risk: Ledoit-Wolf shrinkage, Euler risk contributions, diversification ratio.
- Optimization without SciPy: an exact active-set QP for long-only min-variance, max-Sharpe
  and the efficient frontier; risk parity and custom risk budgets.
- VaR backtesting: look-ahead-free rolling forecasts, Kupiec, Christoffersen, conditional
  coverage and the Basel traffic light, with closed-form chi-square and binomial tails.
- A CLI over wide price CSVs with table or JSON output and optional charts.

## Install

```bash
git clone https://github.com/pallob101/portfolio-risk-lab && cd portfolio-risk-lab
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,plot]"   # plot = optional matplotlib charts
pytest
risklab --version
```

## Walkthrough notebook

[`examples/walkthrough.ipynb`](examples/walkthrough.ipynb) is committed with its outputs, so
GitHub renders it. It loads the sample universe, compares sample and shrunk covariance,
builds four allocations and shows where each one's risk comes from, plots the efficient
frontier, computes VaR three ways for a 60/40 portfolio, and backtests the VaR models with
the exceptions plotted. To run it yourself:

```bash
pip install -e ".[notebook]"
cd examples && jupyter notebook walkthrough.ipynb   # or: python tools/build_notebook.py
```

## Demo

```bash
risklab report examples/sample_prices.csv
```

```
           periods: 504
      total_return: 0.1789
     annual_return: 0.0858
 annual_volatility: 0.1919
            sharpe: 0.5247
           sortino: 0.7587
      max_drawdown: 0.3326
            calmar: 0.2579
            var_95: 0.0189
           cvar_95: 0.0251
```

Any CSV with a `close` / `adj close` / `price` column works; use `--column` otherwise.

## Multi-asset CLI

Commands take a wide CSV: a date column, then one price column per asset. Blank cells are
forward-filled, and leading rows before every asset has a price are dropped.
`examples/sample_universe.csv` is synthetic (3 years, 4 assets, a calm regime followed by a
stressed one; regenerate with `python examples/make_universe.py`).

```bash
risklab portfolio examples/sample_universe.csv --weights risk-parity --confidence 0.99 --shrink
risklab optimize  examples/sample_universe.csv --risk-free 0.02 --plot frontier.png
risklab backtest  examples/sample_universe.csv --weights EQUITY=0.6,BONDS=0.4 --plot backtest.png
```

`--weights` takes `equal`, `min-variance`, `max-sharpe`, `risk-parity` (long-only, estimated
from the file), `EQUITY=0.6,BONDS=0.4` by name, or `0.25,0.25,0.25,0.25` in column order.
Explicit weights are not renormalized. Every command has `--json`, `--assets` to pick
columns, and `--shrink` for Ledoit-Wolf covariance.

```
$ risklab optimize examples/sample_universe.csv --risk-free 0.02
strategy      EQUITY    INTL   BONDS    GOLD  exp_return  ann_vol   sharpe
------------  ------  ------  ------  ------  ----------  -------  -------
equal         0.2500  0.2500  0.2500  0.2500      0.0195   0.1186  -0.0045
min-variance  0.0738  0.0000  0.8540  0.0721      0.0147   0.0564  -0.0945
max-sharpe    1.0000  0.0000  0.0000  0.0000      0.1095   0.2001   0.4474
risk-parity   0.1321  0.1033  0.5443  0.2203      0.0051   0.0736  -0.2024

$ risklab backtest examples/sample_universe.csv --weights EQUITY=0.6,BONDS=0.4
model       observations  exceptions  exception_rate  expected_rate  kupiec_p  independence_p  cond_coverage_p    zone
----------  ------------  ----------  --------------  -------------  --------  --------------  ---------------  ------
historical           506          10          0.0198         0.0100    0.0515          0.5250           0.1226  yellow
parametric           506          13          0.0257         0.0100    0.0030          0.0385           0.0015  yellow
```

The stressed regime at the end of the sample pushes both models into the yellow zone; the
Gaussian model is rejected outright (Kupiec p = 0.003) and its exceptions cluster
(independence p = 0.04), the fat-tail failure the backtest is there to catch.

![VaR backtest](docs/backtest.png)

![Efficient frontier](docs/frontier.png)

`portfolio` reports per-asset weight, return, volatility and share of risk, then portfolio
return, volatility, Sharpe, max drawdown, diversification ratio, 1-day parametric and
historical VaR/CVaR, and a multi-day Monte Carlo VaR/ES (`--horizon`, default 10). The 1-day
figures assume constant weights; the Monte Carlo figure is buy-and-hold over the horizon.

## Library

```python
from risklab import simple_returns, sharpe_ratio, max_drawdown, historical_var, cvar

r = simple_returns(prices)
sharpe_ratio(r, risk_free=0.04)   # annual risk-free rate
max_drawdown(r)                   # 0.33 = 33% peak-to-trough
historical_var(r, 0.99), cvar(r, 0.99)
```

Conventions: returns are periodic (daily by default, `periods=252`); losses (VaR, CVaR,
drawdown) are positive fractions.

## Metrics

| Function | Definition |
|---|---|
| `annualized_return` | geometric: `prod(1+r)^(periods/n) - 1` |
| `annualized_volatility` | sample std × √periods |
| `sharpe_ratio` | mean excess / std × √periods |
| `sortino_ratio` | mean excess / downside deviation × √periods |
| `max_drawdown`, `calmar_ratio` | peak-to-trough from initial capital; annual return / MDD |
| `historical_var`, `cvar` | empirical lower-tail quantile; mean loss beyond it |
| `parametric_var` | Gaussian, from sample mean and std |

## Multi-asset risk

```python
from risklab import portfolio as pf

# rets: array shaped (periods, assets)
cov, shrink = pf.ledoit_wolf_covariance(rets)      # stable estimate for small samples
pf.parametric_portfolio_var(rets, w, 0.99, cov=cov)
pf.historical_portfolio_cvar(rets, w, 0.99)
pf.risk_contributions(cov, w)                       # share of portfolio vol, sums to 1
pf.diversification_ratio(cov, w)
```

## Portfolio optimization

```python
from risklab import optimize as opt

opt.min_variance_weights(cov)                     # long-only by default
opt.max_sharpe_weights(mu, cov, risk_free=0.02)   # tangency portfolio
opt.risk_parity_weights(cov)                      # equal risk contribution
opt.risk_parity_weights(cov, budgets=[.4, .1, .3, .2])
opt.efficient_frontier(mu, cov, n_points=20)      # list of FrontierPoint
```

On the 4-asset example in `tests/test_optimize.py` (annualized `mu`, `cov`, rf = 2%):

```
min_variance: w=[0.107 0.022 0.191 0.68 ] ret=0.043 vol=0.088
  max_sharpe: w=[0.388 0.308 0.247 0.058] ret=0.085 vol=0.146
 risk_parity: w=[0.203 0.137 0.24  0.421] ret=0.060 vol=0.099  (each asset 25% of risk)
```

How it is solved, without SciPy:

- **Long-only min-variance / max-Sharpe / frontier**: an exact primal active-set solver for
  `min ½x'Qx + c'x  s.t. Ax = b, x ≥ 0` (`opt.nonneg_qp`). Max-Sharpe uses the convex
  reformulation `min y'Σy  s.t. (μ − rf)'y = 1, y ≥ 0`, then `w = y / Σy`.
- **Unconstrained** variants (`long_only=False`) use the closed forms `Σ⁻¹1` and `Σ⁻¹(μ − rf)`.
- **Risk parity / budgeting**: cyclical coordinate descent on `½x'Σx − Σ bᵢ log xᵢ`
  (Griveau-Billion, Richard & Roncalli, 2013), which converges to the unique long-only solution.

Tests check the solvers against brute-force grids over the simplex, closed-form solutions
and KKT conditions on random problems.

## Monte Carlo VaR

```python
from risklab import gbm_var, bootstrap_var, portfolio_mc_var

res = gbm_var(r, confidence=0.99, horizon=10, seed=0)       # lognormal fit to log returns
res.var, res.cvar, res.std_error                             # 10-day VaR, ES, VaR std error
bootstrap_var(r, 0.99, horizon=10, block_size=5, seed=0)    # moving-block bootstrap
portfolio_mc_var(rets, w, 0.99, horizon=10, method="normal")     # correlated MVN (Cholesky)
portfolio_mc_var(rets, w, 0.99, horizon=10, method="bootstrap")  # joint row resampling
```

- Horizon returns are compounded per asset and weighted at the start, so a portfolio
  path is exact buy-and-hold, not a √h approximation.
- The block bootstrap resamples contiguous runs of days, which keeps short-range
  autocorrelation and volatility clustering that i.i.d. resampling would destroy.
- `std_error` is the asymptotic standard error of the simulated quantile,
  `√(p(1−p)/n) / f(q)`, with the density at the quantile from a Gaussian kernel. It tells you
  whether `n_sims` is large enough.

On `examples/sample_prices.csv` (99%, 10 days): GBM VaR 8.27% (ES 9.45%, s.e. 0.04%),
block bootstrap VaR 8.49% (ES 9.77%).

## VaR backtesting

```python
from risklab import backtest_var

res = backtest_var(r, window=250, confidence=0.99, model="parametric")
res.summary()
```

```
{'model': 'parametric', 'observations': 254, 'exceptions': 6, 'exception_rate': 0.0236,
 'expected_rate': 0.01, 'kupiec_p': 0.0635, 'independence_p': 0.5892,
 'cond_coverage_p': 0.1545, 'zone': 'yellow'}
```

Forecasts come from a rolling window that ends the day before each forecast, so there is no
look-ahead. `model` is `"historical"`, `"parametric"` or any `f(window_returns, confidence)`.

| Test | Null hypothesis | Statistic |
|---|---|---|
| `kupiec_pof` | exception rate = 1 − confidence | LR, χ²(1) |
| `christoffersen_independence` | exceptions don't cluster (1st-order Markov) | LR, χ²(1) |
| `conditional_coverage` | both of the above | LR_pof + LR_ind, χ²(2) |
| `traffic_light` | Basel zone from the binomial CDF | 250 days at 99%: green 0–4, yellow 5–9, red 10+ |

Chi-square and binomial tail probabilities are computed in closed form, so NumPy is the
only dependency. Tests include textbook reference values (Kupiec LR = 12.955 for 10
exceptions in 250 days at 99%), the Basel zone boundaries, and a regime-shift scenario
where a slow historical window is correctly rejected.

## API reference

Every public function and result type is listed with its signature and docstring in
[docs/API.md](docs/API.md). The most used entry points:

| Module | Main functions |
|---|---|
| `risklab.metrics` | `simple_returns`, `annualized_return`, `annualized_volatility`, `sharpe_ratio`, `sortino_ratio`, `max_drawdown`, `calmar_ratio` |
| `risklab.var` | `historical_var`, `parametric_var`, `cvar` |
| `risklab.portfolio` | `ledoit_wolf_covariance`, `parametric_portfolio_var`, `historical_portfolio_cvar`, `risk_contributions`, `diversification_ratio` |
| `risklab.optimize` | `min_variance_weights`, `max_sharpe_weights`, `risk_parity_weights`, `efficient_frontier`, `nonneg_qp` |
| `risklab.montecarlo` | `gbm_var`, `bootstrap_var`, `portfolio_mc_var` → `MCResult` |
| `risklab.backtest` | `backtest_var` → `BacktestResult`, `rolling_var`, `kupiec_pof`, `christoffersen_independence`, `conditional_coverage`, `traffic_light` |
| `risklab.data` | `load_price_table` → `PriceTable`, `resolve_weights` |
| `risklab.plots` | `plot_portfolio`, `plot_backtest`, `plot_frontier` (needs matplotlib) |

## Project layout

```
src/risklab/        library (metrics, var, portfolio, optimize, montecarlo, backtest, data, plots, cli)
tests/              pytest suite, including notebook execution and API-doc freshness
examples/           sample data, universe generator, walkthrough notebook
docs/               generated API reference and README charts
tools/              gen_api_docs.py, build_notebook.py
```

## Development

```bash
pytest                                  # 133 tests, about 2 seconds
python tools/gen_api_docs.py            # regenerate docs/API.md after changing a docstring
python tools/build_notebook.py          # re-execute the notebook (needs the notebook extra)
python -m build                         # sdist + wheel
```

CI runs the tests on Python 3.10-3.13 with and without matplotlib, checks that
`docs/API.md` is current, executes the notebook in a real Jupyter kernel, and installs the
built wheel in a clean virtualenv to smoke-test the CLI.

## License

MIT, see [LICENSE](LICENSE).
