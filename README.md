# portfolio-risk-lab

Portfolio risk analytics in plain Python + NumPy: returns, drawdowns, Value at Risk,
expected shortfall, risk-adjusted performance and portfolio optimization, with a small CLI.

> Status: in progress (day 3 of the roadmap in [PROJECT_LOG.md](PROJECT_LOG.md)).

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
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
