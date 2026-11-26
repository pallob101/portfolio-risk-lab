# portfolio-risk-lab

Portfolio risk analytics in plain Python + NumPy: returns, drawdowns, Value at Risk,
expected shortfall and risk-adjusted performance, with a small CLI.

> Status: in progress (day 1 of the roadmap in [PROJECT_LOG.md](PROJECT_LOG.md)).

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
