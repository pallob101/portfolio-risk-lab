# API reference

`risklab` 1.0.0. Generated from docstrings by `python tools/gen_api_docs.py`; do not edit by hand.

Conventions: returns are simple periodic returns (daily by default, `periods=252`);
return matrices are shaped `(periods, assets)`; VaR, CVaR and drawdowns are positive
loss fractions; `confidence` is in (0, 1).

Names re-exported from the top-level package: `annualized_return`, `annualized_volatility`, `backtest_var`, `bootstrap_var`, `calmar_ratio`, `christoffersen_independence`, `cumulative_returns`, `cvar`, `drawdown_series`, `efficient_frontier`, `gbm_var`, `historical_var`, `kupiec_pof`, `log_returns`, `max_drawdown`, `max_sharpe_weights`, `min_variance_weights`, `parametric_var`, `portfolio_mc_var`, `risk_parity_weights`, `rolling_var`, `sharpe_ratio`, `simple_returns`, `sortino_ratio`, `traffic_light`.

## Contents

- [`risklab.metrics`](#risklabmetrics)
- [`risklab.var`](#risklabvar)
- [`risklab.portfolio`](#risklabportfolio)
- [`risklab.optimize`](#risklaboptimize)
- [`risklab.montecarlo`](#risklabmontecarlo)
- [`risklab.backtest`](#risklabbacktest)
- [`risklab.data`](#risklabdata)
- [`risklab.plots`](#risklabplots)

## risklab.metrics

Return series and risk-adjusted performance metrics.

All functions take 1-D sequences of periodic returns (e.g. daily) unless noted.
`periods` is the number of periods per year (252 for trading days).

### `simple_returns`

```python
simple_returns(prices) -> np.ndarray
```

Period-over-period simple returns ``p[t] / p[t-1] - 1``; prices must be positive.

### `log_returns`

```python
log_returns(prices) -> np.ndarray
```

Continuously compounded returns ``log(p[t] / p[t-1])``.

### `cumulative_returns`

```python
cumulative_returns(returns) -> np.ndarray
```

Growth of 1 minus 1 after each period.

### `annualized_return`

```python
annualized_return(returns, periods: int = 252) -> float
```

Geometric annual return ``prod(1 + r) ** (periods / n) - 1``; -1 if capital is wiped out.

### `annualized_volatility`

```python
annualized_volatility(returns, periods: int = 252) -> float
```

Sample standard deviation (ddof=1) scaled by ``sqrt(periods)``.

### `sharpe_ratio`

```python
sharpe_ratio(returns, risk_free: float = 0.0, periods: int = 252) -> float
```

Annualized Sharpe. `risk_free` is an annual rate.

### `sortino_ratio`

```python
sortino_ratio(returns, target: float = 0.0, periods: int = 252) -> float
```

Annualized Sortino; downside deviation uses all periods (shortfalls below target, others 0).

### `drawdown_series`

```python
drawdown_series(returns) -> np.ndarray
```

Fractional drawdown from the running peak (0 at a peak, negative below).

### `max_drawdown`

```python
max_drawdown(returns) -> float
```

Largest peak-to-trough loss as a positive fraction (0.25 = 25%).

### `calmar_ratio`

```python
calmar_ratio(returns, periods: int = 252) -> float
```

Annualized return over max drawdown; NaN when there is no drawdown.

## risklab.var

Value at Risk and Conditional VaR (expected shortfall).

Losses are reported as positive fractions: VaR 0.02 at 95% means a 5% chance
of losing more than 2% over one period.

### `historical_var`

```python
historical_var(returns, confidence: float = 0.95) -> float
```

Empirical VaR: the negated lower ``1 - confidence`` quantile of returns.

### `parametric_var`

```python
parametric_var(returns, confidence: float = 0.95) -> float
```

Gaussian VaR from sample mean and standard deviation.

### `cvar`

```python
cvar(returns, confidence: float = 0.95) -> float
```

Historical expected shortfall: mean loss at or beyond the VaR threshold.

## risklab.portfolio

Multi-asset risk: covariance estimation, portfolio VaR and risk contributions.

Return matrices are shaped (periods, assets). Weights are 1-D, one per asset.

### `sample_covariance`

```python
sample_covariance(returns) -> np.ndarray
```

Unbiased (ddof=1) covariance of a (periods, assets) return matrix.

### `ledoit_wolf_covariance`

```python
ledoit_wolf_covariance(returns) -> tuple[np.ndarray, float]
```

Ledoit-Wolf (2004) shrinkage toward a scaled identity.

Returns (covariance, shrinkage) with shrinkage in [0, 1].

### `portfolio_returns`

```python
portfolio_returns(returns, weights) -> np.ndarray
```

Per-period portfolio returns under constant weights (rebalanced each period).

### `portfolio_volatility`

```python
portfolio_volatility(cov, weights, periods: int = 252) -> float
```

Annualized volatility ``sqrt(w' cov w * periods)`` from a per-period covariance.

### `parametric_portfolio_var`

```python
parametric_portfolio_var(returns, weights, confidence: float = 0.95, cov=None) -> float
```

Gaussian one-period VaR of the portfolio; pass `cov` to use a shrunk estimate.

### `historical_portfolio_var`

```python
historical_portfolio_var(returns, weights, confidence: float = 0.95) -> float
```

Historical VaR of the constant-weight portfolio return series.

### `historical_portfolio_cvar`

```python
historical_portfolio_cvar(returns, weights, confidence: float = 0.95) -> float
```

Historical expected shortfall of the constant-weight portfolio return series.

### `risk_contributions`

```python
risk_contributions(cov, weights) -> np.ndarray
```

Euler decomposition of portfolio volatility: fractions that sum to 1.

### `diversification_ratio`

```python
diversification_ratio(cov, weights) -> float
```

Weighted average asset volatility over portfolio volatility (>= 1 when long-only).

## risklab.optimize

Portfolio construction: minimum variance, maximum Sharpe, risk parity, efficient frontier.

Inputs `mu` (expected returns, 1-D) and `cov` (covariance, 2-D) must use the same period
(e.g. both daily or both annualized). Long-only problems are solved exactly with a small
primal active-set QP solver, so the only dependency is NumPy.

### `nonneg_qp`

```python
nonneg_qp(Q, c, A, b, x0, max_iter: int = 500) -> np.ndarray
```

Solve min 1/2 x'Qx + c'x  s.t.  Ax = b, x >= 0  from a feasible start x0.

Primal active-set method; exact for convex Q. `A` is (m, n), `b` is (m,).

### `min_variance_weights`

```python
min_variance_weights(cov, long_only: bool = True) -> np.ndarray
```

Fully invested minimum-variance portfolio.

### `max_sharpe_weights`

```python
max_sharpe_weights(
    mu,
    cov,
    risk_free: float = 0.0,
    long_only: bool = True,
) -> np.ndarray
```

Tangency portfolio. `risk_free` is in the same period as `mu`.

Long-only uses the standard convex reformulation: minimise y'Σy subject to
(mu - rf)'y = 1, y >= 0, then normalise w = y / sum(y).

### `risk_parity_weights`

```python
risk_parity_weights(
    cov,
    budgets=None,
    tol: float = 1e-12,
    max_iter: int = 10000,
) -> np.ndarray
```

Long-only risk-budgeting portfolio (equal risk contribution by default).

Cyclical coordinate descent on the convex objective 1/2 x'Σx - sum(b_i log x_i)
(Griveau-Billion, Richard & Roncalli 2013); the solution, normalised, has risk
contributions proportional to `budgets`.

### `FrontierPoint`

```python
class FrontierPoint(target_return: float, volatility: float, weights: np.ndarray)
```

One long-only efficient portfolio: target return, volatility and weights (same period as ``mu``).

### `efficient_frontier`

```python
efficient_frontier(mu, cov, n_points: int = 20) -> list[FrontierPoint]
```

Long-only efficient frontier from the min-variance return up to the best asset.

Volatility is in the same period as `cov`; annualise afterwards if needed.

## risklab.montecarlo

Monte Carlo Value at Risk.

Three simulation engines, all returning a :class:`MCResult` with VaR and CVaR as
positive loss fractions over a ``horizon`` of periods:

* :func:`gbm_var` — geometric Brownian motion fitted to the log returns.
* :func:`bootstrap_var` — resampled historical returns (optionally in blocks to
  keep short-range autocorrelation and volatility clustering).
* :func:`portfolio_mc_var` — correlated multi-asset simulation, either
  multivariate normal on log returns (Cholesky) or a joint bootstrap of rows,
  so cross-asset dependence in the data is preserved.

### `MCResult`

```python
class MCResult(
    var: float,
    cvar: float,
    confidence: float,
    horizon: int,
    n_sims: int,
    std_error: float,
    simulated: np.ndarray,
)
```

Monte Carlo VaR/ES over ``horizon`` periods, with the simulated horizon returns.

### `gbm_var`

```python
gbm_var(
    returns,
    confidence: float = 0.95,
    horizon: int = 1,
    n_sims: int = 100000,
    seed=None,
) -> MCResult
```

VaR from GBM fitted to ``returns`` (simple returns per period).

Log returns are assumed i.i.d. N(m, s^2), so the horizon log return is
N(m*h, s^2*h) and the simple horizon return is exp(.) - 1.

### `bootstrap_var`

```python
bootstrap_var(
    returns,
    confidence: float = 0.95,
    horizon: int = 1,
    n_sims: int = 100000,
    block_size: int = 1,
    seed=None,
) -> MCResult
```

VaR from compounding resampled historical returns over ``horizon`` periods.

### `portfolio_mc_var`

```python
portfolio_mc_var(
    returns,
    weights,
    confidence: float = 0.95,
    horizon: int = 1,
    n_sims: int = 100000,
    method: str = 'normal',
    block_size: int = 1,
    seed=None,
) -> MCResult
```

Multi-asset Monte Carlo VaR for a buy-and-hold portfolio.

``returns`` is (periods, assets) of simple returns; weights are the starting
allocation. Each asset is compounded over the horizon, then weighted, so the
result is the exact buy-and-hold portfolio return (no rebalancing).

method="normal": multivariate normal log returns with the sample mean and
covariance, correlated via Cholesky (eigen-clipped if not positive definite).
method="bootstrap": whole rows are resampled, keeping cross-asset dependence
and fat tails exactly as observed.

## risklab.backtest

VaR backtesting: rolling forecasts, exception counting and coverage tests.

A VaR model is "correct" at confidence c if losses exceed the forecast on a
fraction p = 1 - c of days, and those exceptions are independent over time.

* Kupiec (1995) proportion-of-failures test — is the exception rate p?
* Christoffersen (1998) independence test — do exceptions cluster?
* Conditional coverage — both jointly (LR_cc = LR_pof + LR_ind, chi2 with 2 dof).
* Basel traffic-light zone from the binomial distribution of exceptions.

All p-values use closed-form chi-square survival functions, so only NumPy is needed.

### `chi2_sf`

```python
chi2_sf(stat: float, dof: int) -> float
```

Chi-square survival function for 1 or 2 degrees of freedom.

### `binom_cdf`

```python
binom_cdf(k: int, n: int, p: float) -> float
```

P(X <= k) for X ~ Binomial(n, p), summed in log space for stability.

### `LRTest`

```python
class LRTest(statistic: float, p_value: float, dof: int)
```

Result of a likelihood-ratio test: statistic, p-value and degrees of freedom.

- `.rejects(alpha: float = 0.05) -> bool`: True when the null hypothesis is rejected at significance ``alpha``.

### `kupiec_pof`

```python
kupiec_pof(n_obs: int, n_exceptions: int, confidence: float = 0.95) -> LRTest
```

Kupiec proportion-of-failures likelihood-ratio test.

### `christoffersen_independence`

```python
christoffersen_independence(hits) -> LRTest
```

First-order Markov test that an exception today doesn't predict one tomorrow.

### `conditional_coverage`

```python
conditional_coverage(hits, confidence: float = 0.95) -> LRTest
```

Christoffersen conditional coverage: Kupiec POF plus independence, chi-square(2).

### `traffic_light`

```python
traffic_light(n_obs: int, n_exceptions: int, confidence: float = 0.99) -> str
```

Basel zone: green below the 95% binomial quantile, red from 99.99%.

With 250 days at 99% this gives green 0-4, yellow 5-9, red 10+ exceptions.

### `rolling_var`

```python
rolling_var(
    returns,
    window: int = 250,
    confidence: float = 0.95,
    model: str | VarModel = 'historical',
) -> np.ndarray
```

Out-of-sample one-step VaR forecasts.

Element i is the forecast for returns[window + i], built only from the
``window`` returns before it, so there is no look-ahead.

### `BacktestResult`

```python
class BacktestResult(
    model: str,
    confidence: float,
    n_obs: int,
    n_exceptions: int,
    exception_rate: float,
    expected_rate: float,
    kupiec: LRTest,
    independence: LRTest,
    conditional: LRTest,
    zone: str,
    forecasts: np.ndarray,
    hits: np.ndarray,
)
```

Outcome of :func:`backtest_var`: exception counts, the three LR tests, the Basel zone,
and the per-day ``forecasts`` and boolean ``hits`` aligned with the scored returns.

- `.summary() -> dict[str, float | str | int]`: Rounded headline numbers, as printed by ``risklab backtest``.

### `backtest_var`

```python
backtest_var(
    returns,
    window: int = 250,
    confidence: float = 0.95,
    model: str | VarModel = 'historical',
) -> BacktestResult
```

Roll a VaR model through ``returns`` and score its exceptions.

## risklab.data

Loading price tables from CSV and turning CLI weight specs into weight vectors.

A price table is a "wide" CSV: one date column, then one price column per asset::

    date,EQUITY,BONDS,GOLD
    2024-01-02,100.0,100.0,100.0
    ...

Blank cells (an asset not trading that day, or listed later) are forward-filled;
leading rows where any asset has no price yet are dropped.

### `PriceTable`

```python
class PriceTable(
    dates: list[str],
    assets: list[str],
    prices: np.ndarray,
    dropped_rows: int,
)
```

Aligned price matrix with its dates and asset names, as read by :func:`load_price_table`.

- `.returns() -> np.ndarray`: Simple returns, shaped (periods - 1, assets).

### `load_price_table`

```python
load_price_table(path: str, assets: list[str] | None = None) -> PriceTable
```

Read a wide CSV of prices. ``assets`` selects (and orders) a subset of columns.

### `resolve_weights`

```python
resolve_weights(
    spec: str,
    assets: list[str],
    returns: np.ndarray,
    risk_free: float = 0.0,
    shrink: bool = False,
    periods: int = 252,
) -> np.ndarray
```

Turn a weight spec into a weight vector aligned with ``assets``.

``spec`` is either a strategy name (``equal``, ``min-variance``, ``max-sharpe``,
``risk-parity``, all long-only and estimated from ``returns``) or explicit
weights: ``"A=0.6,B=0.4"`` by name, or ``"0.6,0.4"`` in column order. Explicit
weights must be finite; they are used as given (not renormalized), so a 0.9 total
means 10% cash.

## risklab.plots

Optional matplotlib charts for the CLI (``pip install portfolio-risk-lab[plot]``).

matplotlib is imported lazily so the core library keeps NumPy as its only dependency.
Each function writes a PNG (or any format matplotlib infers from the suffix) and
returns the path.

### `plot_portfolio`

```python
plot_portfolio(dates: list[str], returns, path: str, title: str = 'Portfolio') -> str
```

Growth of 1 and drawdown, stacked.

### `plot_backtest`

```python
plot_backtest(
    dates: list[str],
    realized,
    forecasts: dict[str, np.ndarray],
    path: str,
    confidence: float,
) -> str
```

Realized P&L against each model's VaR line, with exceptions marked.

### `plot_frontier`

```python
plot_frontier(frontier, portfolios: dict[str, tuple[float, float]], path: str) -> str
```

Efficient frontier (vol, return) with named portfolios marked.
