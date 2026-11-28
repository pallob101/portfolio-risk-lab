"""Return series and risk-adjusted performance metrics.

All functions take 1-D sequences of periodic returns (e.g. daily) unless noted.
`periods` is the number of periods per year (252 for trading days).
"""

from __future__ import annotations

import numpy as np

TRADING_DAYS = 252


def _as_array(x, name: str = "values") -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {a.shape}")
    if a.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN or inf")
    return a


def simple_returns(prices) -> np.ndarray:
    """Period-over-period simple returns ``p[t] / p[t-1] - 1``; prices must be positive."""
    p = _as_array(prices, "prices")
    if p.size < 2:
        raise ValueError("need at least two prices")
    if np.any(p <= 0):
        raise ValueError("prices must be positive")
    return p[1:] / p[:-1] - 1


def log_returns(prices) -> np.ndarray:
    """Continuously compounded returns ``log(p[t] / p[t-1])``."""
    return np.log1p(simple_returns(prices))


def cumulative_returns(returns) -> np.ndarray:
    """Growth of 1 minus 1 after each period."""
    return np.cumprod(1 + _as_array(returns, "returns")) - 1


def annualized_return(returns, periods: int = TRADING_DAYS) -> float:
    """Geometric annual return ``prod(1 + r) ** (periods / n) - 1``; -1 if capital is wiped out."""
    r = _as_array(returns, "returns")
    growth = np.prod(1 + r)
    if growth <= 0:
        return -1.0
    return float(growth ** (periods / r.size) - 1)


def annualized_volatility(returns, periods: int = TRADING_DAYS) -> float:
    """Sample standard deviation (ddof=1) scaled by ``sqrt(periods)``."""
    r = _as_array(returns, "returns")
    if r.size < 2:
        raise ValueError("need at least two returns for volatility")
    return float(np.std(r, ddof=1) * np.sqrt(periods))


def sharpe_ratio(returns, risk_free: float = 0.0, periods: int = TRADING_DAYS) -> float:
    """Annualized Sharpe. `risk_free` is an annual rate."""
    r = _as_array(returns, "returns") - risk_free / periods
    if r.size < 2:
        raise ValueError("need at least two returns for Sharpe")
    sd = np.std(r, ddof=1)
    if sd == 0:
        return float("nan")
    return float(np.mean(r) / sd * np.sqrt(periods))


def sortino_ratio(returns, target: float = 0.0, periods: int = TRADING_DAYS) -> float:
    """Annualized Sortino; downside deviation uses all periods (shortfalls below target, others 0)."""
    r = _as_array(returns, "returns") - target / periods
    downside = np.minimum(r, 0.0)
    dd = np.sqrt(np.mean(downside ** 2))
    if dd == 0:
        return float("inf") if np.mean(r) > 0 else float("nan")
    return float(np.mean(r) / dd * np.sqrt(periods))


def drawdown_series(returns) -> np.ndarray:
    """Fractional drawdown from the running peak (0 at a peak, negative below)."""
    wealth = np.concatenate([[1.0], np.cumprod(1 + _as_array(returns, "returns"))])
    peak = np.maximum.accumulate(wealth)
    return (wealth / peak - 1)[1:]


def max_drawdown(returns) -> float:
    """Largest peak-to-trough loss as a positive fraction (0.25 = 25%)."""
    return float(-np.min(drawdown_series(returns), initial=0.0))


def calmar_ratio(returns, periods: int = TRADING_DAYS) -> float:
    """Annualized return over max drawdown; NaN when there is no drawdown."""
    mdd = max_drawdown(returns)
    if mdd == 0:
        return float("nan")
    return annualized_return(returns, periods) / mdd
