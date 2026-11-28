"""Multi-asset risk: covariance estimation, portfolio VaR and risk contributions.

Return matrices are shaped (periods, assets). Weights are 1-D, one per asset.
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np

from .metrics import TRADING_DAYS
from .var import _check_conf, cvar, historical_var


def _as_matrix(returns) -> np.ndarray:
    r = np.asarray(returns, dtype=float)
    if r.ndim != 2:
        raise ValueError(f"returns must be 2-D (periods, assets), got shape {r.shape}")
    if r.shape[0] < 2:
        raise ValueError("need at least two periods")
    if not np.all(np.isfinite(r)):
        raise ValueError("returns contains NaN or inf")
    return r


def _as_weights(weights, n_assets: int) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    if w.shape != (n_assets,):
        raise ValueError(f"weights must have shape ({n_assets},), got {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("weights contains NaN or inf")
    return w


def sample_covariance(returns) -> np.ndarray:
    """Unbiased (ddof=1) covariance of a (periods, assets) return matrix."""
    return np.cov(_as_matrix(returns), rowvar=False, ddof=1)


def ledoit_wolf_covariance(returns) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2004) shrinkage toward a scaled identity.

    Returns (covariance, shrinkage) with shrinkage in [0, 1].
    """
    x = _as_matrix(returns)
    t, n = x.shape
    x = x - x.mean(axis=0)
    s = x.T @ x / t
    mu = np.trace(s) / n
    target = mu * np.eye(n)
    d2 = np.sum((s - target) ** 2)
    if d2 == 0:
        return s, 0.0
    b2_bar = sum(np.sum((np.outer(row, row) - s) ** 2) for row in x) / t**2
    b2 = min(b2_bar, d2)
    shrink = b2 / d2
    return shrink * target + (1 - shrink) * s, float(shrink)


def portfolio_returns(returns, weights) -> np.ndarray:
    """Per-period portfolio returns under constant weights (rebalanced each period)."""
    r = _as_matrix(returns)
    return r @ _as_weights(weights, r.shape[1])


def portfolio_volatility(cov, weights, periods: int = TRADING_DAYS) -> float:
    """Annualized volatility ``sqrt(w' cov w * periods)`` from a per-period covariance."""
    c = np.asarray(cov, dtype=float)
    w = _as_weights(weights, c.shape[0])
    return float(np.sqrt(w @ c @ w * periods))


def parametric_portfolio_var(returns, weights, confidence: float = 0.95, cov=None) -> float:
    """Gaussian one-period VaR of the portfolio; pass `cov` to use a shrunk estimate."""
    _check_conf(confidence)
    r = _as_matrix(returns)
    w = _as_weights(weights, r.shape[1])
    c = sample_covariance(r) if cov is None else np.asarray(cov, dtype=float)
    z = NormalDist().inv_cdf(1 - confidence)
    return float(-(r.mean(axis=0) @ w + z * np.sqrt(w @ c @ w)))


def historical_portfolio_var(returns, weights, confidence: float = 0.95) -> float:
    """Historical VaR of the constant-weight portfolio return series."""
    return historical_var(portfolio_returns(returns, weights), confidence)


def historical_portfolio_cvar(returns, weights, confidence: float = 0.95) -> float:
    """Historical expected shortfall of the constant-weight portfolio return series."""
    return cvar(portfolio_returns(returns, weights), confidence)


def risk_contributions(cov, weights) -> np.ndarray:
    """Euler decomposition of portfolio volatility: fractions that sum to 1."""
    c = np.asarray(cov, dtype=float)
    w = _as_weights(weights, c.shape[0])
    var = w @ c @ w
    if var <= 0:
        raise ValueError("portfolio variance must be positive")
    return w * (c @ w) / var


def diversification_ratio(cov, weights) -> float:
    """Weighted average asset volatility over portfolio volatility (>= 1 when long-only)."""
    c = np.asarray(cov, dtype=float)
    w = _as_weights(weights, c.shape[0])
    return float(w @ np.sqrt(np.diag(c)) / np.sqrt(w @ c @ w))
