"""Monte Carlo Value at Risk.

Three simulation engines, all returning a :class:`MCResult` with VaR and CVaR as
positive loss fractions over a ``horizon`` of periods:

* :func:`gbm_var` — geometric Brownian motion fitted to the log returns.
* :func:`bootstrap_var` — resampled historical returns (optionally in blocks to
  keep short-range autocorrelation and volatility clustering).
* :func:`portfolio_mc_var` — correlated multi-asset simulation, either
  multivariate normal on log returns (Cholesky) or a joint bootstrap of rows,
  so cross-asset dependence in the data is preserved.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import _as_array
from .portfolio import _as_matrix, _as_weights
from .var import _check_conf


@dataclass(frozen=True)
class MCResult:
    """Monte Carlo VaR/ES over ``horizon`` periods, with the simulated horizon returns."""
    var: float
    cvar: float
    confidence: float
    horizon: int
    n_sims: int
    std_error: float  # asymptotic standard error of the VaR estimate
    simulated: np.ndarray  # simulated horizon returns (simple), length n_sims


def _check_sim_args(horizon: int, n_sims: int) -> None:
    if int(horizon) != horizon or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if int(n_sims) != n_sims or n_sims < 100:
        raise ValueError("n_sims must be an integer >= 100")


def _summarize(sim: np.ndarray, confidence: float, horizon: int) -> MCResult:
    """VaR/CVaR from simulated returns plus the asymptotic quantile standard error.

    The standard error of a sample p-quantile is sqrt(p(1-p)/n) / f(q); the density
    f at the quantile is estimated with a Gaussian kernel (Silverman bandwidth).
    """
    p = 1 - confidence
    n = sim.size
    q = np.quantile(sim, p, method="lower")
    tail = sim[sim <= q]
    sd = np.std(sim, ddof=1)
    if sd > 0:
        iqr = np.subtract(*np.quantile(sim, [0.75, 0.25]))
        h = 0.9 * min(sd, iqr / 1.34 if iqr > 0 else sd) * n ** (-0.2)
        dens = np.mean(np.exp(-0.5 * ((sim - q) / h) ** 2)) / (h * np.sqrt(2 * np.pi))
        se = float(np.sqrt(p * (1 - p) / n) / dens) if dens > 0 else float("inf")
    else:
        se = 0.0
    return MCResult(
        var=float(-q), cvar=float(-tail.mean()), confidence=confidence,
        horizon=int(horizon), n_sims=int(n), std_error=se, simulated=sim,
    )


def gbm_var(returns, confidence: float = 0.95, horizon: int = 1,
            n_sims: int = 100_000, seed=None) -> MCResult:
    """VaR from GBM fitted to ``returns`` (simple returns per period).

    Log returns are assumed i.i.d. N(m, s^2), so the horizon log return is
    N(m*h, s^2*h) and the simple horizon return is exp(.) - 1.
    """
    _check_conf(confidence)
    _check_sim_args(horizon, n_sims)
    r = _as_array(returns, "returns")
    if r.size < 2:
        raise ValueError("need at least two returns")
    if np.any(r <= -1):
        raise ValueError("returns must be greater than -1")
    lr = np.log1p(r)
    m, s = lr.mean(), lr.std(ddof=1)
    z = np.random.default_rng(seed).standard_normal(int(n_sims))
    sim = np.expm1(m * horizon + s * np.sqrt(horizon) * z)
    return _summarize(sim, confidence, horizon)


def _block_indices(rng, n_obs: int, horizon: int, n_sims: int, block_size: int) -> np.ndarray:
    """(n_sims, horizon) row indices from a circular moving-block bootstrap."""
    n_blocks = -(-horizon // block_size)
    starts = rng.integers(0, n_obs, size=(n_sims, n_blocks))
    offsets = np.arange(block_size)
    idx = (starts[:, :, None] + offsets) % n_obs
    return idx.reshape(n_sims, -1)[:, :horizon]


def bootstrap_var(returns, confidence: float = 0.95, horizon: int = 1,
                  n_sims: int = 100_000, block_size: int = 1, seed=None) -> MCResult:
    """VaR from compounding resampled historical returns over ``horizon`` periods."""
    _check_conf(confidence)
    _check_sim_args(horizon, n_sims)
    r = _as_array(returns, "returns")
    if r.size < 2:
        raise ValueError("need at least two returns")
    if int(block_size) != block_size or not 1 <= block_size <= r.size:
        raise ValueError("block_size must be an integer between 1 and len(returns)")
    rng = np.random.default_rng(seed)
    idx = _block_indices(rng, r.size, int(horizon), int(n_sims), int(block_size))
    sim = np.prod(1 + r[idx], axis=1) - 1
    return _summarize(sim, confidence, horizon)


def portfolio_mc_var(returns, weights, confidence: float = 0.95, horizon: int = 1,
                     n_sims: int = 100_000, method: str = "normal",
                     block_size: int = 1, seed=None) -> MCResult:
    """Multi-asset Monte Carlo VaR for a buy-and-hold portfolio.

    ``returns`` is (periods, assets) of simple returns; weights are the starting
    allocation. Each asset is compounded over the horizon, then weighted, so the
    result is the exact buy-and-hold portfolio return (no rebalancing).

    method="normal": multivariate normal log returns with the sample mean and
    covariance, correlated via Cholesky (eigen-clipped if not positive definite).
    method="bootstrap": whole rows are resampled, keeping cross-asset dependence
    and fat tails exactly as observed.
    """
    _check_conf(confidence)
    _check_sim_args(horizon, n_sims)
    r = _as_matrix(returns)
    w = _as_weights(weights, r.shape[1])
    if np.any(r <= -1):
        raise ValueError("returns must be greater than -1")
    rng = np.random.default_rng(seed)
    h, n = int(horizon), int(n_sims)

    if method == "normal":
        lr = np.log1p(r)
        mu = lr.mean(axis=0)
        cov = np.atleast_2d(np.cov(lr, rowvar=False, ddof=1))
        vals, vecs = np.linalg.eigh(cov)
        root = vecs * np.sqrt(np.clip(vals, 0, None))  # cov = root @ root.T
        z = rng.standard_normal((n, r.shape[1]))
        horizon_log = mu * h + np.sqrt(h) * (z @ root.T)
        asset = np.expm1(horizon_log)
    elif method == "bootstrap":
        if int(block_size) != block_size or not 1 <= block_size <= r.shape[0]:
            raise ValueError("block_size must be an integer between 1 and len(returns)")
        idx = _block_indices(rng, r.shape[0], h, n, int(block_size))
        asset = np.prod(1 + r[idx], axis=1) - 1  # (n_sims, assets)
    else:
        raise ValueError("method must be 'normal' or 'bootstrap'")

    return _summarize(asset @ w, confidence, horizon)
