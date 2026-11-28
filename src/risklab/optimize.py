"""Portfolio construction: minimum variance, maximum Sharpe, risk parity, efficient frontier.

Inputs `mu` (expected returns, 1-D) and `cov` (covariance, 2-D) must use the same period
(e.g. both daily or both annualized). Long-only problems are solved exactly with a small
primal active-set QP solver, so the only dependency is NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_TOL = 1e-10


def _check_cov(cov) -> np.ndarray:
    c = np.asarray(cov, dtype=float)
    if c.ndim != 2 or c.shape[0] != c.shape[1]:
        raise ValueError(f"cov must be square, got shape {c.shape}")
    if not np.all(np.isfinite(c)):
        raise ValueError("cov contains NaN or inf")
    if not np.allclose(c, c.T, atol=1e-12):
        raise ValueError("cov must be symmetric")
    if np.linalg.eigvalsh(c).min() <= 0:
        raise ValueError("cov must be positive definite (try ledoit_wolf_covariance)")
    return c


def _check_mu(mu, n: int) -> np.ndarray:
    m = np.asarray(mu, dtype=float)
    if m.shape != (n,):
        raise ValueError(f"mu must have shape ({n},), got {m.shape}")
    if not np.all(np.isfinite(m)):
        raise ValueError("mu contains NaN or inf")
    return m


def nonneg_qp(Q, c, A, b, x0, max_iter: int = 500) -> np.ndarray:
    """Solve min 1/2 x'Qx + c'x  s.t.  Ax = b, x >= 0  from a feasible start x0.

    Primal active-set method; exact for convex Q. `A` is (m, n), `b` is (m,).
    """
    Q, c, A, b = (np.asarray(v, dtype=float) for v in (Q, c, A, b))
    A = np.atleast_2d(A)
    x = np.asarray(x0, dtype=float).copy()
    n, m = x.size, A.shape[0]
    if np.any(x < -_TOL) or not np.allclose(A @ x, b, atol=1e-8):
        raise ValueError("x0 is not feasible")
    x = np.clip(x, 0, None)
    fixed = x <= _TOL  # working set: bounds held at zero

    for _ in range(max_iter):
        free = ~fixed
        f = np.flatnonzero(free)
        Qf, Af = Q[np.ix_(f, f)], A[:, f]
        kkt = np.block([[Qf, -Af.T], [Af, np.zeros((m, m))]])
        rhs = np.concatenate([-c[f], b])
        sol = np.linalg.lstsq(kkt, rhs, rcond=None)[0]
        target, lam = sol[: f.size], sol[f.size:]
        step = np.zeros(n)
        step[f] = target - x[f]

        if np.max(np.abs(step)) <= 1e-12:
            mult = Q @ x + c - A.T @ lam  # bound multipliers, must be >= 0 at optimum
            mult[free] = np.inf
            i = int(np.argmin(mult))
            if mult[i] >= -1e-12:
                return np.where(x < _TOL, 0.0, x)
            fixed[i] = False
            continue

        neg = free & (step < -1e-15)
        alpha, block = 1.0, -1
        for i in np.flatnonzero(neg):
            a = -x[i] / step[i]
            if a < alpha:
                alpha, block = a, i
        x = x + alpha * step
        if block >= 0:
            x[block] = 0.0
            fixed[block] = True
    raise RuntimeError("active-set QP did not converge")


def min_variance_weights(cov, long_only: bool = True) -> np.ndarray:
    """Fully invested minimum-variance portfolio."""
    c = _check_cov(cov)
    n = c.shape[0]
    if not long_only:
        w = np.linalg.solve(c, np.ones(n))
        return w / w.sum()
    return nonneg_qp(c, np.zeros(n), np.ones((1, n)), [1.0], np.full(n, 1 / n))


def max_sharpe_weights(mu, cov, risk_free: float = 0.0, long_only: bool = True) -> np.ndarray:
    """Tangency portfolio. `risk_free` is in the same period as `mu`.

    Long-only uses the standard convex reformulation: minimise y'Σy subject to
    (mu - rf)'y = 1, y >= 0, then normalise w = y / sum(y).
    """
    c = _check_cov(cov)
    n = c.shape[0]
    ex = _check_mu(mu, n) - risk_free
    if not long_only:
        y = np.linalg.solve(c, ex)
        if y.sum() <= 0:
            raise ValueError("tangency portfolio undefined: excess returns imply sum(w) <= 0")
        return y / y.sum()
    if ex.max() <= 0:
        raise ValueError("no asset has a positive excess return; max-Sharpe undefined")
    k = int(np.argmax(ex))
    y0 = np.zeros(n)
    y0[k] = 1 / ex[k]
    y = nonneg_qp(c, np.zeros(n), ex[None, :], [1.0], y0)
    return y / y.sum()


def risk_parity_weights(cov, budgets=None, tol: float = 1e-12, max_iter: int = 10_000) -> np.ndarray:
    """Long-only risk-budgeting portfolio (equal risk contribution by default).

    Cyclical coordinate descent on the convex objective 1/2 x'Σx - sum(b_i log x_i)
    (Griveau-Billion, Richard & Roncalli 2013); the solution, normalised, has risk
    contributions proportional to `budgets`.
    """
    c = _check_cov(cov)
    n = c.shape[0]
    b = np.full(n, 1 / n) if budgets is None else np.asarray(budgets, dtype=float)
    if b.shape != (n,) or np.any(b <= 0):
        raise ValueError(f"budgets must be {n} positive numbers")
    b = b / b.sum()
    x = 1 / np.sqrt(np.diag(c))
    x = x / np.sqrt(x @ c @ x)
    for _ in range(max_iter):
        prev = x.copy()
        for i in range(n):
            cross = c[i] @ x - c[i, i] * x[i]
            x[i] = (-cross + np.sqrt(cross**2 + 4 * c[i, i] * b[i])) / (2 * c[i, i])
        if np.max(np.abs(x - prev)) < tol:
            break
    else:
        raise RuntimeError("risk parity did not converge")
    return x / x.sum()


@dataclass(frozen=True)
class FrontierPoint:
    """One long-only efficient portfolio: target return, volatility and weights (same period as ``mu``)."""
    target_return: float
    volatility: float
    weights: np.ndarray


def efficient_frontier(mu, cov, n_points: int = 20) -> list[FrontierPoint]:
    """Long-only efficient frontier from the min-variance return up to the best asset.

    Volatility is in the same period as `cov`; annualise afterwards if needed.
    """
    if n_points < 2:
        raise ValueError("n_points must be at least 2")
    c = _check_cov(cov)
    n = c.shape[0]
    m = _check_mu(mu, n)
    w_mv = min_variance_weights(c)
    lo, hi = float(m @ w_mv), float(m.max())
    best = int(np.argmax(m))
    A = np.vstack([np.ones(n), m])
    points = []
    for t in np.linspace(lo, hi, n_points):
        if hi - lo < _TOL:
            w = w_mv
        else:
            # feasible start: blend min-variance portfolio with the best asset
            theta = (t - lo) / (hi - lo)
            x0 = (1 - theta) * w_mv
            x0[best] += theta
            w = nonneg_qp(c, np.zeros(n), A, [1.0, t], x0)
        points.append(FrontierPoint(float(t), float(np.sqrt(w @ c @ w)), w))
    return points
