import numpy as np
import pytest

from risklab import optimize as opt
from risklab.portfolio import risk_contributions

COV = np.array([
    [0.040, 0.006, 0.010, 0.002],
    [0.006, 0.090, 0.012, 0.004],
    [0.010, 0.012, 0.0225, 0.003],
    [0.002, 0.004, 0.003, 0.010],
])
MU = np.array([0.08, 0.12, 0.06, 0.03])


def _simplex_grid(n, steps=40):
    """All long-only weight vectors on a grid of the simplex (small n only)."""
    def rec(k, left):
        if k == 1:
            yield (left,)
            return
        for i in range(left + 1):
            for rest in rec(k - 1, left - i):
                yield (i, *rest)
    return np.array(list(rec(n, steps)), dtype=float) / steps


def _sharpe(w, rf=0.0):
    return (w @ MU - rf) / np.sqrt(w @ COV @ w)


def test_unconstrained_min_variance_closed_form():
    w = opt.min_variance_weights(COV, long_only=False)
    inv = np.linalg.inv(COV) @ np.ones(4)
    np.testing.assert_allclose(w, inv / inv.sum())


def test_long_only_min_variance_beats_grid():
    w = opt.min_variance_weights(COV)
    assert np.all(w >= 0) and np.isclose(w.sum(), 1)
    grid = _simplex_grid(4)
    best = np.min(np.einsum("ij,jk,ik->i", grid, COV, grid))
    assert w @ COV @ w <= best + 1e-12


def test_long_only_min_variance_hits_bound_when_short_would_help():
    cov = np.array([[0.04, 0.019], [0.019, 0.01]])  # high corr, asset 2 much less volatile
    assert opt.min_variance_weights(cov, long_only=False)[0] < 0
    np.testing.assert_allclose(opt.min_variance_weights(cov), [0, 1], atol=1e-12)


def test_unconstrained_max_sharpe_matches_tangency():
    w = opt.max_sharpe_weights(MU, COV, risk_free=0.02, long_only=False)
    y = np.linalg.solve(COV, MU - 0.02)
    np.testing.assert_allclose(w, y / y.sum())


@pytest.mark.parametrize("rf", [0.0, 0.02, 0.05])
def test_long_only_max_sharpe_beats_grid(rf):
    w = opt.max_sharpe_weights(MU, COV, risk_free=rf)
    assert np.all(w >= 0) and np.isclose(w.sum(), 1)
    grid = _simplex_grid(4)
    grid_best = max(_sharpe(g, rf) for g in grid)
    assert _sharpe(w, rf) >= grid_best - 1e-9


def test_max_sharpe_drops_assets_below_risk_free():
    w = opt.max_sharpe_weights(MU, COV, risk_free=0.05)
    assert w[3] == 0  # asset 4 returns 3% < 5% rf


def test_max_sharpe_requires_positive_excess():
    with pytest.raises(ValueError, match="positive excess"):
        opt.max_sharpe_weights(MU, COV, risk_free=0.2)


def test_risk_parity_equalises_contributions():
    w = opt.risk_parity_weights(COV)
    assert np.all(w > 0) and np.isclose(w.sum(), 1)
    np.testing.assert_allclose(risk_contributions(COV, w), 0.25, atol=1e-8)


def test_risk_parity_diagonal_is_inverse_vol():
    cov = np.diag([0.04, 0.01, 0.0025])
    inv_vol = 1 / np.sqrt(np.diag(cov))
    np.testing.assert_allclose(opt.risk_parity_weights(cov), inv_vol / inv_vol.sum())


def test_risk_budgets_are_respected():
    budgets = [0.4, 0.1, 0.3, 0.2]
    w = opt.risk_parity_weights(COV, budgets)
    np.testing.assert_allclose(risk_contributions(COV, w), budgets, atol=1e-8)


def test_risk_budgets_validated():
    with pytest.raises(ValueError):
        opt.risk_parity_weights(COV, [1, 0, 1, 1])


def test_efficient_frontier_is_monotone_and_spans_range():
    pts = opt.efficient_frontier(MU, COV, n_points=15)
    vols = np.array([p.volatility for p in pts])
    rets = np.array([p.target_return for p in pts])
    assert np.all(np.diff(vols) >= -1e-12)
    w_mv = opt.min_variance_weights(COV)
    assert np.isclose(vols[0], np.sqrt(w_mv @ COV @ w_mv))
    assert np.isclose(rets[-1], MU.max())
    for p in pts:
        assert np.all(p.weights >= 0) and np.isclose(p.weights.sum(), 1)
        assert np.isclose(p.weights @ MU, p.target_return)


def test_frontier_contains_max_sharpe_vol():
    w = opt.max_sharpe_weights(MU, COV)
    pts = opt.efficient_frontier(MU, COV, n_points=200)
    t = w @ MU
    nearest = min(pts, key=lambda p: abs(p.target_return - t))
    assert abs(nearest.volatility - np.sqrt(w @ COV @ w)) < 2e-3


def test_nonneg_qp_rejects_infeasible_start():
    with pytest.raises(ValueError, match="feasible"):
        opt.nonneg_qp(COV, np.zeros(4), np.ones((1, 4)), [1.0], np.zeros(4))


@pytest.mark.parametrize("bad", [np.ones((2, 3)), np.array([[1.0, 2.0], [0.0, 1.0]]),
                                 np.array([[1.0, 2.0], [2.0, 1.0]])])
def test_invalid_covariance_rejected(bad):
    with pytest.raises(ValueError):
        opt.min_variance_weights(bad)


def test_random_problems_satisfy_kkt():
    rng = np.random.default_rng(3)
    for _ in range(25):
        n = rng.integers(2, 9)
        a = rng.normal(size=(n, n))
        cov = a @ a.T / n + 1e-3 * np.eye(n)
        w = opt.min_variance_weights(cov)
        g = cov @ w  # gradient; KKT: equal on support, >= on zero-weight assets
        support = w > 1e-9
        lam = g[support].mean()
        np.testing.assert_allclose(g[support], lam, atol=1e-9)
        assert np.all(g[~support] >= lam - 1e-9)
