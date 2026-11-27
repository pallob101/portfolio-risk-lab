from statistics import NormalDist

import numpy as np
import pytest

from risklab import montecarlo as mc
from risklab.var import historical_var

RNG = np.random.default_rng(7)
GAUSS = np.expm1(RNG.normal(0.0004, 0.012, 3000))


def _gbm_closed_form(returns, confidence, horizon):
    lr = np.log1p(returns)
    m, s = lr.mean(), lr.std(ddof=1)
    z = NormalDist().inv_cdf(1 - confidence)
    return -np.expm1(m * horizon + s * np.sqrt(horizon) * z)


@pytest.mark.parametrize("horizon", [1, 10])
def test_gbm_var_matches_lognormal_quantile(horizon):
    res = mc.gbm_var(GAUSS, 0.99, horizon=horizon, n_sims=400_000, seed=1)
    exact = _gbm_closed_form(GAUSS, 0.99, horizon)
    assert res.var == pytest.approx(exact, rel=0.02)
    assert abs(res.var - exact) < 4 * res.std_error
    assert res.cvar > res.var


def test_gbm_is_reproducible_with_seed():
    a = mc.gbm_var(GAUSS, seed=3, n_sims=1000)
    b = mc.gbm_var(GAUSS, seed=3, n_sims=1000)
    assert a.var == b.var and np.array_equal(a.simulated, b.simulated)


def test_bootstrap_one_period_converges_to_historical_var():
    res = mc.bootstrap_var(GAUSS, 0.95, n_sims=300_000, seed=2)
    assert res.var == pytest.approx(historical_var(GAUSS, 0.95), rel=0.03)


def test_bootstrap_only_uses_observed_values_for_horizon_one():
    r = np.array([-0.03, -0.01, 0.0, 0.02])
    res = mc.bootstrap_var(r, n_sims=500, seed=0)
    assert set(np.round(res.simulated, 12)) <= set(np.round(r, 12))


def test_block_bootstrap_keeps_contiguous_blocks():
    idx = mc._block_indices(np.random.default_rng(0), 50, 10, 200, 5)
    assert idx.shape == (200, 10)
    steps = (np.diff(idx, axis=1) % 50)
    assert np.all(steps[:, [0, 1, 2, 3, 5, 6, 7, 8]] == 1)


def test_var_scales_roughly_with_sqrt_horizon():
    zero_mean = GAUSS - GAUSS.mean()
    v1 = mc.bootstrap_var(zero_mean, 0.99, 1, 200_000, seed=4).var
    v10 = mc.bootstrap_var(zero_mean, 0.99, 10, 200_000, seed=4).var
    assert v10 / v1 == pytest.approx(np.sqrt(10), rel=0.12)


def test_portfolio_normal_single_asset_matches_gbm():
    port = mc.portfolio_mc_var(GAUSS[:, None], [1.0], 0.99, 5, 400_000, seed=5)
    assert port.var == pytest.approx(_gbm_closed_form(GAUSS, 0.99, 5), rel=0.02)


def test_portfolio_diversification_lowers_var():
    cov = np.array([[1.0, 0.0], [0.0, 1.0]]) * 0.01**2
    r = np.expm1(np.random.default_rng(8).multivariate_normal([0, 0], cov, 4000))
    w = np.array([0.5, 0.5])
    diversified = mc.portfolio_mc_var(r, w, 0.99, n_sims=200_000, seed=6).var
    concentrated = mc.portfolio_mc_var(r, [1.0, 0.0], 0.99, n_sims=200_000, seed=6).var
    assert diversified == pytest.approx(concentrated / np.sqrt(2), rel=0.06)


def test_portfolio_bootstrap_preserves_perfect_hedge():
    a = np.random.default_rng(9).normal(0, 0.01, 500)
    r = np.column_stack([a, -a])
    res = mc.portfolio_mc_var(r, [0.5, 0.5], method="bootstrap", n_sims=1000, seed=0)
    assert res.var == pytest.approx(0.0, abs=1e-12)


def test_portfolio_bootstrap_horizon_is_buy_and_hold():
    r = np.array([[0.1, -0.1], [0.1, -0.1]])
    res = mc.portfolio_mc_var(r, [0.5, 0.5], horizon=2, method="bootstrap",
                              n_sims=200, seed=0)
    assert np.allclose(res.simulated, 0.5 * 0.21 + 0.5 * (-0.19))


@pytest.mark.parametrize("kwargs", [
    {"horizon": 0}, {"horizon": 1.5}, {"n_sims": 10}, {"confidence": 1.0},
])
def test_invalid_simulation_args(kwargs):
    with pytest.raises(ValueError):
        mc.gbm_var(GAUSS, **kwargs)


def test_invalid_method_and_block_size():
    with pytest.raises(ValueError):
        mc.portfolio_mc_var(np.zeros((10, 2)), [0.5, 0.5], method="garch")
    with pytest.raises(ValueError):
        mc.bootstrap_var(GAUSS, block_size=0)
