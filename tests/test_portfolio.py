import numpy as np
import pytest

from risklab import portfolio as pf


@pytest.fixture
def rets():
    rng = np.random.default_rng(7)
    cov = np.array([[4e-4, 1e-4, 0], [1e-4, 2.5e-4, 5e-5], [0, 5e-5, 1e-4]])
    return rng.multivariate_normal([5e-4, 3e-4, 1e-4], cov, size=1000)


def test_sample_covariance_matches_numpy(rets):
    np.testing.assert_allclose(pf.sample_covariance(rets), np.cov(rets.T))


def test_ledoit_wolf_is_valid_shrinkage(rets):
    cov, s = pf.ledoit_wolf_covariance(rets)
    assert 0 <= s <= 1
    np.testing.assert_allclose(cov, cov.T)
    assert np.all(np.linalg.eigvalsh(cov) > 0)
    assert np.isclose(np.trace(cov), np.trace(np.cov(rets.T, ddof=0)))


def test_ledoit_wolf_shrinks_more_with_few_samples(rets):
    _, few = pf.ledoit_wolf_covariance(rets[:20])
    _, many = pf.ledoit_wolf_covariance(rets)
    assert few > many


def test_risk_contributions_sum_to_one(rets):
    rc = pf.risk_contributions(pf.sample_covariance(rets), [0.5, 0.3, 0.2])
    assert np.isclose(rc.sum(), 1)


def test_equal_risk_for_identical_uncorrelated_assets():
    rc = pf.risk_contributions(np.eye(3) * 1e-4, [1 / 3] * 3)
    np.testing.assert_allclose(rc, [1 / 3] * 3)


def test_single_asset_portfolio_var_matches_univariate(rets):
    from risklab.var import historical_var, parametric_var

    w = [1, 0, 0]
    assert np.isclose(pf.parametric_portfolio_var(rets, w), parametric_var(rets[:, 0]))
    assert np.isclose(pf.historical_portfolio_var(rets, w), historical_var(rets[:, 0]))


def test_diversification_lowers_var(rets):
    concentrated = pf.parametric_portfolio_var(rets, [1, 0, 0])
    spread = pf.parametric_portfolio_var(rets, [1 / 3] * 3)
    assert spread < concentrated
    assert pf.diversification_ratio(pf.sample_covariance(rets), [1 / 3] * 3) > 1


def test_cvar_at_least_var(rets):
    w = [0.4, 0.4, 0.2]
    assert pf.historical_portfolio_cvar(rets, w) >= pf.historical_portfolio_var(rets, w)


def test_volatility_annualizes():
    assert np.isclose(pf.portfolio_volatility(np.eye(2) * 1e-4, [1, 0], periods=100), 0.1)


@pytest.mark.parametrize("bad", [np.ones(5), np.ones((1, 3)), np.array([[1.0, np.nan], [1, 1]])])
def test_bad_matrix_rejected(bad):
    with pytest.raises(ValueError):
        pf.sample_covariance(bad)


def test_weight_shape_checked(rets):
    with pytest.raises(ValueError):
        pf.portfolio_returns(rets, [0.5, 0.5])
