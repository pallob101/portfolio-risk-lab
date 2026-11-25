from statistics import NormalDist

import numpy as np
import pytest

from risklab import var as v

R = np.array([-0.05, -0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04])


def test_historical_var_picks_lower_quantile():
    assert v.historical_var(R, 0.9) == pytest.approx(0.05)
    assert v.historical_var(R, 0.8) == pytest.approx(0.04)


def test_cvar_is_mean_of_tail_and_at_least_var():
    assert v.cvar(R, 0.8) == pytest.approx(0.045)
    assert v.cvar(R, 0.8) >= v.historical_var(R, 0.8)


def test_parametric_var_matches_normal_formula():
    z = NormalDist().inv_cdf(0.05)
    expected = -(R.mean() + z * R.std(ddof=1))
    assert v.parametric_var(R, 0.95) == pytest.approx(expected)


def test_parametric_var_close_to_historical_on_gaussian_sample():
    r = np.random.default_rng(0).normal(0, 0.01, 200_000)
    assert v.parametric_var(r) == pytest.approx(v.historical_var(r), rel=0.02)


@pytest.mark.parametrize("conf", [0, 1, -0.1, 1.5])
def test_confidence_bounds(conf):
    for fn in (v.historical_var, v.parametric_var, v.cvar):
        with pytest.raises(ValueError):
            fn(R, conf)
