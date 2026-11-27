import math

import numpy as np
import pytest

from risklab import backtest as bt
from risklab.var import historical_var


def test_chi2_sf_known_values():
    assert bt.chi2_sf(3.841458820694124, 1) == pytest.approx(0.05, abs=1e-9)
    assert bt.chi2_sf(5.991464547107979, 2) == pytest.approx(0.05, abs=1e-9)
    assert bt.chi2_sf(0.0, 1) == 1.0


def test_binom_cdf_matches_direct_sum():
    n, p = 30, 0.2
    direct = sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(8))
    assert bt.binom_cdf(7, n, p) == pytest.approx(direct, rel=1e-12)
    assert bt.binom_cdf(-1, n, p) == 0.0 and bt.binom_cdf(n, n, p) == 1.0


def test_kupiec_zero_statistic_at_expected_rate():
    res = bt.kupiec_pof(1000, 50, 0.95)
    assert res.statistic == pytest.approx(0.0, abs=1e-10)
    assert not res.rejects()


def test_kupiec_reference_value():
    # T=250, x=10, p=0.01 -> LR approx 12.955 (textbook value)
    res = bt.kupiec_pof(250, 10, 0.99)
    p, phat = 0.01, 10 / 250
    expected = -2 * (240 * math.log(1 - p) + 10 * math.log(p)
                     - 240 * math.log(1 - phat) - 10 * math.log(phat))
    assert res.statistic == pytest.approx(expected)
    assert res.statistic == pytest.approx(12.955, abs=0.01)
    assert res.rejects()


def test_kupiec_handles_zero_and_all_exceptions():
    assert bt.kupiec_pof(250, 0, 0.99).statistic == pytest.approx(-2 * 250 * math.log(0.99))
    assert bt.kupiec_pof(10, 10, 0.95).rejects()


def test_independence_rejects_clustered_exceptions():
    hits = np.zeros(500, dtype=bool)
    hits[100:115] = True  # one long cluster
    assert bt.christoffersen_independence(hits).rejects()


def test_independence_accepts_spread_exceptions():
    hits = np.zeros(500, dtype=bool)
    hits[::20] = True
    assert not bt.christoffersen_independence(hits).rejects()


def test_conditional_coverage_is_sum_of_parts():
    hits = np.random.default_rng(1).random(400) < 0.08
    pof = bt.kupiec_pof(400, int(hits.sum()), 0.95)
    ind = bt.christoffersen_independence(hits)
    cc = bt.conditional_coverage(hits, 0.95)
    assert cc.statistic == pytest.approx(pof.statistic + ind.statistic)
    assert cc.dof == 2


@pytest.mark.parametrize("x,zone", [(0, "green"), (4, "green"), (5, "yellow"),
                                    (9, "yellow"), (10, "red")])
def test_basel_traffic_light_boundaries(x, zone):
    assert bt.traffic_light(250, x, 0.99) == zone


def test_rolling_var_has_no_lookahead():
    r = np.random.default_rng(2).normal(0, 0.01, 300)
    f = bt.rolling_var(r, window=100, confidence=0.95)
    assert f.shape == (200,)
    assert f[0] == historical_var(r[:100], 0.95)
    r2 = r.copy()
    r2[100] = -0.5  # a crash on the first forecast day must not change its forecast
    assert bt.rolling_var(r2, 100, 0.95)[0] == f[0]


def test_backtest_well_specified_model_passes():
    r = np.random.default_rng(3).normal(0, 0.01, 2250)
    res = bt.backtest_var(r, window=250, confidence=0.99, model="parametric")
    assert res.n_obs == 2000
    assert res.exception_rate == pytest.approx(0.01, abs=0.006)
    assert not res.kupiec.rejects(0.01)
    assert set(res.summary()) >= {"exceptions", "kupiec_p", "zone"}


def test_backtest_flags_model_blind_to_volatility_regime():
    rng = np.random.default_rng(4)
    r = np.concatenate([rng.normal(0, 0.005, 750), rng.normal(0, 0.03, 250)])
    res = bt.backtest_var(r, window=500, confidence=0.99, model="historical")
    assert res.kupiec.rejects()
    assert res.zone == "red"


def test_backtest_accepts_custom_callable():
    r = np.random.default_rng(5).normal(0, 0.01, 400)

    def always_huge(window, conf):
        return 1.0

    res = bt.backtest_var(r, window=100, model=always_huge)
    assert res.n_exceptions == 0 and res.model == "always_huge"


def test_invalid_inputs():
    with pytest.raises(ValueError):
        bt.rolling_var(np.zeros(10), window=10)
    with pytest.raises(ValueError):
        bt.rolling_var(np.zeros(10), window=5, model="garch")
    with pytest.raises(ValueError):
        bt.kupiec_pof(10, 11)
    with pytest.raises(ValueError):
        bt.chi2_sf(1.0, 3)
