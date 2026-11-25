import math

import numpy as np
import pytest

from risklab import metrics as m


def test_simple_and_log_returns():
    assert np.allclose(m.simple_returns([100, 110, 99]), [0.10, -0.10])
    assert np.allclose(m.log_returns([100, 110]), [math.log(1.1)])


@pytest.mark.parametrize("bad", [[], [100], [100, 0], [100, float("nan")], [[1, 2], [3, 4]]])
def test_simple_returns_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        m.simple_returns(bad)


def test_cumulative_returns():
    assert np.allclose(m.cumulative_returns([0.1, -0.1]), [0.1, -0.01])


def test_annualized_return_compounds():
    r = [0.01] * 12
    assert m.annualized_return(r, periods=12) == pytest.approx(1.01 ** 12 - 1)
    assert m.annualized_return([-1.0, 0.5], periods=12) == -1.0


def test_volatility_matches_sample_std():
    r = [0.01, -0.02, 0.03, 0.0]
    assert m.annualized_volatility(r, 252) == pytest.approx(np.std(r, ddof=1) * math.sqrt(252))
    with pytest.raises(ValueError):
        m.annualized_volatility([0.01])


def test_sharpe_known_value_and_risk_free():
    r = [0.01, 0.03]
    assert m.sharpe_ratio(r, periods=1) == pytest.approx(0.02 / np.std(r, ddof=1))
    assert m.sharpe_ratio(r, risk_free=0.02, periods=1) == pytest.approx(0.0, abs=1e-12)
    assert math.isnan(m.sharpe_ratio([0.01, 0.01]))


def test_sortino_ignores_upside_volatility():
    r = [0.05, -0.01, 0.10, -0.01]
    dd = math.sqrt((0.01 ** 2 * 2) / 4)
    assert m.sortino_ratio(r, periods=1) == pytest.approx(np.mean(r) / dd)
    assert m.sortino_ratio([0.01, 0.02]) == float("inf")


def test_drawdown_and_max_drawdown():
    r = [0.10, -0.50, 0.20]
    dd = m.drawdown_series(r)
    assert dd[0] == 0.0
    assert dd[1] == pytest.approx(-0.5)
    assert dd[2] == pytest.approx(0.55 * 1.2 / 1.1 - 1)
    assert m.max_drawdown(r) == pytest.approx(0.5)
    assert m.max_drawdown([0.01, 0.02]) == 0.0


def test_drawdown_from_initial_capital():
    assert m.max_drawdown([-0.2]) == pytest.approx(0.2)


def test_calmar():
    r = [0.10, -0.50, 0.20]
    assert m.calmar_ratio(r, periods=3) == pytest.approx(m.annualized_return(r, 3) / 0.5)
    assert math.isnan(m.calmar_ratio([0.01, 0.01]))
