import numpy as np
import pytest

from risklab import data, optimize as opt, portfolio as pf


def write(tmp_path, text, name="u.csv"):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


def test_load_wide_table_and_returns(tmp_path):
    t = data.load_price_table(write(tmp_path, "date,A,B\nd1,100,50\nd2,110,50\nd3,99,55\n"))
    assert t.assets == ["A", "B"] and t.dates == ["d1", "d2", "d3"]
    np.testing.assert_allclose(t.returns(), [[0.1, 0.0], [-0.1, 0.1]])


def test_asset_subset_and_order(tmp_path):
    path = write(tmp_path, "Date,A,B,C\n1,1,2,3\n2,2,4,6\n3,3,6,9\n")
    t = data.load_price_table(path, ["C", "A"])
    assert t.assets == ["C", "A"]
    np.testing.assert_allclose(t.prices[:, 0], [3, 6, 9])
    with pytest.raises(ValueError, match="unknown asset"):
        data.load_price_table(path, ["Z"])


def test_forward_fill_and_late_listing(tmp_path):
    # B lists on day 3; A has a holiday gap on day 4
    t = data.load_price_table(write(tmp_path, "date,A,B\n1,10,\n2,11,\n3,12,20\n4,,21\n5,13,22\n"))
    assert t.dropped_rows == 2 and t.dates == ["3", "4", "5"]
    np.testing.assert_allclose(t.prices, [[12, 20], [12, 21], [13, 22]])


def test_no_date_column_uses_row_numbers(tmp_path):
    t = data.load_price_table(write(tmp_path, "A,B\n1,2\n2,3\n3,4\n"))
    assert t.assets == ["A", "B"] and t.dates == ["0", "1", "2"]


@pytest.mark.parametrize("text, match", [
    ("", "empty file"),
    ("date,A\n", "no data rows"),
    ("date,A\n1,1\n2,x\n3,2\n", "not a number"),
    ("date,A\n1,1\n2,0\n3,2\n", "positive"),
    ("date,A,B\n1,1,\n2,2,\n3,3,\n", "has no prices"),
    ("date,A\n1,1\n2,2\n", "at least 3 rows"),
])
def test_load_errors(tmp_path, text, match):
    with pytest.raises(ValueError, match=match):
        data.load_price_table(write(tmp_path, text))


@pytest.fixture
def rets():
    rng = np.random.default_rng(3)
    vol = np.array([0.02, 0.01, 0.005])
    return rng.normal([0.0006, 0.0003, 0.0001], vol, size=(500, 3))


ASSETS = ["A", "B", "C"]


def test_explicit_weights(rets):
    np.testing.assert_allclose(data.resolve_weights("C=0.3, A=0.5", ASSETS, rets), [0.5, 0, 0.3])
    np.testing.assert_allclose(data.resolve_weights("0.2,0.3,0.5", ASSETS, rets), [0.2, 0.3, 0.5])
    np.testing.assert_allclose(data.resolve_weights("equal", ASSETS, rets), [1 / 3] * 3)


@pytest.mark.parametrize("spec, match", [
    ("Z=1", "unknown asset"),
    ("A=0.5,A=0.5", "twice"),
    ("A=0.5,0.5", "mix"),
    ("0.5,0.5", "2 weights for 3"),
    ("A=abc", "not a number"),
    ("A=nan", "finite"),
    (" , ", "empty"),
])
def test_bad_weight_specs(rets, spec, match):
    with pytest.raises(ValueError, match=match):
        data.resolve_weights(spec, ASSETS, rets)


def test_strategy_weights_match_optimizers(rets):
    cov = pf.sample_covariance(rets) * 252
    np.testing.assert_allclose(data.resolve_weights("min-variance", ASSETS, rets),
                               opt.min_variance_weights(cov), atol=1e-10)
    np.testing.assert_allclose(data.resolve_weights("risk-parity", ASSETS, rets),
                               opt.risk_parity_weights(cov), atol=1e-8)
    mu = rets.mean(axis=0) * 252
    np.testing.assert_allclose(data.resolve_weights("max-sharpe", ASSETS, rets, risk_free=0.01),
                               opt.max_sharpe_weights(mu, cov, 0.01), atol=1e-10)
    shrunk = pf.ledoit_wolf_covariance(rets)[0] * 252
    np.testing.assert_allclose(data.resolve_weights("min-variance", ASSETS, rets, shrink=True),
                               opt.min_variance_weights(shrunk), atol=1e-10)
