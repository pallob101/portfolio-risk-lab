import json

import numpy as np
import pytest

from risklab import cli, data


def write(tmp_path, text):
    p = tmp_path / "p.csv"
    p.write_text(text)
    return str(p)


def test_report_on_sample(capsys):
    assert cli.main(["report", "examples/sample_prices.csv"]) == 0
    out = capsys.readouterr().out
    for key in ("sharpe", "max_drawdown", "var_95", "cvar_95"):
        assert key in out


def test_report_values(tmp_path):
    prices = cli.load_prices(write(tmp_path, "date,Close\n1,100\n2,110\n3,99\n"))
    rep = cli.report(prices, periods=252)
    assert rep["total_return"] == pytest.approx(-0.01)
    assert rep["max_drawdown"] == pytest.approx(0.1)


def test_explicit_column_and_errors(tmp_path):
    path = write(tmp_path, "d,px\n1,10\n2,11\n")
    assert cli.load_prices(path, "px") == [10.0, 11.0]
    with pytest.raises(SystemExit, match="no price column"):
        cli.load_prices(path)
    with pytest.raises(SystemExit, match="non-numeric"):
        cli.load_prices(write(tmp_path, "close\n1\nx\n"))


UNIVERSE = "examples/sample_universe.csv"


def test_portfolio_command_table_and_json(capsys):
    assert cli.main(["portfolio", UNIVERSE, "--weights", "risk-parity", "--sims", "2000"]) == 0
    out = capsys.readouterr().out
    for key in ("risk_share", "EQUITY", "var_mc_10d", "diversification_ratio"):
        assert key in out
    assert cli.main(["portfolio", UNIVERSE, "--weights", "EQUITY=0.6,BONDS=0.4", "--sims", "2000",
                     "--confidence", "0.99", "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    weights = {a["asset"]: a["weight"] for a in rep["assets"]}
    assert weights == {"EQUITY": 0.6, "INTL": 0.0, "BONDS": 0.4, "GOLD": 0.0}
    assert sum(a["risk_contribution"] for a in rep["assets"]) == pytest.approx(1.0)
    p = rep["portfolio"]
    assert p["cvar_historical_1d"] >= p["var_historical_1d"] > 0
    assert p["var_mc_10d"] > p["var_historical_1d"]  # 10-day loss quantile beats 1-day


def test_portfolio_report_risk_parity_equalizes_risk():
    table = data.load_price_table(UNIVERSE)
    w = data.resolve_weights("risk-parity", table.assets, table.returns())
    rep = cli.portfolio_report(table, w, n_sims=1000)
    np.testing.assert_allclose([a["risk_contribution"] for a in rep["assets"]], 0.25, atol=1e-6)


def test_optimize_command(capsys):
    assert cli.main(["optimize", UNIVERSE, "--json", "--risk-free", "0.02"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert set(rep) == set(data.STRATEGIES)
    for r in rep.values():
        assert sum(r["weights"].values()) == pytest.approx(1.0)
        assert min(r["weights"].values()) >= -1e-12
    vols = {k: r["annual_volatility"] for k, r in rep.items()}
    sharpes = {k: r["sharpe"] for k, r in rep.items()}
    assert min(vols, key=vols.get) == "min-variance"
    assert max(sharpes, key=sharpes.get) == "max-sharpe"


def test_backtest_command_single_and_portfolio(capsys):
    assert cli.main(["backtest", "examples/sample_prices.csv", "--json"]) == 0
    single = json.loads(capsys.readouterr().out)
    assert single["parametric"] == {
        "model": "parametric", "observations": 254, "exceptions": 6, "exception_rate": 0.0236,
        "expected_rate": 0.01, "kupiec_p": 0.0635, "independence_p": 0.5892,
        "cond_coverage_p": 0.1545, "zone": "yellow",
    }  # same numbers as the library example in the README
    assert cli.main(["backtest", UNIVERSE, "--weights", "equal", "--models", "historical",
                     "--window", "100", "--confidence", "0.95"]) == 0
    out = capsys.readouterr().out
    assert "historical" in out and "parametric" not in out


@pytest.mark.parametrize("argv, match", [
    (["backtest", UNIVERSE, "--models", "garch"], "unknown"),
    (["backtest", UNIVERSE, "--window", "5000"], "window"),
    (["portfolio", UNIVERSE, "--weights", "FOO=1"], "--weights: unknown asset"),
    (["portfolio", UNIVERSE, "--assets", "NOPE"], "unknown asset column"),
    (["optimize", "does/not/exist.csv"], "No such file"),
])
def test_multi_asset_errors(argv, match):
    with pytest.raises(SystemExit, match=match):
        cli.main(argv)


def test_plots_written(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    for cmd, extra in (("portfolio", ["--sims", "1000"]), ("optimize", []), ("backtest", [])):
        out = tmp_path / f"{cmd}.png"
        assert cli.main([cmd, UNIVERSE, "--plot", str(out), *extra]) == 0
        assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
