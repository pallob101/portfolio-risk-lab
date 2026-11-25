import pytest

from risklab import cli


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
