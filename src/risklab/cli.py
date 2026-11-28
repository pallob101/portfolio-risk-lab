"""Command-line interface.

    risklab report    prices.csv                 single-asset risk report
    risklab portfolio universe.csv --weights ... multi-asset risk, VaR and risk contributions
    risklab optimize  universe.csv               compare long-only allocation strategies
    risklab backtest  universe.csv --weights ... roll VaR models and score exceptions

Every multi-asset command takes ``--json`` for machine-readable output and, where it
makes sense, ``--plot FILE.png`` (needs matplotlib).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys

import numpy as np

from . import __version__
from . import backtest as bt
from . import data
from . import metrics as m
from . import montecarlo as mc
from . import optimize as opt
from . import portfolio as pf
from . import var as v


def load_prices(path: str, column: str | None = None) -> list[float]:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"{path}: no rows")
    cols = list(rows[0].keys())
    col = column or next((c for c in cols if c.lower() in ("adj close", "adj_close", "close", "price")), None)
    if col is None or col not in cols:
        raise SystemExit(f"{path}: no price column (have {cols}); pass --column")
    try:
        return [float(r[col]) for r in rows]
    except ValueError as e:
        raise SystemExit(f"{path}: non-numeric value in column {col!r}: {e}") from e


def report(prices: list[float], periods: int = m.TRADING_DAYS, confidence: float = 0.95) -> dict[str, float]:
    r = m.simple_returns(prices)
    return {
        "periods": float(r.size),
        "total_return": float(m.cumulative_returns(r)[-1]),
        "annual_return": m.annualized_return(r, periods),
        "annual_volatility": m.annualized_volatility(r, periods),
        "sharpe": m.sharpe_ratio(r, periods=periods),
        "sortino": m.sortino_ratio(r, periods=periods),
        "max_drawdown": m.max_drawdown(r),
        "calmar": m.calmar_ratio(r, periods),
        f"var_{int(confidence * 100)}": v.historical_var(r, confidence),
        f"cvar_{int(confidence * 100)}": v.cvar(r, confidence),
    }


# ---------------------------------------------------------------- multi-asset

def _load(a) -> data.PriceTable:
    assets = [s.strip() for s in a.assets.split(",") if s.strip()] if a.assets else None
    try:
        return data.load_price_table(a.csv, assets)
    except (OSError, ValueError) as e:
        raise SystemExit(str(e)) from None


def _weights(a, table: data.PriceTable, rets: np.ndarray) -> np.ndarray:
    try:
        return data.resolve_weights(a.weights, table.assets, rets, a.risk_free, a.shrink, a.periods)
    except ValueError as e:
        raise SystemExit(f"--weights: {e}") from None


def _cov(rets: np.ndarray, shrink: bool) -> np.ndarray:
    return pf.ledoit_wolf_covariance(rets)[0] if shrink else pf.sample_covariance(rets)


def portfolio_report(table: data.PriceTable, weights, confidence: float = 0.95, horizon: int = 10,
                     n_sims: int = 50_000, seed: int | None = 0, shrink: bool = False,
                     risk_free: float = 0.0, periods: int = m.TRADING_DAYS) -> dict:
    """Risk of a fixed-weight portfolio plus per-asset detail.

    Historical and parametric figures assume weights are rebalanced every period; the
    Monte Carlo VaR (joint bootstrap of whole days) is buy-and-hold over ``horizon``.
    """
    rets = table.returns()
    w = np.asarray(weights, dtype=float)
    cov = _cov(rets, shrink)
    pr = pf.portfolio_returns(rets, w)
    contrib = pf.risk_contributions(cov, w)
    sim = mc.portfolio_mc_var(rets, w, confidence, horizon=horizon, n_sims=n_sims,
                              method="bootstrap", block_size=1, seed=seed)
    return {
        "start": table.dates[0], "end": table.dates[-1], "periods": int(pr.size),
        "confidence": confidence,
        "assets": [
            {"asset": name, "weight": float(w[i]),
             "annual_return": m.annualized_return(rets[:, i], periods),
             "annual_volatility": m.annualized_volatility(rets[:, i], periods),
             "risk_contribution": float(contrib[i])}
            for i, name in enumerate(table.assets)
        ],
        "portfolio": {
            "gross_exposure": float(np.abs(w).sum()),
            "annual_return": m.annualized_return(pr, periods),
            "annual_volatility": pf.portfolio_volatility(cov, w, periods),
            "sharpe": m.sharpe_ratio(pr, risk_free=risk_free, periods=periods),
            "max_drawdown": m.max_drawdown(pr),
            "diversification_ratio": pf.diversification_ratio(cov, w),
            "var_parametric_1d": pf.parametric_portfolio_var(rets, w, confidence, cov=cov),
            "var_historical_1d": pf.historical_portfolio_var(rets, w, confidence),
            "cvar_historical_1d": pf.historical_portfolio_cvar(rets, w, confidence),
            f"var_mc_{horizon}d": sim.var,
            f"cvar_mc_{horizon}d": sim.cvar,
        },
    }


def optimize_report(table: data.PriceTable, shrink: bool = False, risk_free: float = 0.0,
                    periods: int = m.TRADING_DAYS) -> dict:
    """Long-only allocations from each strategy, with in-sample annual expected (arithmetic)
    return, volatility and Sharpe ratio: the quantities the optimizers work with."""
    rets = table.returns()
    mu = rets.mean(axis=0) * periods
    cov = _cov(rets, shrink) * periods
    out = {}
    for name in data.STRATEGIES:
        w = data.resolve_weights(name, table.assets, rets, risk_free, shrink, periods)
        ret, vol = float(mu @ w), float(np.sqrt(w @ cov @ w))
        out[name] = {"weights": dict(zip(table.assets, map(float, w))),
                     "expected_return": ret, "annual_volatility": vol,
                     "sharpe": (ret - risk_free) / vol}
    return out


def backtest_report(returns, window: int = 250, confidence: float = 0.99,
                    models=("historical", "parametric")) -> dict[str, bt.BacktestResult]:
    return {name: bt.backtest_var(returns, window, confidence, name) for name in models}


def _fmt(x) -> str:
    if isinstance(x, float):
        return f"{x:.4f}"
    return str(x)


def _table(headers: list[str], rows: list[list]) -> str:
    cells = [headers] + [[_fmt(c) for c in r] for r in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    lines = ["  ".join(c.rjust(wd) if i else c.ljust(wd) for i, (c, wd) in enumerate(zip(r, widths)))
             for r in cells]
    lines.insert(1, "  ".join("-" * wd for wd in widths))
    return "\n".join(lines)


def _cmd_portfolio(a) -> int:
    table = _load(a)
    rets = table.returns()
    w = _weights(a, table, rets)
    try:
        rep = portfolio_report(table, w, a.confidence, a.horizon, a.sims, a.seed, a.shrink,
                               a.risk_free, a.periods)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if a.json:
        print(json.dumps(rep, indent=2))
    else:
        print(f"{rep['start']} .. {rep['end']}  ({rep['periods']} periods, weights: {a.weights})\n")
        print(_table(["asset", "weight", "ann_return", "ann_vol", "risk_share"],
                     [[x["asset"], x["weight"], x["annual_return"], x["annual_volatility"],
                       x["risk_contribution"]] for x in rep["assets"]]))
        print()
        for k, val in rep["portfolio"].items():
            print(f"{k:>22}: {val:.4f}")
    if a.plot:
        from . import plots
        plots.plot_portfolio(table.dates, pf.portfolio_returns(rets, w), a.plot,
                             title=f"Portfolio ({a.weights})")
        print(f"\nchart: {a.plot}", file=sys.stderr)
    return 0


def _cmd_optimize(a) -> int:
    table = _load(a)
    try:
        rep = optimize_report(table, a.shrink, a.risk_free, a.periods)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if a.json:
        print(json.dumps(rep, indent=2))
    else:
        headers = ["strategy"] + table.assets + ["exp_return", "ann_vol", "sharpe"]
        rows = [[name] + list(r["weights"].values()) + [r["expected_return"], r["annual_volatility"], r["sharpe"]]
                for name, r in rep.items()]
        print(_table(headers, rows))
    if a.plot:
        from . import plots
        rets = table.returns()
        mu = rets.mean(axis=0) * a.periods
        cov = _cov(rets, a.shrink) * a.periods
        plots.plot_frontier(opt.efficient_frontier(mu, cov, 30),
                            {k: (r["annual_volatility"], r["expected_return"]) for k, r in rep.items()},
                            a.plot)
        print(f"\nchart: {a.plot}", file=sys.stderr)
    return 0


def _cmd_backtest(a) -> int:
    table = _load(a)
    rets = table.returns()
    if len(table.assets) == 1 and a.weights == "equal":
        r = rets[:, 0]
    else:
        r = pf.portfolio_returns(rets, _weights(a, table, rets))
    models = [s.strip() for s in a.models.split(",") if s.strip()]
    unknown = [x for x in models if x not in bt.MODELS]
    if unknown or not models:
        raise SystemExit(f"--models: unknown {unknown}; choose from {sorted(bt.MODELS)}")
    try:
        results = backtest_report(r, a.window, a.confidence, models)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if a.json:
        print(json.dumps({k: res.summary() for k, res in results.items()}, indent=2))
    else:
        keys = list(next(iter(results.values())).summary())
        print(_table(keys, [list(res.summary().values()) for res in results.values()]))
    if a.plot:
        from . import plots
        plots.plot_backtest(table.dates[a.window + 1:], r[a.window:],
                            {k: res.forecasts for k, res in results.items()}, a.plot, a.confidence)
        print(f"\nchart: {a.plot}", file=sys.stderr)
    return 0


def _multi_asset_args(sp: argparse.ArgumentParser, weights: bool = True) -> None:
    sp.add_argument("csv", help="wide CSV: a date column, then one price column per asset")
    sp.add_argument("--assets", help="comma-separated subset of columns (default: all)")
    if weights:
        sp.add_argument("--weights", default="equal",
                        help="'equal', 'min-variance', 'max-sharpe', 'risk-parity', "
                             "'A=0.6,B=0.4' or '0.6,0.4' (default: equal)")
    sp.add_argument("--shrink", action="store_true", help="use Ledoit-Wolf shrunk covariance")
    sp.add_argument("--risk-free", type=float, default=0.0, help="annual risk-free rate")
    sp.add_argument("--periods", type=int, default=m.TRADING_DAYS, help="periods per year")
    sp.add_argument("--json", action="store_true", help="print JSON instead of a table")
    sp.add_argument("--plot", metavar="FILE", help="write a chart (needs matplotlib)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="risklab", description="Portfolio risk analytics.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    rp = sub.add_parser("report", help="risk report for a CSV of prices")
    rp.add_argument("csv")
    rp.add_argument("--column")
    rp.add_argument("--periods", type=int, default=m.TRADING_DAYS)
    rp.add_argument("--confidence", type=float, default=0.95)

    pp = sub.add_parser("portfolio", help="multi-asset portfolio risk")
    _multi_asset_args(pp)
    pp.add_argument("--confidence", type=float, default=0.95)
    pp.add_argument("--horizon", type=int, default=10, help="Monte Carlo VaR horizon in periods")
    pp.add_argument("--sims", type=int, default=50_000)
    pp.add_argument("--seed", type=int, default=0)
    pp.set_defaults(func=_cmd_portfolio)

    op = sub.add_parser("optimize", help="compare long-only allocation strategies")
    _multi_asset_args(op, weights=False)
    op.set_defaults(func=_cmd_optimize)

    bp = sub.add_parser("backtest", help="backtest VaR models on an asset or portfolio")
    _multi_asset_args(bp)
    bp.add_argument("--window", type=int, default=250)
    bp.add_argument("--confidence", type=float, default=0.99)
    bp.add_argument("--models", default="historical,parametric")
    bp.set_defaults(func=_cmd_backtest)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "report":
        for k, val in report(load_prices(a.csv, a.column), a.periods, a.confidence).items():
            print(f"{k:>18}: {val:.4f}" if k != "periods" else f"{k:>18}: {int(val)}")
        return 0
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
