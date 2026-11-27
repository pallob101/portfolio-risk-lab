"""Optional matplotlib charts for the CLI (``pip install portfolio-risk-lab[plot]``).

matplotlib is imported lazily so the core library keeps NumPy as its only dependency.
Each function writes a PNG (or any format matplotlib infers from the suffix) and
returns the path.
"""

from __future__ import annotations

import numpy as np


def _pyplot():
    try:
        import matplotlib
    except ImportError:
        raise SystemExit("plotting needs matplotlib: pip install 'portfolio-risk-lab[plot]'") from None
    matplotlib.use("Agg")  # headless: never open a window
    import matplotlib.pyplot as plt
    return plt


def _ticks(ax, dates: list[str], n: int = 6) -> None:
    idx = np.linspace(0, len(dates) - 1, min(n, len(dates))).round().astype(int)
    ax.set_xticks(idx)
    ax.set_xticklabels([dates[i] for i in idx], rotation=0, fontsize=8)


def plot_portfolio(dates: list[str], returns, path: str, title: str = "Portfolio") -> str:
    """Growth of 1 and drawdown, stacked."""
    plt = _pyplot()
    r = np.asarray(returns, dtype=float)
    wealth = np.concatenate([[1.0], np.cumprod(1 + r)])
    dd = wealth / np.maximum.accumulate(wealth) - 1
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1]})
    a1.plot(wealth, color="#2b6cb0", lw=1.4)
    a1.set_ylabel("growth of 1")
    a1.set_title(title)
    a1.grid(alpha=0.3)
    a2.fill_between(np.arange(dd.size), dd, 0, color="#c53030", alpha=0.35, lw=0)
    a2.set_ylabel("drawdown")
    a2.grid(alpha=0.3)
    _ticks(a2, dates[: wealth.size])
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_backtest(dates: list[str], realized, forecasts: dict[str, np.ndarray], path: str,
                  confidence: float) -> str:
    """Realized P&L against each model's VaR line, with exceptions marked."""
    plt = _pyplot()
    x = np.arange(len(realized))
    pnl = np.asarray(realized, dtype=float)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(x, pnl, color="#a0aec0", width=1.0, label="daily return")
    colors = ["#2b6cb0", "#dd6b20", "#2f855a", "#6b46c1"]
    markers = ["o", "x", "^", "s"]
    for (name, f), color, mk in zip(forecasts.items(), colors, markers):
        hit = -pnl > f
        ax.plot(x, -f, color=color, lw=1.2, label=f"-VaR {name} ({int(hit.sum())} exceptions)")
        ax.scatter(x[hit], pnl[hit], color=color, marker=mk, s=22, zorder=3)
    ax.set_title(f"VaR backtest at {confidence:.0%} (markers = exceptions)")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3)
    _ticks(ax, dates)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_frontier(frontier, portfolios: dict[str, tuple[float, float]], path: str) -> str:
    """Efficient frontier (vol, return) with named portfolios marked."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([p.volatility for p in frontier], [p.target_return for p in frontier], color="#2b6cb0", lw=1.6,
            label="long-only frontier")
    for name, (vol, ret) in portfolios.items():
        ax.scatter([vol], [ret], s=40, zorder=3)
        ax.annotate(name, (vol, ret), textcoords="offset points", xytext=(6, -4), fontsize=8)
    ax.set_xlabel("annual volatility")
    ax.set_ylabel("annual return")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
