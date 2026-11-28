"""Value at Risk and Conditional VaR (expected shortfall).

Losses are reported as positive fractions: VaR 0.02 at 95% means a 5% chance
of losing more than 2% over one period.
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np

from .metrics import _as_array


def _check_conf(confidence: float) -> None:
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")


def historical_var(returns, confidence: float = 0.95) -> float:
    """Empirical VaR: the negated lower ``1 - confidence`` quantile of returns."""
    _check_conf(confidence)
    r = _as_array(returns, "returns")
    return float(-np.quantile(r, 1 - confidence, method="lower"))


def parametric_var(returns, confidence: float = 0.95) -> float:
    """Gaussian VaR from sample mean and standard deviation."""
    _check_conf(confidence)
    r = _as_array(returns, "returns")
    if r.size < 2:
        raise ValueError("need at least two returns")
    z = NormalDist().inv_cdf(1 - confidence)
    return float(-(np.mean(r) + z * np.std(r, ddof=1)))


def cvar(returns, confidence: float = 0.95) -> float:
    """Historical expected shortfall: mean loss at or beyond the VaR threshold."""
    _check_conf(confidence)
    r = _as_array(returns, "returns")
    threshold = np.quantile(r, 1 - confidence, method="lower")
    return float(-np.mean(r[r <= threshold]))
