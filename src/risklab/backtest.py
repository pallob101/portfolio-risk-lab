"""VaR backtesting: rolling forecasts, exception counting and coverage tests.

A VaR model is "correct" at confidence c if losses exceed the forecast on a
fraction p = 1 - c of days, and those exceptions are independent over time.

* Kupiec (1995) proportion-of-failures test — is the exception rate p?
* Christoffersen (1998) independence test — do exceptions cluster?
* Conditional coverage — both jointly (LR_cc = LR_pof + LR_ind, chi2 with 2 dof).
* Basel traffic-light zone from the binomial distribution of exceptions.

All p-values use closed-form chi-square survival functions, so only NumPy is needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .metrics import _as_array
from .var import _check_conf, historical_var, parametric_var

VarModel = Callable[[np.ndarray, float], float]

MODELS: dict[str, VarModel] = {
    "historical": historical_var,
    "parametric": parametric_var,
}


def _xlogy(x: float, y: float) -> float:
    """x * log(y) with the convention 0 * log(0) = 0."""
    return 0.0 if x == 0 else x * math.log(y)


def chi2_sf(stat: float, dof: int) -> float:
    """Chi-square survival function for 1 or 2 degrees of freedom."""
    if stat < 0:
        raise ValueError("stat must be non-negative")
    if dof == 1:
        return math.erfc(math.sqrt(stat / 2))
    if dof == 2:
        return math.exp(-stat / 2)
    raise ValueError("only dof 1 and 2 are supported")


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), summed in log space for stability."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p == 0:
        return 1.0
    if p == 1:
        return 0.0
    logs = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        + i * math.log(p) + (n - i) * math.log1p(-p)
        for i in range(k + 1)
    ]
    m = max(logs)
    return min(1.0, math.exp(m) * sum(math.exp(v - m) for v in logs))


@dataclass(frozen=True)
class LRTest:
    """Result of a likelihood-ratio test: statistic, p-value and degrees of freedom."""
    statistic: float
    p_value: float
    dof: int

    def rejects(self, alpha: float = 0.05) -> bool:
        """True when the null hypothesis is rejected at significance ``alpha``."""
        return self.p_value < alpha


def kupiec_pof(n_obs: int, n_exceptions: int, confidence: float = 0.95) -> LRTest:
    """Kupiec proportion-of-failures likelihood-ratio test."""
    _check_conf(confidence)
    t, x = int(n_obs), int(n_exceptions)
    if t < 1 or not 0 <= x <= t:
        raise ValueError("need n_obs >= 1 and 0 <= n_exceptions <= n_obs")
    p = 1 - confidence
    phat = x / t
    log_null = _xlogy(t - x, 1 - p) + _xlogy(x, p)
    log_alt = _xlogy(t - x, 1 - phat) + _xlogy(x, phat)
    stat = max(0.0, -2 * (log_null - log_alt))
    return LRTest(stat, chi2_sf(stat, 1), 1)


def christoffersen_independence(hits) -> LRTest:
    """First-order Markov test that an exception today doesn't predict one tomorrow."""
    h = np.asarray(hits, dtype=bool)
    if h.ndim != 1 or h.size < 2:
        raise ValueError("hits must be 1-D with at least two observations")
    prev, curr = h[:-1], h[1:]
    n00 = int(np.sum(~prev & ~curr))
    n01 = int(np.sum(~prev & curr))
    n10 = int(np.sum(prev & ~curr))
    n11 = int(np.sum(prev & curr))
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    log_null = _xlogy(n00 + n10, 1 - pi) + _xlogy(n01 + n11, pi)
    log_alt = (_xlogy(n00, 1 - pi01) + _xlogy(n01, pi01)
               + _xlogy(n10, 1 - pi11) + _xlogy(n11, pi11))
    stat = max(0.0, -2 * (log_null - log_alt))
    return LRTest(stat, chi2_sf(stat, 1), 1)


def conditional_coverage(hits, confidence: float = 0.95) -> LRTest:
    """Christoffersen conditional coverage: Kupiec POF plus independence, chi-square(2)."""
    h = np.asarray(hits, dtype=bool)
    pof = kupiec_pof(h.size, int(h.sum()), confidence)
    ind = christoffersen_independence(h)
    stat = pof.statistic + ind.statistic
    return LRTest(stat, chi2_sf(stat, 2), 2)


def traffic_light(n_obs: int, n_exceptions: int, confidence: float = 0.99) -> str:
    """Basel zone: green below the 95% binomial quantile, red from 99.99%.

    With 250 days at 99% this gives green 0-4, yellow 5-9, red 10+ exceptions.
    """
    _check_conf(confidence)
    cdf = binom_cdf(int(n_exceptions), int(n_obs), 1 - confidence)
    if cdf < 0.95:
        return "green"
    if cdf < 0.9999:
        return "yellow"
    return "red"


def rolling_var(returns, window: int = 250, confidence: float = 0.95,
                model: str | VarModel = "historical") -> np.ndarray:
    """Out-of-sample one-step VaR forecasts.

    Element i is the forecast for returns[window + i], built only from the
    ``window`` returns before it, so there is no look-ahead.
    """
    _check_conf(confidence)
    r = _as_array(returns, "returns")
    fn = MODELS.get(model) if isinstance(model, str) else model
    if fn is None:
        raise ValueError(f"unknown model {model!r}; choose from {sorted(MODELS)} or pass a callable")
    if int(window) != window or not 2 <= window < r.size:
        raise ValueError("window must be an integer with 2 <= window < len(returns)")
    w = int(window)
    return np.array([fn(r[i - w:i], confidence) for i in range(w, r.size)])


@dataclass(frozen=True)
class BacktestResult:
    """Outcome of :func:`backtest_var`: exception counts, the three LR tests, the Basel zone,
    and the per-day ``forecasts`` and boolean ``hits`` aligned with the scored returns."""
    model: str
    confidence: float
    n_obs: int
    n_exceptions: int
    exception_rate: float
    expected_rate: float
    kupiec: LRTest
    independence: LRTest
    conditional: LRTest
    zone: str
    forecasts: np.ndarray
    hits: np.ndarray

    def summary(self) -> dict[str, float | str | int]:
        """Rounded headline numbers, as printed by ``risklab backtest``."""
        return {
            "model": self.model,
            "observations": self.n_obs,
            "exceptions": self.n_exceptions,
            "exception_rate": round(self.exception_rate, 4),
            "expected_rate": round(self.expected_rate, 4),
            "kupiec_p": round(self.kupiec.p_value, 4),
            "independence_p": round(self.independence.p_value, 4),
            "cond_coverage_p": round(self.conditional.p_value, 4),
            "zone": self.zone,
        }


def backtest_var(returns, window: int = 250, confidence: float = 0.95,
                 model: str | VarModel = "historical") -> BacktestResult:
    """Roll a VaR model through ``returns`` and score its exceptions."""
    r = _as_array(returns, "returns")
    forecasts = rolling_var(r, window, confidence, model)
    realized = r[int(window):]
    hits = -realized > forecasts
    t, x = hits.size, int(hits.sum())
    name = model if isinstance(model, str) else getattr(model, "__name__", "custom")
    return BacktestResult(
        model=name, confidence=confidence, n_obs=t, n_exceptions=x,
        exception_rate=x / t, expected_rate=1 - confidence,
        kupiec=kupiec_pof(t, x, confidence),
        independence=christoffersen_independence(hits),
        conditional=conditional_coverage(hits, confidence),
        zone=traffic_light(t, x, confidence),
        forecasts=forecasts, hits=hits,
    )
