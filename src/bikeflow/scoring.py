"""Stochastic, capacity-aware station risk and move suggestions.

Forecast departures and arrivals are treated as independent Poisson counts with
means equal to the model's predicted flows. For a station with ``b`` bikes and
``k`` docks, the net change ``N = arrivals - departures`` is a Skellam
distribution, computed exactly by convolving the two Poisson probability mass
functions.

The risk of a station is the expected number of **blocked trips** in the
window:

    E[max(0, -(b + N))]   blocked departures when the station runs out of bikes
  + E[max(0, N - k)]      blocked arrivals when the station runs out of docks

That is a real number in trips per window (not a capped threshold). The
suggested move is the integer number of bikes ``m`` so that the station starts
with ``b + m`` bikes and ``k - m`` docks (within the active slots ``b + k``)
that minimises the same expected blocked trips; moves whose improvement is
below ``MOVE_TOLERANCE`` are skipped so the suggestion is the smallest useful
change.

A station whose active slots are below ``DEGRADED_ACTIVE_RATIO`` of its reported
capacity is flagged degraded (disabled docks or bikes): a rebalancing move is
not safe, so the recommendation is to inspect it instead.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import poisson

RISK_CRITICAL = 0.5
"""Expected blocked trips in the window at or above which a station is critical."""

RISK_WARNING = 0.05
"""Expected blocked trips at or above which a station is a warning."""

DEGRADED_ACTIVE_RATIO = 0.5
"""Active slots / capacity below which a station is considered degraded."""

MOVE_TOLERANCE = 0.005
"""Improvement in expected blocked trips below which no move is suggested."""

SCORE_FIELDS = (
    "risk_score",
    "p_empty",
    "p_full",
    "expected_bikes_shortfall",
    "expected_docks_shortfall",
    "target_bikes",
)


def _poisson_length(max_lambda):
    # Tail mass beyond lambda + 8*sqrt(lambda) is < 1e-12 for these means.
    return max(8, int(math.ceil(max_lambda + 8 * math.sqrt(max_lambda) + 6)))


def score_stations(bikes, docks, capacity, lambda_dep, lambda_arr):
    """Return a dict of arrays with risk, probabilities, shortfalls and target.

    All inputs are equal-length sequences. ``bikes``/``docks`` are current
    counts, ``capacity`` the reported station capacity (0 if unknown), and
    ``lambda_dep``/``lambda_arr`` the predicted flows for the window.
    """
    bikes = np.asarray(bikes, dtype=np.int64)
    docks = np.asarray(docks, dtype=np.int64)
    capacity = np.asarray(capacity, dtype=np.int64)
    lambda_dep = np.clip(np.asarray(lambda_dep, dtype=np.float64), 0.0, None)
    lambda_arr = np.clip(np.asarray(lambda_arr, dtype=np.float64), 0.0, None)
    size = len(bikes)
    out = {name: np.zeros(size, dtype=np.float64) for name in SCORE_FIELDS}
    out["target_bikes"] = out["target_bikes"].astype(np.int64)
    out["p_empty"] = out["p_empty"].astype(np.float64)
    out["p_full"] = out["p_full"].astype(np.float64)
    if size == 0:
        return out

    max_lambda = float(max(lambda_dep.max(initial=0.0), lambda_arr.max(initial=0.0)))
    length = _poisson_length(max_lambda)
    ks = np.arange(length)
    pmf_dep = poisson.pmf(ks[:, None], lambda_dep[None, :]).T
    pmf_arr = poisson.pmf(ks[:, None], lambda_arr[None, :]).T
    # Convolution of arrivals with reversed departures: index j maps to
    # net N = j - (length - 1), from -(length - 1) to +(length - 1).
    n_values = np.arange(-(length - 1), length, dtype=np.float64)
    width = len(n_values)

    for i in range(size):
        b = int(bikes[i])
        k = int(docks[i])
        active = b + k
        if active <= 0:
            # Nothing usable: reported by the caller as unavailable.
            out["p_empty"][i] = 1.0
            out["p_full"][i] = 1.0
            out["target_bikes"][i] = 0
            continue
        distribution = np.clip(np.convolve(pmf_arr[i], pmf_dep[i][::-1]), 0.0, None)
        total = distribution.sum()
        if total > 0:
            distribution /= total
        cdf = np.concatenate(([0.0], np.cumsum(distribution)))
        cdf_n = np.concatenate(([0.0], np.cumsum(n_values * distribution)))
        total_n = cdf_n[-1]

        # Current state probabilities: P(b + N < 0) and P(k - N < 0).
        index_empty = min(max(length - 1 - b, 0), width)
        index_full = min(max(length + k, 0), width)
        out["p_empty"][i] = cdf[index_empty]
        out["p_full"][i] = 1.0 - cdf[index_full]

        # Risk for every candidate starting-bike count b' in [0, active].
        candidates = np.arange(active + 1, dtype=np.int64)
        # Blocked departures: E[max(0, -(b' + N))] = sum_{n < -b'} (-b' - n) p(n)
        index_dep = np.clip((length - 1) - candidates, 0, width)
        blocked_dep = (-candidates) * cdf[index_dep] - cdf_n[index_dep]
        # Blocked arrivals: E[max(0, N - (active - b'))] = sum_{n > u} (n - u) p(n)
        thresholds = active - candidates
        index_arr = np.clip(length + thresholds, 0, width)
        tail_probability = 1.0 - cdf[index_arr]
        tail_sum = total_n - cdf_n[index_arr]
        blocked_arr = tail_sum - thresholds * tail_probability
        risks = blocked_dep + blocked_arr

        out["risk_score"][i] = risks[b]
        out["expected_bikes_shortfall"][i] = blocked_dep[b]
        out["expected_docks_shortfall"][i] = blocked_arr[b]
        best = risks.min()
        near_best = np.where(risks <= best + MOVE_TOLERANCE)[0]
        out["target_bikes"][i] = near_best[np.argmin(np.abs(near_best - b))]
    out["suggested_bikes"] = out["target_bikes"] - bikes
    out["suggested_bikes"] = out["suggested_bikes"].astype(np.int64)
    out["target_bikes"] = out["target_bikes"].astype(np.int64)
    return out


def classify_stations(bikes, docks, capacity, risk_score, suggested_bikes):
    """Recommendation and dashboard state for each station.

    Returns two lists of strings. Unavailable and degraded stations get no
    suggested move; critical is expected blocked trips >= RISK_CRITICAL and
    warning >= RISK_WARNING.
    """
    recommendations = []
    states = []
    for b, k, cap, risk, suggested in zip(bikes, docks, capacity, risk_score, suggested_bikes):
        b = int(b)
        k = int(k)
        cap = int(cap)
        active = b + k
        if active <= 0:
            recommendations.append("unavailable")
            states.append("unavailable")
            continue
        if cap > 0 and active < DEGRADED_ACTIVE_RATIO * cap:
            recommendations.append("inspect")
            states.append("degraded")
            continue
        suggested = int(suggested)
        if suggested > 0:
            recommendations.append("add_bikes")
        elif suggested < 0:
            recommendations.append("remove_bikes")
        else:
            recommendations.append("monitor")
        if risk >= RISK_CRITICAL:
            states.append("critical")
        elif risk >= RISK_WARNING:
            states.append("warning")
        else:
            states.append("normal")
    return recommendations, states
