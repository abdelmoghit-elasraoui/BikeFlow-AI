"""Stochastic, capacity-aware station risk and move suggestions.

Forecast departures and arrivals are treated as independent Poisson counts with
means equal to the model's predicted flows. For a station with ``b`` bikes and
``k`` docks, the net change ``N = arrivals - departures`` is a Skellam
distribution, computed exactly by convolving the two Poisson probability mass
functions.

Two complementary numbers come out of one station:

Risk (probability layer)
    ``risk_score`` is the expected number of **blocked trips** in the window:

        E[max(0, -(b + N))]   blocked departures when the station runs out of bikes
      + E[max(0, N - k)]      blocked arrivals when the station runs out of docks

    a real number in trips per window (not a capped threshold), with ``p_empty``,
    ``p_full`` and both expected shortfalls exposed.

Target (decision layer)
    The bike count that covers the next window's demand at the 95% Poisson
    service level on both sides. ``req_bikes = lambda_dep + z*sqrt(lambda_dep)``
    and ``req_docks = lambda_arr + z*sqrt(lambda_arr)``. When both fit in the
    active slots ``b + k``, the target is the centre of the feasible range
    ``(req_bikes + active - req_docks) / 2``; when demand exceeds capacity the
    slots are split in proportion to the two requirements. With near-zero
    overnight flows the target becomes half the active slots, so a full or
    empty station still gets a real, capacity-sized move instead of a fixed ±3.

``suggested_bikes = round(target) - b`` and
``imbalance_ratio = |suggested_bikes| / active``. Stations whose active slots
are below ``DEGRADED_ACTIVE_RATIO`` of reported capacity are ``degraded``
(disabled docks or bikes), so a rebalancing move is not safe and the
recommendation is ``inspect``.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import poisson

RISK_CRITICAL = 0.5
"""Expected blocked trips in the window at or above which a station is critical."""

RISK_WARNING = 0.05
"""Expected blocked trips at or above which a station is a warning."""

IMBALANCE_CRITICAL = 0.5
"""Move / active slots at or above which a station is critical."""

IMBALANCE_WARNING = 0.25
"""Move / active slots at or above which a station is a warning."""

DEGRADED_ACTIVE_RATIO = 0.5
"""Active slots / capacity below which a station is considered degraded."""

SERVICE_Z = 1.645
"""95% Poisson service level for the target bikes."""

SCORE_FIELDS = (
    "risk_score",
    "p_empty",
    "p_full",
    "expected_bikes_shortfall",
    "expected_docks_shortfall",
    "target_bikes",
    "suggested_bikes",
    "imbalance_ratio",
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

        # Expected blocked departures E[max(0, -(b + N))] and blocked arrivals
        # E[max(0, N - k)] at the current state.
        blocked_dep = (-b) * cdf[index_empty] - cdf_n[index_empty]
        tail_probability = 1.0 - cdf[index_full]
        blocked_arr = (total_n - cdf_n[index_full]) - k * tail_probability
        out["risk_score"][i] = blocked_dep + blocked_arr
        out["expected_bikes_shortfall"][i] = blocked_dep
        out["expected_docks_shortfall"][i] = blocked_arr

    # Target bikes: centre of the 95% Poisson service range on both sides.
    active = bikes + docks
    required_bikes = lambda_dep + SERVICE_Z * np.sqrt(lambda_dep)
    required_docks = lambda_arr + SERVICE_Z * np.sqrt(lambda_arr)
    total_required = required_bikes + required_docks
    feasible = total_required <= active
    proportional = np.where(
        total_required > 0,
        active * required_bikes / np.maximum(total_required, 1e-9),
        active / 2.0,
    )
    target = np.where(
        active <= 0,
        0.0,
        np.where(feasible, (required_bikes + active - required_docks) / 2.0, proportional),
    )
    target_rounded = np.floor(target + 0.5)
    out["target_bikes"] = target_rounded
    out["suggested_bikes"] = target_rounded - bikes
    out["imbalance_ratio"] = np.abs(out["suggested_bikes"]) / np.maximum(active, 1)
    out["target_bikes"] = out["target_bikes"].astype(np.int64)
    out["suggested_bikes"] = out["suggested_bikes"].astype(np.int64)
    return out


def classify_stations(bikes, docks, capacity, risk_score, suggested_bikes, imbalance_ratio=None):
    """Recommendation and dashboard state for each station.

    Returns two lists of strings. Unavailable and degraded stations get no
    suggested move. Critical is expected blocked trips >= RISK_CRITICAL or a
    move covering >= IMBALANCE_CRITICAL of the active slots; warning uses
    RISK_WARNING / IMBALANCE_WARNING.
    """
    bikes = list(bikes)
    if imbalance_ratio is None:
        imbalance_ratio = [0.0] * len(bikes)
    recommendations = []
    states = []
    for b, k, cap, risk, suggested, imbalance in zip(
        bikes, docks, capacity, risk_score, suggested_bikes, imbalance_ratio
    ):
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
        if risk >= RISK_CRITICAL or imbalance >= IMBALANCE_CRITICAL:
            states.append("critical")
        elif risk >= RISK_WARNING or imbalance >= IMBALANCE_WARNING:
            states.append("warning")
        else:
            states.append("normal")
    return recommendations, states
