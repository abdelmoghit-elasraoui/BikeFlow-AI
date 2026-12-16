"""Stochastic risk scoring: Poisson/Skellam risk, service-level target and states."""

import math

import numpy as np
import pytest
from scipy.stats import poisson

from bikeflow.scoring import classify_stations, score_stations


def service_target(bikes, docks, dep, arr, z=1.645):
    active = bikes + docks
    required_bikes = dep + z * math.sqrt(dep)
    required_docks = arr + z * math.sqrt(arr)
    if active <= 0:
        return 0.0
    if required_bikes + required_docks <= active:
        return (required_bikes + active - required_docks) / 2
    total = required_bikes + required_docks
    return active * required_bikes / total if total > 0 else active / 2


def test_matches_brute_force_distribution():
    rng = np.random.default_rng(7)
    size = 20
    bikes = rng.integers(0, 12, size)
    docks = rng.integers(0, 12, size)
    capacity = bikes + docks + rng.integers(0, 5, size)
    dep = rng.uniform(0, 3, size)
    arr = rng.uniform(0, 3, size)
    scored = score_stations(bikes, docks, capacity, dep, arr)
    max_lambda = max(dep.max(), arr.max())
    length = max(8, int(math.ceil(max_lambda + 8 * math.sqrt(max_lambda) + 6)))
    ks = np.arange(length)
    ns = np.arange(-(length - 1), length)
    for i in range(size):
        dist = np.convolve(poisson.pmf(ks, arr[i]), poisson.pmf(ks, dep[i])[::-1])
        dist /= dist.sum()
        b, k = int(bikes[i]), int(docks[i])
        risk = (np.clip(-b - ns, 0, None) * dist).sum() + (np.clip(ns - k, 0, None) * dist).sum()
        assert scored["risk_score"][i] == pytest.approx(risk, abs=1e-9)
        assert scored["p_empty"][i] == pytest.approx(dist[ns < -b].sum(), abs=1e-9)
        assert scored["p_full"][i] == pytest.approx(dist[ns > k].sum(), abs=1e-9)
        assert scored["expected_bikes_shortfall"][i] == pytest.approx(
            (np.clip(-b - ns, 0, None) * dist).sum(), abs=1e-9
        )
        assert scored["expected_docks_shortfall"][i] == pytest.approx(
            (np.clip(ns - k, 0, None) * dist).sum(), abs=1e-9
        )
        target = service_target(b, k, float(dep[i]), float(arr[i]))
        rounded_target = int(math.floor(target + 0.5))
        assert scored["target_bikes"][i] == rounded_target
        assert scored["suggested_bikes"][i] == rounded_target - b
        active = b + k
        assert scored["imbalance_ratio"][i] == pytest.approx(
            abs(scored["suggested_bikes"][i]) / active if active else 0.0, abs=1e-9
        )


def test_full_station_at_night_gets_capacity_based_quantity():
    # 14 bikes, 0 docks, 19 capacity, one expected arrival in 30 min.
    result = score_stations([14], [0], [19], [0.0], [1.0])
    assert result["risk_score"][0] == pytest.approx(1.0, abs=0.05)
    assert result["p_full"][0] == pytest.approx(1 - math.exp(-1.0), abs=0.01)
    # target = (required_docks=2.645 ... centre of [0, 14 - 2.645]) = 5.68 -> 6
    assert result["target_bikes"][0] == 6
    assert result["suggested_bikes"][0] == -8
    assert result["imbalance_ratio"][0] == pytest.approx(8 / 14, abs=1e-3)


def test_large_full_station_gets_a_large_real_move():
    result = score_stations([72], [0], [76], [0.0], [0.07])
    assert result["risk_score"][0] == pytest.approx(0.07, abs=0.01)
    # Half of its 72 active slots is the target when flows are tiny.
    assert result["target_bikes"][0] == 36
    assert result["suggested_bikes"][0] == -36


def test_empty_station_with_departures_gets_a_real_quantity():
    result = score_stations([0], [20], [20], [2.0], [0.0])
    assert result["risk_score"][0] == pytest.approx(2.0, abs=1e-6)
    assert result["p_empty"][0] == pytest.approx(1 - math.exp(-2.0), abs=0.01)
    assert result["target_bikes"][0] == 12
    assert result["suggested_bikes"][0] == 12


def test_balanced_station_needs_no_move():
    result = score_stations([20], [20], [40], [1.0], [1.0])
    assert result["risk_score"][0] == pytest.approx(0.0, abs=1e-6)
    assert result["suggested_bikes"][0] == 0
    assert result["imbalance_ratio"][0] == 0
    recommendations, states = classify_stations(
        [20],
        [20],
        [40],
        result["risk_score"],
        result["suggested_bikes"],
        result["imbalance_ratio"],
    )
    assert recommendations == ["monitor"]
    assert states == ["normal"]


def test_quantities_vary_across_stations():
    cases = [(0, 20, 20), (20, 20, 40), (30, 0, 30), (5, 15, 20), (14, 0, 19), (10, 20, 30)]
    result = score_stations(
        [c[0] for c in cases], [c[1] for c in cases], [c[2] for c in cases], [0.0] * 6, [0.0] * 6
    )
    suggestions = result["suggested_bikes"].tolist()
    # Not a single fixed threshold: different occupancies yield different moves.
    assert len(set(suggestions)) >= 5
    assert max(suggestions) > 5 and min(suggestions) < -5


def test_risk_is_continuous_and_uncapped():
    risks = [
        score_stations([0], [20], [20], [flow], [0.0])["risk_score"][0]
        for flow in (0.5, 1.0, 2.0, 5.0)
    ]
    assert all(risks[i] < risks[i + 1] for i in range(len(risks) - 1))
    assert risks[-1] > 3.0  # well above the old saturation value


def test_degraded_and_unavailable_are_classified_before_moves():
    scored = score_stations([2, 0], [0, 0], [22, 22], [0.0, 0.0], [0.0, 0.0])
    recommendations, states = classify_stations(
        [2, 0],
        [0, 0],
        [22, 22],
        scored["risk_score"],
        scored["suggested_bikes"],
        scored["imbalance_ratio"],
    )
    assert recommendations == ["inspect", "unavailable"]
    assert states == ["degraded", "unavailable"]


def test_states_use_risk_and_imbalance():
    bikes, docks, capacity = [14, 3, 20], [0, 24, 20], [19, 30, 40]
    scored = score_stations(bikes, docks, capacity, [0.0, 1.0, 1.0], [1.0, 0.0, 1.0])
    recommendations, states = classify_stations(
        bikes,
        docks,
        capacity,
        scored["risk_score"],
        scored["suggested_bikes"],
        scored["imbalance_ratio"],
    )
    assert recommendations == ["remove_bikes", "add_bikes", "monitor"]
    # Full station: risk 1.0 -> critical. 3 bikes / 24 docks: move 12 of 27
    # active slots (imbalance 0.44) -> warning even though risk is only 0.02.
    assert states == ["critical", "warning", "normal"]
