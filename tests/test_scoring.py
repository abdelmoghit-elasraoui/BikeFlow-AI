"""Stochastic risk scoring: Poisson/Skellam risk, target search and states."""

import math

import numpy as np
import pytest
from scipy.stats import poisson

from bikeflow.scoring import classify_stations, score_stations


def state(bikes, docks, capacity=0):
    return {"num_bikes_available": bikes, "num_docks_available": docks, "capacity": capacity}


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
        active = b + k
        risk = (np.clip(-b - ns, 0, None) * dist).sum() + (np.clip(ns - k, 0, None) * dist).sum()
        assert scored["risk_score"][i] == pytest.approx(risk, abs=1e-9)
        assert scored["p_empty"][i] == pytest.approx(dist[ns < -b].sum(), abs=1e-9)
        assert scored["p_full"][i] == pytest.approx(dist[ns > k].sum(), abs=1e-9)
        candidates = np.arange(active + 1)
        risks = (
            np.clip(-candidates[:, None] - ns[None, :], 0, None) @ dist
            + np.clip(ns[None, :] - (active - candidates[:, None]), 0, None) @ dist
        )
        best = risks.min()
        nearest = np.where(risks <= best + 0.005)[0]
        expected_target = nearest[np.argmin(np.abs(nearest - b))]
        assert scored["target_bikes"][i] == expected_target


def test_full_station_at_night_moves_just_enough():
    # 14 bikes, 0 docks, 19 capacity, one expected arrival in 30 minutes.
    # Moving 4 bikes creates docks until the expected blocked arrivals are
    # nearly zero; the old rule would always have said -3.
    result = score_stations([14], [0], [19], [0.0], [1.0])
    assert result["risk_score"][0] == pytest.approx(1.0, abs=0.05)
    assert result["p_full"][0] == pytest.approx(1 - math.exp(-1.0), abs=0.01)
    assert result["suggested_bikes"][0] == -4
    assert result["target_bikes"][0] == 10


def test_large_full_station_with_tiny_flow_moves_one_bike():
    result = score_stations([72], [0], [76], [0.0], [0.07])
    assert result["risk_score"][0] == pytest.approx(0.07, abs=0.01)
    assert result["suggested_bikes"][0] == -1


def test_empty_station_with_departures_gets_a_real_quantity():
    result = score_stations([0], [20], [20], [2.0], [0.0])
    assert result["risk_score"][0] == pytest.approx(2.0, abs=1e-6)
    assert result["p_empty"][0] == pytest.approx(1 - math.exp(-2.0), abs=0.01)
    assert result["suggested_bikes"][0] > 0
    assert result["target_bikes"][0] == 7


def test_balanced_station_needs_no_move():
    result = score_stations([20], [20], [40], [1.0], [1.0])
    assert result["risk_score"][0] == pytest.approx(0.0, abs=1e-6)
    assert result["suggested_bikes"][0] == 0
    recommendations, states = classify_stations(
        [20], [20], [40], result["risk_score"], result["suggested_bikes"]
    )
    assert recommendations == ["monitor"]
    assert states == ["normal"]


def test_risk_is_continuous_and_uncapped():
    # More expected flow on the same state gives a larger risk; sizes differ.
    risks = [
        score_stations([0], [20], [20], [flow], [0.0])["risk_score"][0]
        for flow in (0.5, 1.0, 2.0, 5.0)
    ]
    assert all(risks[i] < risks[i + 1] for i in range(len(risks) - 1))
    assert risks[-1] > 3.0  # well above the old saturation value


def test_degraded_and_unavailable_are_classified_before_moves():
    scored = score_stations([2, 0], [0, 0], [22, 22], [0.0, 0.0], [0.0, 0.0])
    recommendations, states = classify_stations(
        [2, 0], [0, 0], [22, 22], scored["risk_score"], scored["suggested_bikes"]
    )
    assert recommendations == ["inspect", "unavailable"]
    assert states == ["degraded", "unavailable"]


def test_states_follow_expected_blocked_trips():
    scored = score_stations(
        [14, 3, 20], [0, 24, 20], [19, 30, 40], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]
    )
    recommendations, states = classify_stations(
        [14, 3, 20], [0, 24, 20], [19, 30, 40], scored["risk_score"], scored["suggested_bikes"]
    )
    assert recommendations == ["remove_bikes", "add_bikes", "monitor"]
    assert states == ["critical", "normal", "normal"]
