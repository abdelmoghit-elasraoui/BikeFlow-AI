"""Sprint 3 robustness checks: feeds, weather, DST, duplicate ingestion, bounds."""

import io
import json
from datetime import datetime, timezone
from urllib.error import URLError

import numpy as np
import pandas as pd
import pytest

from bikeflow import collector, gbfs, weather
from bikeflow.scoring import classify_stations, score_stations
from bikeflow.store import Store


def _feed_response(url, now, rows, information):
    if url == "https://example.com/discovery":
        data = {
            "feeds": [
                {"name": name, "url": "https://example.com/" + name}
                for name in ("station_information", "station_status")
            ]
        }
    elif url.endswith("station_information"):
        data = {"stations": information}
    else:
        data = {"stations": rows}
    return {
        "url": url,
        "retrieved_at": gbfs.utc_now(),
        "payload": {"data": data, "ttl": 60, "last_updated": now},
    }


def test_invalid_station_information_is_flagged_and_not_eligible(tmp_path, monkeypatch):
    now = int(datetime.now(timezone.utc).timestamp())
    row = {
        "station_id": "s1",
        "num_bikes_available": 4,
        "num_docks_available": 6,
        "is_installed": 1,
        "is_renting": 1,
        "is_returning": 1,
        "last_reported": now,
    }
    info = {
        "station_id": "s1",
        "name": "Bad capacity",
        "lat": 40.7,
        "lon": -74.0,
        "capacity": -5,
    }
    assert "invalid_capacity" in gbfs.validate_information(info)
    assert "invalid_lat" in gbfs.validate_information({**info, "lat": 999})
    monkeypatch.setattr(collector, "get_json", lambda url: _feed_response(url, now, [row], [info]))
    result = collector.collect_once(tmp_path, "https://example.com/discovery")
    assert result["invalid"] == 1
    assert result["eligible"] == 0
    assert collector.coverage(tmp_path)["polls"] == 1


def test_stale_feed_and_station_are_not_eligible(tmp_path, monkeypatch):
    now = int(datetime.now(timezone.utc).timestamp())
    old = now - 3600
    row = {
        "station_id": "s1",
        "num_bikes_available": 4,
        "num_docks_available": 6,
        "is_installed": 1,
        "is_renting": 1,
        "is_returning": 1,
        "last_reported": old,
    }
    info = {"station_id": "s1", "name": "Old", "lat": 40.7, "lon": -74.0, "capacity": 20}
    monkeypatch.setattr(collector, "get_json", lambda url: _feed_response(url, old, [row], [info]))
    result = collector.collect_once(tmp_path, "https://example.com/discovery")
    assert result["stale"] == 1
    assert result["eligible"] == 0
    assert result["invalid"] == 0


def test_duplicate_poll_insertion_is_idempotent(tmp_path):
    store = Store.from_data_dir(tmp_path)
    poll = {
        "id": "p1",
        "retrieved_at": "2026-12-16T08:00:00+00:00",
        "source_updated": "1",
        "status_hash": "h",
        "repeated_source": 0,
        "raw_path": "raw/x.gz",
        "station_count": 2,
        "invalid_count": 0,
        "stale_count": 0,
        "ttl": 60,
        "eligible_count": 2,
    }
    assert store.insert_poll(poll) == 1
    assert store.insert_poll(poll) == 0
    assert store.count_polls() == 1


def test_weather_payload_schema_and_range_validation():
    now = pd.Timestamp("2026-12-16T00:00:00Z")
    times = [now.isoformat(), (now + pd.Timedelta(hours=1)).isoformat()]
    hourly = {"time": times}
    for name in weather.RAW_FEATURES:
        hourly[name] = [1.0, 2.0]
    payload = {"hourly": hourly}
    assert weather.validate_weather_payload(payload) is True
    frame = weather._frame_from_payload(payload)
    assert len(frame) == 2 and frame.temperature_2m.iloc[0] == 1.0
    # Null measurement values are allowed (the API emits null for missing data).
    hourly["temperature_2m"] = [None, 2.0]
    assert weather.validate_weather_payload(payload) is True
    with pytest.raises(ValueError, match="invalid timestamp"):
        weather.validate_weather_payload({"hourly": {**hourly, "time": ["not-a-date"]}})
    with pytest.raises(ValueError, match="length"):
        weather.validate_weather_payload({"hourly": {**hourly, "temperature_2m": [1.0]}})
    with pytest.raises(ValueError, match="outside"):
        weather.validate_weather_payload(
            {"hourly": {**hourly, "relative_humidity_2m": [500.0, 2.0]}}
        )
    with pytest.raises(ValueError, match="missing"):
        incomplete = {k: v for k, v in hourly.items() if k != "wind_speed_10m"}
        weather.validate_weather_payload({"hourly": incomplete})
    with pytest.raises(ValueError, match="hourly"):
        weather._frame_from_payload({"not_hourly": {}})


def test_weather_request_retries_transient_failures(monkeypatch):
    payload = {"hourly": {"time": ["2026-12-16T00:00:00Z"]}}
    calls = {"count": 0}

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(request, timeout=40):
        calls["count"] += 1
        if calls["count"] == 1:
            raise URLError("temporary outage")
        return Response(json.dumps(payload).encode())

    monkeypatch.setattr(weather, "urlopen", fake_urlopen)
    monkeypatch.setattr(weather.time, "sleep", lambda *_: None)
    assert weather._request_json("https://example.com/weather", attempts=3) == payload
    assert calls["count"] == 2


def test_calendar_features_handle_dst_transitions():
    from bikeflow.features import add_calendar

    frame = pd.DataFrame(
        {
            "window_start_utc": pd.to_datetime(
                [
                    "2026-03-08 06:30:00+00:00",  # 01:30 EST
                    "2026-03-08 07:30:00+00:00",  # 03:30 EDT (spring forward)
                    "2026-11-01 05:30:00+00:00",  # 01:30 EDT
                    "2026-11-01 06:30:00+00:00",  # 01:30 EST (fall back)
                ],
                utc=True,
            )
        }
    )
    frame = add_calendar(frame)
    assert frame.hour.tolist() == [1, 3, 1, 1]
    assert frame.weekday.tolist() == [6, 6, 6, 6]
    assert frame.is_weekend.tolist() == [1, 1, 1, 1]


def test_quantity_bounds_and_degraded_recommendation():
    result = score_stations(
        bikes=[0, 20, 2, 10],
        docks=[20, 0, 0, 10],
        capacity=[20, 20, 30, 20],
        lambda_dep=[0.0, 0.0, 1.0, 1.0],
        lambda_arr=[0.0, 0.0, 1.0, 1.0],
    )
    recommendations, states = classify_stations(
        [0, 20, 2, 10],
        [20, 0, 0, 10],
        [20, 20, 30, 20],
        result["risk_score"],
        result["suggested_bikes"],
        result["imbalance_ratio"],
    )
    for index, (bikes, docks, suggested) in enumerate(
        zip([0, 20, 2, 10], [20, 0, 0, 10], result["suggested_bikes"])
    ):
        assert isinstance(int(suggested), int)
        assert -bikes <= int(suggested) <= docks
        assert 0 <= int(result["target_bikes"][index]) <= bikes + docks
    assert recommendations[2] == "inspect" and states[2] == "degraded"
    assert np.isfinite(result["risk_score"]).all()


def test_features_never_depend_on_labels_and_weather_does_not_look_ahead():
    from bikeflow.features import add_calendar, add_holidays
    from bikeflow.model import add_features

    stamps = pd.to_datetime(["2026-10-20 10:30:00+00:00", "2026-10-20 11:00:00+00:00"], utc=True)
    first = pd.DataFrame({"window_start_utc": stamps, "departures": [0, 0]})
    second = pd.DataFrame({"window_start_utc": stamps, "departures": [99, 250]})
    for frame in (first, second):
        add_features(frame)
        add_holidays(frame)
    feature_columns = [column for column in first.columns if column not in ("departures",)]
    pd.testing.assert_frame_equal(first[feature_columns], second[feature_columns])
    weather_frame = pd.DataFrame(
        {
            "weather_hour": pd.to_datetime(
                ["2026-10-20 10:00:00+00:00", "2026-10-20 11:00:00+00:00"], utc=True
            ),
            **{name: np.array([1.0, 2.0], dtype=np.float32) for name in weather.RAW_FEATURES},
        }
    )
    joined = weather.add_weather_features(pd.DataFrame({"window_start_utc": stamps}), weather_frame)
    # The 10:30 window uses the 10:00 forecast hour, never the later 11:00 value.
    assert joined.temperature_2m.tolist() == [1.0, 2.0]
    assert add_calendar(pd.DataFrame({"window_start_utc": stamps})).hour.tolist() == [6, 7]


def test_gbfs_http_client_retries_transient_failure(monkeypatch):
    payload = {"data": {"stations": []}}
    calls = {"count": 0}

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(request, timeout=25):
        calls["count"] += 1
        if calls["count"] == 1:
            raise URLError("temporary network failure")
        return Response(json.dumps(payload).encode())

    monkeypatch.setattr(gbfs, "urlopen", fake_urlopen)
    monkeypatch.setattr(gbfs.time, "sleep", lambda *_: None)
    result = gbfs.get_json("https://example.com/gbfs", attempts=3)
    assert calls["count"] == 2
    assert result["payload"] == payload
    with pytest.raises(ValueError, match="HTTPS"):
        gbfs.get_json("http://insecure.example/gbfs")
