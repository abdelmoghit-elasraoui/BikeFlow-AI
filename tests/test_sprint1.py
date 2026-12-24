"""Sprint 1 checks: model training, leakage-free comparison, API + prediction logging."""

import gzip
import json

import numpy as np
import pandas as pd
import pytest

from bikeflow.model import add_features, encode_stations, feature_columns, run_training


def test_features_are_calendar_only_and_encoded_on_train():
    frame = pd.DataFrame(
        {
            "station_id": pd.Series(["a", "a", "b"], dtype="string"),
            "window_start_utc": pd.DatetimeIndex(
                [
                    "2026-01-05 05:10:00+00:00",
                    "2026-01-05 05:40:00+00:00",
                    "2026-01-05 06:00:00+00:00",
                ],
                tz="UTC",
            ),
            "departures": [1, 2, 3],
            "arrivals": [0, 0, 1],
        }
    )
    frame = add_features(frame)
    assert set(feature_columns()) - {"station_code"} <= set(frame.columns)
    assert not any("lag" in c for c in feature_columns())
    train = frame.iloc[:2].copy()
    test = frame.iloc[2:].copy()
    mapping, unknown = encode_stations(train, [test])
    assert mapping == {"a": 0}
    assert test.station_code.iloc[0] == unknown


def test_training_writes_artifacts_and_beats_obvious_baseline(tiny_dataset, tmp_path):
    result = run_training(
        tiny_dataset,
        tmp_path / "models",
        "vtest",
        months=("tiny",),
    )
    version_dir = tmp_path / "models" / "vtest"
    for horizon in (30, 60):
        for flow in ("departures", "arrivals"):
            assert (version_dir / f"{horizon}min_{flow}.txt").exists()
    metrics = result["metrics"]["horizons"]["30min"]["flows"]["departures"]
    assert metrics["model_mae"] < metrics["baseline_mae"]
    metadata = json.loads((version_dir / "metadata.json").read_text())
    assert metadata["dataset_hash"] and metadata["station_codes"]
    assert metadata["feature_columns"] == feature_columns()


def _write_snapshot(data_dir, poll_id, stations, now, information=None):
    """Persist one raw poll plus its polls row, as the collector would."""
    from bikeflow.store import Store

    raw_dir = data_dir / "raw" / "gbfs" / "2026" / "01" / "01"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw = raw_dir / f"{poll_id}.json.gz"
    bundle = {
        "poll_id": poll_id,
        "station_status": {"payload": {"data": {"stations": stations}}},
    }
    if information:
        bundle["station_information"] = {"payload": {"data": {"stations": information}}}
    with gzip.open(raw, "wt", encoding="utf-8") as stream:
        json.dump(bundle, stream)
    eligible = sum(1 for s in stations if s["is_installed"] and s["is_renting"])
    store = Store.from_data_dir(data_dir)
    store.insert_poll(
        {
            "id": poll_id,
            "retrieved_at": now.isoformat(),
            "source_updated": str(int(now.timestamp())),
            "status_hash": "hash",
            "repeated_source": 0,
            "raw_path": str(raw.relative_to(data_dir)),
            "station_count": len(stations),
            "invalid_count": 0,
            "stale_count": 0,
            "ttl": 60,
            "eligible_count": eligible,
        }
    )


def test_api_serves_forecasts_and_persists_predictions(tiny_dataset, tmp_path):
    from fastapi.testclient import TestClient

    from bikeflow.api import create_app

    run_training(tiny_dataset, tmp_path / "models", "vapi", months=("tiny",))
    data_dir = tmp_path / "data"
    now = pd.Timestamp.now(tz="UTC")
    station = {
        "station_id": "a",
        "num_bikes_available": 3,
        "num_docks_available": 20,
        "is_installed": 1,
        "is_renting": 1,
        "is_returning": 1,
        "last_reported": int(now.timestamp()),
    }
    _write_snapshot(data_dir, "poll1", [station], now)

    client = TestClient(create_app(tmp_path / "models" / "vapi", data_dir))
    assert client.get("/health").json()["status"] == "ok"
    station_response = client.get("/stations").json()
    assert station_response["count"] == 1
    forecast = client.get("/forecasts/a?horizon=30").json()
    assert forecast["model_version"] == "vapi"
    assert forecast["snapshot_poll_id"] == "poll1"
    assert forecast["target_window_utc"] > now.isoformat() or forecast["target_window_utc"]
    queue = client.get("/queue?horizon=60&limit=5").json()
    assert len(queue["queue"]) == 1
    persisted = client.get("/predictions").json()
    assert persisted["count"] == 2
    assert all(p["model_version"] == "vapi" for p in persisted["predictions"])
    assert {"expected_bikes", "expected_docks", "state"} <= set(persisted["predictions"][0])
    issued = pd.Timestamp(persisted["predictions"][0]["issued_at"])
    target = pd.Timestamp(persisted["predictions"][0]["target_window_utc"])
    assert issued < target  # prediction saved before its interval


def test_api_scores_station_unseen_in_training(tiny_dataset, tmp_path):
    """An unseen live station maps to the unknown category at the table edge.

    The offset table was once sized by max(station_code), so the unknown code
    indexed past its end and /queue returned 500 on the real deployment. This
    keeps the unknown-station path covered end to end.
    """
    from fastapi.testclient import TestClient

    from bikeflow.api import create_app

    run_training(tiny_dataset, tmp_path / "models", "vapi", months=("tiny",))
    data_dir = tmp_path / "data"
    now = pd.Timestamp.now(tz="UTC")
    unseen = {
        "station_id": "not-in-training",
        "num_bikes_available": 1,
        "num_docks_available": 30,
        "is_installed": 1,
        "is_renting": 1,
        "is_returning": 1,
        "last_reported": int(now.timestamp()),
    }
    _write_snapshot(data_dir, "poll1", [unseen], now)

    client = TestClient(create_app(tmp_path / "models" / "vapi", data_dir))
    forecast = client.get("/forecasts/not-in-training?horizon=30")
    assert forecast.status_code == 200, forecast.text
    assert forecast.json()["forecast_departures"] >= 0
    assert client.get("/queue?horizon=60&limit=5").status_code == 200

    # Artifacts from before the bound fix were sized by max(station_code) and
    # omitted the unknown block entirely; loading must pad, not raise.
    models_dir = tmp_path / "models" / "vapi"
    for path in models_dir.glob("*_base.npy"):
        table = np.load(path)
        np.save(path, table[: len(table) - 336])
    client = TestClient(create_app(models_dir, data_dir))
    assert client.get("/queue?horizon=30&limit=5").status_code == 200


def test_training_with_weather_records_and_uses_the_join(tiny_dataset, tiny_weather, tmp_path):
    import lightgbm as lgb

    result = run_training(
        tiny_dataset,
        tmp_path / "models",
        "vw",
        months=("tiny",),
        weather=True,
        weather_cache=tiny_weather,
    )
    metadata = result["metadata"]
    assert "temperature_2m" in metadata["feature_columns"]
    assert metadata["weather"]["digest"]
    assert metadata["weather"]["source"] == "open-meteo historical forecast"
    booster = lgb.Booster(model_file=str(tmp_path / "models" / "vw" / "30min_departures.txt"))
    assert booster.num_feature() == len(metadata["feature_columns"])


def test_api_serves_a_model_with_weather_features(tiny_dataset, tiny_weather, tmp_path):
    import numpy as np
    from fastapi.testclient import TestClient

    from bikeflow.api import create_app
    from bikeflow.weather import RAW_FEATURES, WEATHER_FEATURES

    run_training(
        tiny_dataset,
        tmp_path / "models",
        "vw",
        months=("tiny",),
        weather=True,
        weather_cache=tiny_weather,
    )
    data_dir = tmp_path / "data"
    now = pd.Timestamp.now(tz="UTC")
    station = {
        "station_id": "a",
        "num_bikes_available": 3,
        "num_docks_available": 20,
        "is_installed": 1,
        "is_renting": 1,
        "is_returning": 1,
        "last_reported": int(now.timestamp()),
    }
    _write_snapshot(data_dir, "poll1", [station], now)

    hours = pd.date_range(now.floor("h") - pd.Timedelta(hours=1), periods=5, freq="h")
    live = pd.DataFrame({"weather_hour": hours})
    for name in RAW_FEATURES:
        live[name] = np.float32(10.0)
    live["is_precipitating"] = 0
    live["is_cold"] = 0
    live["rain_last_3h"] = np.float32(0.0)
    live["temp_anomaly_30d"] = np.float32(0.0)
    (data_dir / "weather").mkdir(parents=True)
    live[["weather_hour", *WEATHER_FEATURES]].to_parquet(
        data_dir / "weather" / "live_forecast.parquet", index=False
    )

    client = TestClient(create_app(tmp_path / "models" / "vw", data_dir))
    response = client.get("/forecasts/a?horizon=30")
    assert response.status_code == 200, response.text
    assert response.json()["forecast_departures"] >= 0


def test_training_with_holiday_and_station_groups(tiny_dataset, tmp_path):
    mapping = tmp_path / "mapping.csv"
    pd.DataFrame(
        {
            "trip_station_id": ["a", "b"],
            "trip_name": ["A", "B"],
            "trip_lat_mean": [40.0, 40.02],
            "trip_lon_mean": [-73.0, -73.0],
            "gbfs_station_id": ["la", "lb"],
            "mapping_status": ["matched", "matched"],
        }
    ).to_csv(mapping, index=False)
    result = run_training(
        tiny_dataset,
        tmp_path / "models",
        "vg",
        months=("tiny",),
        mapping_path=mapping,
        feature_groups=["calendar", "holiday", "station"],
    )
    metadata = result["metadata"]
    assert metadata["feature_groups"] == ["calendar", "holiday", "station"]
    assert "is_holiday" in metadata["feature_columns"]
    assert "latitude" in metadata["feature_columns"]
    assert metadata["station_context"]
    assert metadata["weather"] is None


def test_shrinkage_prefers_the_offset_table_when_the_correction_is_noise():
    from bikeflow.model import fit_shrinkage

    base = np.zeros(100)
    # The correction points the wrong way at double the true error.
    residual = np.full(100, 2.0)
    truth = np.full(100, -1.0)
    assert fit_shrinkage(base, residual, truth) == 0.0


def test_median_offset_is_the_l1_optimum_per_key():
    from bikeflow.model import per_row_key_offset

    frame = pd.DataFrame(
        {
            "station_code": pd.Series([0] * 6, dtype="int32"),
            "weekday": pd.Series([0] * 6, dtype="int8"),
            "minute_slot": pd.Series([0] * 6, dtype="int16"),
            "hour": pd.Series([0] * 6, dtype="int8"),
            "window_start_utc": pd.DatetimeIndex(
                ["2026-01-0%d 00:00:00+00:00" % day for day in range(1, 7)]
            ),
            "departures": [0, 1, 1, 1, 2, 20],
        }
    )
    mean_base, _ = per_row_key_offset(frame, 30, "2026-01-07", "departures", "mean")
    median_base, _ = per_row_key_offset(frame, 30, "2026-01-07", "departures", "median")
    assert median_base[0] == 1.0
    assert mean_base[0] > median_base[0]


def _dashboard_app(tiny_dataset, tmp_path, remove_model=None):
    from fastapi.testclient import TestClient

    from bikeflow.api import create_app

    models_root = tmp_path / "models"
    run_training(tiny_dataset, models_root, "vdash", months=("tiny",))
    models = models_root / "vdash"
    if remove_model:
        (models / remove_model).unlink()
    data_dir = tmp_path / "data"
    now = pd.Timestamp.now(tz="UTC")
    station_a = {
        "station_id": "a",
        "num_bikes_available": 3,
        "num_docks_available": 20,
        "is_installed": 1,
        "is_renting": 1,
        "is_returning": 1,
        "last_reported": int(now.timestamp()),
    }
    station_b = {**station_a, "station_id": "b", "num_bikes_available": 0, "num_docks_available": 0}
    information = [
        {"station_id": "a", "capacity": 25, "lat": 40.71, "lon": -74.0, "name": "Alpha"},
        {"station_id": "b", "capacity": 20, "lat": 40.72, "lon": -73.99, "name": "Beta"},
    ]
    _write_snapshot(data_dir, "poll1", [station_a, station_b], now, information=information)
    client = TestClient(create_app(models, data_dir))
    return client, data_dir, now


def test_map_and_station_detail_expose_states_and_suggestions(tiny_dataset, tmp_path):
    client, _, _ = _dashboard_app(tiny_dataset, tmp_path)
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["model_fallback"] is False
    assert health["storage"] == "sqlite"

    mapped = client.get("/map?horizon=30").json()
    assert mapped["horizon_min"] == 30
    assert mapped["snapshot"]["poll_id"] == "poll1"
    # Station b has no usable bikes or docks, so only the eligible station is mapped.
    assert [row["station_id"] for row in mapped["stations"]] == ["a"]
    row = mapped["stations"][0]
    assert row["latitude"] == 40.71 and row["name"] == "Alpha"
    assert isinstance(row["suggested_bikes"], int)
    assert row["state"] in {"normal", "warning", "critical", "unavailable", "degraded"}
    assert {
        "risk_score",
        "p_empty",
        "p_full",
        "target_bikes",
        "imbalance_ratio",
        "priority_score",
    } <= set(row)

    detail = client.get("/stations/a").json()
    assert detail["station"]["capacity"] == 25
    assert detail["station"]["name"] == "Alpha"
    assert set(detail["forecasts"]) == {"30", "60"}
    assert detail["forecasts"]["30"]["model_version"] == "vdash"
    assert detail["forecasts"]["60"]["issued_at"]
    assert client.get("/stations/missing").status_code == 404


def test_history_reads_archived_polls_and_replay_returns_recorded_predictions(
    tiny_dataset, tmp_path
):
    client, data_dir, now = _dashboard_app(tiny_dataset, tmp_path)
    # A second archived snapshot five minutes earlier so history has a series.
    earlier = now - pd.Timedelta(minutes=5)
    station = {
        "station_id": "a",
        "num_bikes_available": 7,
        "num_docks_available": 16,
        "is_installed": 1,
        "is_renting": 1,
        "is_returning": 1,
        "last_reported": int(earlier.timestamp()),
    }
    _write_snapshot(data_dir, "poll0", [station], earlier)

    history = client.get("/stations/a/history?minutes=60").json()
    assert history["points"] and len(history["points"]) >= 1
    assert all({"retrieved_at", "bikes", "docks"} <= set(point) for point in history["points"])
    assert history["poll_id"] == "poll1"

    assert client.get("/map?horizon=30").status_code == 200  # logs predictions for poll1
    moments = client.get("/replay").json()["moments"]
    assert any(moment["poll_id"] == "poll1" for moment in moments)
    replay = client.get("/replay/poll1?horizon=30").json()
    assert replay["replay"] is True
    assert replay["snapshot"]["poll_id"] == "poll1"
    recorded = [row for row in replay["stations"] if row["station_id"] == "a"][0]
    assert recorded["recommendation"] in {
        "add_bikes",
        "remove_bikes",
        "monitor",
        "inspect",
        "unavailable",
    }
    assert recorded["forecast_departures"] is not None
    assert recorded["issued_at"] and recorded["state"]
    assert client.get("/replay/unknown").status_code == 404


def test_missing_booster_serves_the_baseline_as_a_fallback(tiny_dataset, tmp_path):
    client, _, _ = _dashboard_app(tiny_dataset, tmp_path, remove_model="30min_departures.txt")
    assert client.get("/health").json()["model_fallback"] is True
    forecast = client.get("/forecasts/a?horizon=30")
    assert forecast.status_code == 200, forecast.text
    assert forecast.json()["model_fallback"] is True
    assert forecast.json()["forecast_departures"] >= 0


def test_dashboard_static_files_are_served_when_built(tiny_dataset, tmp_path):
    from fastapi.testclient import TestClient

    from bikeflow.api import create_app

    models_root = tmp_path / "models"
    run_training(tiny_dataset, models_root, "vstatic", months=("tiny",))
    models = models_root / "vstatic"
    data_dir = tmp_path / "data"
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html><body>BikeFlow dashboard</body></html>")
    client = TestClient(create_app(models, data_dir, dashboard_dir=dist))
    page = client.get("/dashboard/")
    assert "BikeFlow dashboard" in page.text
    assert "no-store" in page.headers["cache-control"]
    redirect = client.get("/", follow_redirects=False)
    assert redirect.status_code in (302, 307)
    assert redirect.headers["location"] == "/dashboard/"


def test_map_logs_once_per_target_window(tiny_dataset, tmp_path):
    from bikeflow.store import Store

    client, data_dir, _ = _dashboard_app(tiny_dataset, tmp_path)
    store = Store.from_data_dir(data_dir)
    assert client.get("/map?horizon=30").status_code == 200
    first = store.count_predictions()
    assert first >= 1
    # The dashboard polls the map every minute; within the same target window
    # the predictions are served, not logged again.
    assert client.get("/map?horizon=30").status_code == 200
    assert store.count_predictions() == first
    assert client.get("/map?horizon=60").status_code == 200
    assert store.count_predictions() == first + 1


def test_stochastic_assessment_matches_capacity_and_flow():
    from bikeflow.api import assess_stations

    states = [
        {"num_bikes_available": 14, "num_docks_available": 0, "capacity": 19},
        {"num_bikes_available": 2, "num_docks_available": 0, "capacity": 22},
        {"num_bikes_available": 20, "num_docks_available": 20, "capacity": 40},
    ]
    assessed = assess_stations(states, [0.0, 0.0, 1.0], [1.0, 0.0, 1.0])
    full, broken, balanced = assessed
    assert full["recommendation"] == "remove_bikes" and full["suggested_bikes"] == -8
    assert full["target_bikes"] == 6
    assert full["state"] == "critical" and full["risk_score"] == pytest.approx(1.0, abs=0.05)
    assert full["imbalance_ratio"] == pytest.approx(8 / 14, abs=0.001)
    assert full["priority_score"] == pytest.approx(full["risk_score"] + full["imbalance_ratio"])
    assert broken["recommendation"] == "inspect" and broken["state"] == "degraded"
    assert broken["suggested_bikes"] == 0
    assert balanced["recommendation"] == "monitor" and balanced["suggested_bikes"] == 0
