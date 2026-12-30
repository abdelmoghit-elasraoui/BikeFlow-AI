"""Failure-risk v8 pipeline, training, gate and queue split tests."""

import gzip
import json

import numpy as np
import pandas as pd

from bikeflow.failure import (
    build_failure_dataset,
    evaluate_failure_on_range,
    failure_feature_columns,
    failure_gate,
    load_failure_bundle,
    predict_failure_frame,
    recent_serving_frame,
    train_failure_models,
)
from bikeflow.live import list_polls
from bikeflow.model import run_training
from bikeflow.store import Store
from bikeflow.weather import WEATHER_FEATURES


def _write_poll(path, timestamp, bikes_by_station, docks_by_station):
    station_information = [
        {"station_id": sid, "capacity": 20, "lat": 40.75, "lon": -73.99, "name": sid}
        for sid in bikes_by_station
    ]
    station_status = [
        {
            "station_id": sid,
            "num_bikes_available": bikes_by_station[sid],
            "num_docks_available": docks_by_station[sid],
            "num_ebikes_available": 1 if bikes_by_station[sid] > 0 else 0,
            "num_bikes_disabled": 0,
            "num_docks_disabled": 0,
            "is_installed": 1,
            "is_renting": 1,
            "is_returning": 1,
            "last_reported": int(timestamp.timestamp()),
            "eightd_has_available_keys": False,
        }
        for sid in bikes_by_station
    ]
    bundle = {
        "poll_id": path.name,
        "station_information": {"payload": {"data": {"stations": station_information}}},
        "station_status": {"payload": {"data": {"stations": station_status}}},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump(bundle, stream)


def test_failure_dataset_builds_from_raw_snapshots(tmp_path):
    root = tmp_path / "raw" / "gbfs" / "2026" / "01" / "01"
    start = pd.Timestamp("2026-01-01T00:00:00+00:00")
    for minute in range(180):
        stamp = start + pd.Timedelta(minutes=minute)
        name = stamp.strftime("%Y%m%dT%H%M%S") + "000000Z-test.json.gz"
        # Station a drains periodically; station b fills; station c stays healthy.
        a_bikes = 0 if 20 <= minute < 40 or 80 <= minute < 100 or 140 <= minute < 165 else 5
        b_docks = 0 if 30 <= minute < 50 or 90 <= minute < 115 or 150 <= minute < 170 else 8
        _write_poll(
            root / name,
            stamp,
            {"a": a_bikes, "b": 6, "c": 7},
            {"a": 20 - a_bikes, "b": b_docks, "c": 8},
        )
    metadata = {
        "station_codes": {"a": 0, "b": 1, "c": 2},
        "station_context": {
            "0": [40.75, -73.99, 1],
            "1": [40.751, -73.991, 1],
            "2": [40.752, -73.992, 1],
        },
    }
    frame = build_failure_dataset(
        tmp_path,
        metadata,
        "2026-01-01 00:00",
        "2026-01-01 03:00",
        issue_step_minutes=15,
        horizons=(30, 60),
        duration_minutes=60,
        weather_cache=None,
    )
    expected = set(failure_feature_columns())
    assert expected <= set(frame.columns)
    assert len(frame) == 3 * 8
    assert frame["is_working"].sum() > 0
    assert frame["new_empty_30"].sum() > 0
    assert frame["new_full_30"].sum() > 0
    assert frame["outage_minutes_4h"].notna().all()


def _synthetic_failure_frame(seed=42, n_times=24, n_stations=30):
    rng = np.random.default_rng(seed)
    times = pd.date_range("2026-01-01", periods=n_times, freq="15min", tz="UTC")
    rows = []
    for ti, stamp in enumerate(times):
        for station in range(n_stations):
            low_bikes = rng.random() < 0.25
            low_docks = rng.random() < 0.25
            bikes = 1 if low_bikes else 8
            docks = 1 if low_docks else 8
            row = {name: 0.0 for name in failure_feature_columns()}
            row.update(
                {
                    "station_code": station,
                    "bikes": bikes,
                    "docks": docks,
                    "capacity": 20,
                    "bike_ratio": bikes / 20,
                    "dock_ratio": docks / 20,
                    "min_bikes_docks": min(bikes, docks),
                    "active_ratio": (bikes + docks) / 20,
                    "is_working": 1,
                    "is_empty": 0,
                    "is_full": 0,
                    "weekday": stamp.weekday(),
                    "hour": stamp.hour,
                    "minute_slot": stamp.hour * 60 + stamp.minute,
                    "is_weekend": int(stamp.weekday() >= 5),
                    "day_of_year": stamp.dayofyear,
                    "issue_time": stamp,
                    "window_start_utc": stamp,
                    "min_ratio": min(bikes, docks) / 20,
                    "current_imbalance": abs(bikes - docks) / (bikes + docks),
                    "observed_30": 1,
                    "observed_60": 1,
                    "observed_duration": True,
                }
            )
            # Make the label strongly learnable from low bikes / low docks.
            fail_empty = low_bikes and rng.random() < 0.8
            fail_full = low_docks and rng.random() < 0.8
            row["new_empty_30"] = fail_empty
            row["new_full_30"] = fail_full
            row["new_any_30"] = fail_empty or fail_full
            row["new_empty_60"] = fail_empty
            row["new_full_60"] = fail_full
            row["new_any_60"] = fail_empty or fail_full
            row["outage_minutes_4h"] = 60.0 if fail_empty or fail_full else 0.0
            rows.append(row)
    return pd.DataFrame(rows)


def test_failure_training_calibration_and_bundle(tmp_path):
    frame = _synthetic_failure_frame()
    models_dir = tmp_path / "models"
    base = models_dir / "v5"
    base.mkdir(parents=True)
    (base / "metadata.json").write_text(json.dumps({"version": "v5"}))
    result = train_failure_models(
        frame,
        models_dir,
        version="v8",
        base_flow_version="v5",
        trees=20,
        num_leaves=15,
    )
    assert result["version"] == "v8"
    assert (models_dir / "v8" / "failure_metadata.json").exists()
    loaded = json.loads((models_dir / "v8" / "metadata.json").read_text())
    assert loaded["version"] == "v8" and loaded["base_flow_version"] == "v5"
    bundle = load_failure_bundle(models_dir / "v8")
    assert bundle is not None
    predictions = predict_failure_frame(frame.iloc[:30], bundle, 30)
    assert {"new_empty", "new_full", "new_any", "outage_minutes_4h"} <= set(predictions)
    assert all(0 <= value <= 1 for value in predictions["new_any"])


def test_failure_gate_accepts_and_rejects():
    def report(model_p20, boundary_p20, bias, days=14):
        return {
            "version": "v8",
            "horizons": {
                "30min": {
                    "model": {
                        "new_any": {
                            "precision_at_20": model_p20,
                            "calibration_bias": bias,
                        }
                    },
                    "baselines": {"boundary_closeness": {"precision_at_20": boundary_p20}},
                    "slices": [{"date": f"day{i}"} for i in range(days)],
                },
                "60min": {
                    "model": {
                        "new_any": {
                            "precision_at_20": model_p20,
                            "calibration_bias": bias,
                        }
                    },
                    "baselines": {"boundary_closeness": {"precision_at_20": boundary_p20}},
                    "slices": [{"date": f"day{i}"} for i in range(days)],
                },
            },
        }

    accepted = failure_gate(report(0.50, 0.35, 0.01))
    assert accepted["accepted"] is True
    rejected = failure_gate(report(0.35, 0.35, 0.01))
    assert rejected["accepted"] is False
    miscalibrated = failure_gate(report(0.55, 0.30, 0.10))
    assert miscalibrated["accepted"] is False
    short = failure_gate(report(0.55, 0.30, 0.01, days=2))
    assert short["accepted"] is False
    assert short["checks"]["30min"]["enough_days"] is False
    overridden = failure_gate(report(0.55, 0.30, 0.01, days=2), min_eval_days=2)
    assert overridden["accepted"] is True
    assert failure_gate({})["accepted"] is False
    only_one = report(0.55, 0.30, 0.01)
    del only_one["horizons"]["60min"]
    assert failure_gate(only_one)["accepted"] is False


def test_recent_serving_frame_joins_weather_across_midnight(tmp_path):
    timestamps = pd.date_range("2026-01-01 23:58", periods=4, freq="1min", tz="UTC")
    for stamp in timestamps:
        directory = (
            tmp_path
            / "raw"
            / "gbfs"
            / f"{stamp.year:04d}"
            / f"{stamp.month:02d}"
            / f"{stamp.day:02d}"
        )
        name = stamp.strftime("%Y%m%dT%H%M%S") + "000000Z-test.json.gz"
        _write_poll(directory / name, stamp, {"a": 6, "b": 7}, {"a": 8, "b": 9})
    metadata = {
        "station_codes": {"a": 0, "b": 1},
        "station_context": {"0": [40.75, -73.99, 1], "1": [40.751, -73.991, 1]},
    }
    weather = pd.DataFrame(
        {
            "weather_hour": pd.to_datetime(["2026-01-02 00:00"], utc=True),
            **{name: [0.0] for name in WEATHER_FEATURES},
        }
    )
    weather["temperature_2m"] = 9.0
    frame, target, _ = recent_serving_frame(
        tmp_path,
        metadata,
        end_time="2026-01-02 00:02",
        weather=weather,
    )
    assert target == pd.Timestamp("2026-01-02 00:01", tz="UTC")
    assert len(frame) == 2
    assert frame["temperature_2m"].notna().all()
    assert (frame["temperature_2m"] == 9.0).all()
    polls = list_polls(tmp_path, "2026-01-01 23:55", "2026-01-02 00:05")
    assert len(polls) == 4


def test_chunked_failure_evaluation(tmp_path):
    root = tmp_path / "raw" / "gbfs" / "2026" / "01" / "01"
    start = pd.Timestamp("2026-01-01T00:00:00+00:00")
    for minute in range(180):
        stamp = start + pd.Timedelta(minutes=minute)
        name = stamp.strftime("%Y%m%dT%H%M%S") + "000000Z-test.json.gz"
        a_bikes = 0 if 20 <= minute < 40 or 80 <= minute < 100 or 140 <= minute < 165 else 5
        b_docks = 0 if 30 <= minute < 50 or 90 <= minute < 115 or 150 <= minute < 170 else 8
        _write_poll(
            root / name,
            stamp,
            {"a": a_bikes, "b": 6, "c": 7},
            {"a": 20 - a_bikes, "b": b_docks, "c": 8},
        )
    metadata = {
        "station_codes": {"a": 0, "b": 1, "c": 2},
        "station_context": {
            "0": [40.75, -73.99, 1],
            "1": [40.751, -73.991, 1],
            "2": [40.752, -73.992, 1],
        },
    }
    dataset = build_failure_dataset(
        tmp_path,
        metadata,
        "2026-01-01 00:00",
        "2026-01-01 03:00",
        issue_step_minutes=15,
        horizons=(30, 60),
        duration_minutes=60,
        weather_cache=None,
    )
    models = tmp_path / "models"
    train_failure_models(
        dataset,
        models,
        version="v8",
        base_flow_version=None,
        trees=5,
        num_leaves=4,
        min_child_samples=1,
    )
    report = evaluate_failure_on_range(
        tmp_path,
        metadata,
        "2026-01-01 00:00",
        "2026-01-01 03:00",
        models,
        "v8",
        horizons=(30, 60),
        weather_cache=None,
        chunk_days=1,
    )
    assert report["issue_times"] > 0
    assert report["horizons"]["30min"]["rows"] > 0
    assert report["horizons"]["60min"]["slices"][0]["date"] == "2026-01-01"


def test_api_queue_splits_already_failed_and_working(tiny_dataset, tmp_path):
    from fastapi.testclient import TestClient

    from bikeflow.api import create_app

    models = tmp_path / "models"
    run_training(tiny_dataset, models, "vflow", months=("tiny",), trees=15)
    data_dir = tmp_path / "data"
    now = pd.Timestamp.now(tz="UTC")
    raw_dir = data_dir / "raw" / "gbfs" / "2026" / "01" / "01"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw = raw_dir / "poll1.json.gz"
    bundle = {
        "poll_id": "poll1",
        "station_information": {
            "payload": {
                "data": {
                    "stations": [
                        {"station_id": "a", "capacity": 20},
                        {"station_id": "b", "capacity": 20},
                    ]
                }
            }
        },
        "station_status": {
            "payload": {
                "data": {
                    "stations": [
                        {
                            "station_id": "a",
                            "num_bikes_available": 8,
                            "num_docks_available": 10,
                            "num_ebikes_available": 2,
                            "is_installed": 1,
                            "is_renting": 1,
                            "is_returning": 1,
                            "last_reported": int(now.timestamp()),
                        },
                        {
                            "station_id": "b",
                            "num_bikes_available": 0,
                            "num_docks_available": 20,
                            "num_ebikes_available": 0,
                            "is_installed": 1,
                            "is_renting": 1,
                            "is_returning": 1,
                            "last_reported": int(now.timestamp()),
                        },
                    ]
                }
            }
        },
    }
    with gzip.open(raw, "wt", encoding="utf-8") as stream:
        json.dump(bundle, stream)
    Store.from_data_dir(data_dir).insert_poll(
        {
            "id": "poll1",
            "retrieved_at": now.isoformat(),
            "source_updated": str(int(now.timestamp())),
            "status_hash": "hash",
            "repeated_source": 0,
            "raw_path": str(raw.relative_to(data_dir)),
            "station_count": 2,
            "invalid_count": 0,
            "stale_count": 0,
            "ttl": 60,
            "eligible_count": 2,
        }
    )
    client = TestClient(create_app(models / "vflow", data_dir))
    response = client.get("/queue?horizon=30&limit=10")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["failure_model_loaded"] is False
    assert [row["station_id"] for row in body["queue"]] == ["a"]
    assert [row["station_id"] for row in body["already_failed"]] == ["b"]
    assert body["queue"][0]["queue_bucket"] == "about_to_fail"
    assert body["already_failed"][0]["already_empty"] is True
