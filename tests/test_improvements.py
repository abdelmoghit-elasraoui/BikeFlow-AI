"""Tests for evaluation, new feature groups, static features and warning eval."""

import gzip
import json

import numpy as np
import pandas as pd
import pytest

from bikeflow.features import (
    AREA_FEATURES,
    EVENT_FEATURES,
    add_area_context,
    add_daylight,
    add_events,
    feature_columns,
    load_events,
)
from bikeflow.model import (
    calibration_weight,
    fit_shrinkage_bins,
    run_training,
)
from bikeflow.school_calendar import add_school_features


def _write_test_snapshot(data_dir, poll_id, stations, now):
    from bikeflow.store import Store

    raw_dir = data_dir / "raw" / "gbfs" / "2026" / "01" / "01"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw = raw_dir / f"{poll_id}.json.gz"
    bundle = {
        "poll_id": poll_id,
        "station_status": {"payload": {"data": {"stations": stations}}},
        "station_information": {
            "payload": {
                "data": {
                    "stations": [{"station_id": s["station_id"], "capacity": 20} for s in stations]
                }
            }
        },
    }
    with gzip.open(raw, "wt", encoding="utf-8") as stream:
        json.dump(bundle, stream)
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
            "eligible_count": len(stations),
        }
    )


# -- new feature groups ---------------------------------------------------------
def test_daylight_is_seasonal_and_complete():
    frame = pd.DataFrame(
        {
            "window_start_utc": pd.to_datetime(
                [
                    "2026-06-21 16:00:00+00:00",  # summer solstice NY noon
                    "2026-12-21 17:00:00+00:00",  # winter solstice NY noon
                    "2026-06-21 04:00:00+00:00",  # midnight NY
                ],
                utc=True,
            )
        }
    )
    frame = add_daylight(frame)
    assert frame.daylight_minutes.iloc[0] > 14.5 * 60
    assert frame.daylight_minutes.iloc[1] < 10 * 60
    assert frame.is_dark.iloc[2] == 1
    assert frame.is_dark.iloc[0] == 0
    summer = frame.iloc[0]
    assert 4 * 60 < summer.sunrise_minute < 6 * 60
    assert 19 * 60 < summer.sunset_minute < 21 * 60


def test_school_calendar_flags_terms_breaks_and_weekends():
    frame = pd.DataFrame(
        {
            "window_start_utc": pd.to_datetime(
                [
                    "2026-11-25 15:00:00+00:00",  # ordinary Wednesday in term
                    "2026-11-26 15:00:00+00:00",  # Thanksgiving
                    "2026-07-15 15:00:00+00:00",  # summer weekday
                    "2026-11-28 15:00:00+00:00",  # Saturday
                ],
                utc=True,
            )
        }
    )
    frame = add_school_features(frame)
    assert frame.is_school_day.tolist() == [1, 0, 0, 0]
    assert frame.is_school_break.tolist() == [0, 1, 1, 0]


def test_area_features_join_and_leave_unseen_as_nan(tmp_path):
    assert set(AREA_FEATURES) <= set(feature_columns(["area"]))
    mapping = tmp_path / "mapping.csv"
    pd.DataFrame(
        {
            "trip_station_id": ["1"],
            "trip_lat_mean": [40.0],
            "trip_lon_mean": [-73.0],
            "mapping_status": ["matched"],
        }
    ).to_csv(mapping, index=False)
    context = pd.DataFrame({"station_code": [0], **{name: [1.5] for name in AREA_FEATURES}})
    frame = pd.DataFrame({"station_code": pd.Series([0, 2], dtype="int32")})
    frame = add_area_context(frame, context)
    assert frame.loc[0, "jobs_500m"] == 1.5
    assert np.isnan(frame.loc[1, "jobs_500m"])


def test_events_flags_nearby_station_and_window():
    context = pd.DataFrame(
        {
            "station_code": [0, 1],
            "latitude": [40.7510, 41.0],
            "longitude": [-73.9930, -73.9855],
        }
    )
    events = pd.DataFrame(
        {
            "venue": ["MSG"],
            "latitude": [40.7505],
            "longitude": [-73.9934],
            "start_utc": ["2026-12-01 00:00:00+00:00"],
            "end_utc": ["2026-12-01 03:00:00+00:00"],
        }
    )
    frame = pd.DataFrame(
        {
            "station_code": pd.Series([0, 1, 0], dtype="int32"),
            "window_start_utc": pd.to_datetime(
                [
                    "2026-12-01 01:00:00+00:00",
                    "2026-12-01 01:00:00+00:00",
                    "2026-12-02 01:00:00+00:00",
                ],
                utc=True,
            ),
        }
    )
    frame = add_events(frame, events, context)
    assert frame.event_within_1000m.tolist() == [1, 0, 0]
    assert frame.event_within_500m.tolist() == [1, 0, 0]
    assert set(EVENT_FEATURES) <= set(frame.columns)


def test_load_events_missing_file_returns_empty_schema(tmp_path):
    frame = load_events(tmp_path / "missing.csv")
    assert frame.empty
    assert set(frame.columns) == {"venue", "latitude", "longitude", "start_utc", "end_utc"}


# -- static feature build offline ----------------------------------------------
def test_static_area_features_build_from_cached_sources(tmp_path):
    from bikeflow.static_data import build_area_features

    cache = tmp_path / "sources"
    cache.mkdir()
    mapping = tmp_path / "mapping.csv"
    pd.DataFrame(
        {
            "trip_station_id": ["s1", "s2"],
            "trip_lat_mean": [40.7500, 40.9000],
            "trip_lon_mean": [-73.9900, -73.9000],
            "mapping_status": ["matched", "matched"],
        }
    ).to_csv(mapping, index=False)
    # PLUTO lots near s1
    pd.DataFrame(
        {
            "latitude": [40.7501, 40.7502],
            "longitude": [-73.9901, -73.9902],
            "unitsres": [10, 20],
            "unitstotal": [10, 20],
            "officearea": [1000, 2000],
            "comarea": [0, 0],
            "resarea": [500, 500],
            "landuse": [5, 5],
        }
    ).to_csv(cache / "pluto.csv.gz", index=False, compression="gzip")
    # Two tracts: one near s1, one near s2
    pd.DataFrame(
        {
            "tract": ["36061000100", "36081000100"],
            "latitude": [40.7505, 40.9005],
            "longitude": [-73.9905, -73.9005],
        }
    ).to_csv(cache / "tract_centroids.csv", index=False)
    pd.DataFrame({"tract": ["36061000100", "36081000100"], "population": [100, 5000]}).to_csv(
        cache / "acs_tracts.csv", index=False
    )
    pd.DataFrame({"tract": ["36061000100", "36081000100"], "jobs": [1000, 10]}).to_csv(
        cache / "lodes_tracts.csv", index=False
    )
    for name in ("subway", "parks", "universities", "water"):
        pd.DataFrame({"latitude": [40.7503], "longitude": [-73.9903]}).to_csv(
            cache / f"osm_{name}.csv.gz", index=False, compression="gzip"
        )
    out = tmp_path / "area.csv"
    frame = build_area_features(mapping, cache, out)
    assert len(frame) == 2
    assert set(AREA_FEATURES) <= set(frame.columns)
    assert out.exists()
    row = frame.set_index("station_id")
    assert row.loc["s1", "residents_500m"] == 100
    assert row.loc["s1", "jobs_500m"] == 1000
    assert row.loc["s1", "office_sqft_500m"] == 3000
    assert row.loc["s1", "subway_entrances_500m"] == 1
    assert row.loc["s2", "jobs_500m"] == 10


# -- model calibration / poisson decision ---------------------------------------
def test_shrinkage_bins_and_calibration_weight_lookup():
    truth = np.array([1.0] * 20 + [5.0] * 20)
    base = np.zeros(40)
    residual = truth * 0.5
    groups = np.array([0] * 20 + [1] * 20)
    weights = fit_shrinkage_bins(base, residual, truth, groups, 1.0, min_rows=10)
    assert weights["0"] == pytest.approx(1.5, abs=0.05 + 1.5)
    entry = {"mode": "hour", "global": 0.5, "bins": {"8": 1.5, "12": 0.0}}
    out = calibration_weight(entry, hours=np.array([8, 12, 9]))
    assert out.tolist() == [1.5, 0.0, 0.5]
    busy = {"mode": "busy", "global": 0.5, "thresholds": [1.0, 2.0, 3.0], "bins": {"0": 0.0}}
    assert calibration_weight(busy, base=np.array([0.5, 2.5])).tolist() == [0.0, 0.5]


def test_training_poisson_decision_and_shrinkage_hour(tiny_dataset, tmp_path):
    result = run_training(
        tiny_dataset,
        tmp_path / "models",
        "vtest",
        months=("tiny",),
        trees=30,
        shrinkage="hour",
        poisson=True,
        feature_groups=["calendar", "daylight", "school"],
    )
    version_dir = tmp_path / "models" / "vtest"
    metadata = result["metadata"]
    assert metadata["decision_model"]["objective"] == "poisson"
    assert metadata["shrinkage_mode"] == "hour"
    assert metadata["feature_columns"] == feature_columns(["calendar", "daylight", "school"])
    for horizon in (30, 60):
        for flow in ("departures", "arrivals"):
            assert (version_dir / f"{horizon}min_{flow}_poisson.txt").exists()
            assert (version_dir / f"{horizon}min_{flow}_poisson_base.npy").exists()
    assert isinstance(metadata["calibration"]["30min"]["departures"], dict)
    for horizon in (30, 60):
        for flow in ("departures", "arrivals"):
            calibration = metadata["decision_model"]["models"][f"{horizon}min"][flow]["calibration"]
            assert calibration["method"] == "validation_mean_ratio"
            assert 0.5 <= calibration["scale"] <= 2.0
            assert result["metrics"]["horizons"][f"{horizon}min"]["flows"][flow][
                "poisson_calibration_scale"
            ] == pytest.approx(calibration["scale"])


def test_api_uses_poisson_decision_model(tiny_dataset, tmp_path):
    from fastapi.testclient import TestClient

    from bikeflow.api import create_app

    run_training(
        tiny_dataset,
        tmp_path / "models",
        "vpois",
        months=("tiny",),
        trees=30,
        poisson=True,
    )
    data_dir = tmp_path / "data"
    now = pd.Timestamp.now(tz="UTC")
    station = {
        "station_id": "a",
        "num_bikes_available": 4,
        "num_docks_available": 20,
        "is_installed": 1,
        "is_renting": 1,
        "is_returning": 1,
        "last_reported": int(now.timestamp()),
    }
    _write_test_snapshot(data_dir, "poll1", [station], now)
    client = TestClient(create_app(tmp_path / "models" / "vpois", data_dir))
    forecast = client.get("/forecasts/a?horizon=30")
    assert forecast.status_code == 200, forecast.text
    body = forecast.json()
    assert body["forecast_departures"] >= 0
    assert body["forecast_arrivals"] >= 0
    assert body["decision_departures"] >= 0
    # Changing the decision-layer calibration must not change the L1 point
    # forecast shown to the dispatcher; it only moves the risk/scoring layer.
    metadata_path = tmp_path / "models" / "vpois" / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["decision_model"]["models"]["30min"]["departures"]["calibration"]["scale"] = 1000.0
    metadata_path.write_text(json.dumps(metadata))
    changed = (
        TestClient(create_app(tmp_path / "models" / "vpois", data_dir))
        .get("/forecasts/a?horizon=30")
        .json()
    )
    assert changed["forecast_departures"] == pytest.approx(body["forecast_departures"])
    assert changed["decision_departures"] > body["decision_departures"]
    assert changed["risk_score"] >= body["risk_score"]


# -- rolling evaluation and warning evaluation ----------------------------------
def test_rolling_origin_folds_are_chronological_and_non_overlapping(tiny_dataset):
    from bikeflow.evaluate import rolling_origin_folds

    folds = rolling_origin_folds(tiny_dataset, horizon=30, folds=2, min_train_days=0)
    assert len(folds) == 2
    for index, fold in enumerate(folds):
        assert fold["val_start"] < fold["test_start"] < fold["test_end"]
        if index:
            assert fold["test_start"] >= folds[index - 1]["test_end"]


def test_rolling_evaluate_reports_variant_improvement(tiny_dataset, tmp_path):
    from bikeflow.evaluate import rolling_evaluate

    report = rolling_evaluate(
        tiny_dataset,
        mapping_path=tmp_path / "missing.csv",
        variants=[
            {
                "name": "base",
                "feature_groups": ["calendar"],
                "trees": 15,
                "offset_statistic": "median",
            }
        ],
        folds=2,
        min_train_days=20,
        horizons=(30,),
        flows=("departures",),
        out_path=tmp_path / "rolling.json",
    )
    flow_report = report["variants"]["base"]["horizons"]["30min"]["flows"]["departures"]
    assert len(flow_report["folds"]) == 2
    assert flow_report["summary"]["folds"] == 2
    assert "improvement_pct" in flow_report["summary"]
    assert json.loads((tmp_path / "rolling.json").read_text())["variants"]["base"]


def _write_availability_polls(data_dir, day="2026-01-10"):
    """Polls every 5 minutes; station a empties halfway through window 01:00."""
    root = data_dir / "raw" / "gbfs" / "2026" / "01" / "10"
    root.mkdir(parents=True, exist_ok=True)
    stamps = pd.date_range(f"{day} 00:00", f"{day} 03:00", freq="5min", tz="UTC")
    for stamp in stamps:
        name = stamp.strftime("%Y%m%dT%H%M%S") + "000000Z-test.json.gz"
        if pd.Timestamp(f"{day} 01:00", tz="UTC") <= stamp < pd.Timestamp(f"{day} 01:30", tz="UTC"):
            bikes_a, docks_a = 0, 20
        else:
            bikes_a, docks_a = 8, 12
        status = [
            {
                "station_id": "a",
                "num_bikes_available": bikes_a,
                "num_docks_available": docks_a,
                "is_installed": 1,
                "is_renting": 1,
                "is_returning": 1,
            },
            {
                "station_id": "b",
                "num_bikes_available": 5,
                "num_docks_available": 15,
                "is_installed": 1,
                "is_renting": 1,
                "is_returning": 1,
            },
        ]
        information = [
            {"station_id": "a", "capacity": 20},
            {"station_id": "b", "capacity": 20},
        ]
        with gzip.open(root / name, "wt", encoding="utf-8") as stream:
            json.dump(
                {
                    "poll_id": name,
                    "station_status": {"payload": {"data": {"stations": status}}},
                    "station_information": {"payload": {"data": {"stations": information}}},
                },
                stream,
            )


def test_warning_eval_builds_outcomes_and_metrics(tiny_dataset, tmp_path):
    from bikeflow.warning_eval import (
        build_availability_outcomes,
        evaluate_warnings,
        warning_metrics,
    )

    run_training(tiny_dataset, tmp_path / "models", "vwarn", months=("tiny",), trees=20)
    metadata = json.loads((tmp_path / "models" / "vwarn" / "metadata.json").read_text())
    data_dir = tmp_path / "data"
    _write_availability_polls(data_dir)
    outcomes = build_availability_outcomes(
        data_dir,
        metadata["station_codes"],
        "2026-01-10 00:00",
        "2026-01-10 02:00",
        horizon=30,
        sample_minutes=10,
    )
    assert len(outcomes) == 2 * 4
    window = pd.Timestamp("2026-01-10 01:00", tz="UTC")
    by_window = outcomes[outcomes.window_start_utc == window].set_index("station_code")
    # station_code for "a" is 0 in the tiny model
    assert bool(by_window.loc[0, "went_empty"]) is True
    assert bool(by_window.loc[1, "went_empty"]) is False
    scored = outcomes.copy()
    scored["state"] = ["critical" if e else "normal" for e in scored.went_empty]
    scored["p_empty"] = scored.went_empty.astype(float)
    scored["p_full"] = 0.0
    scored["risk_score"] = scored.p_empty
    scored["priority_score"] = scored.p_empty
    metrics = warning_metrics(scored, horizon=30, topk=(1,))
    assert metrics["any_recall"] == 1.0
    assert metrics["topk_priority"]["precision_at_1"] == 0.5
    result = evaluate_warnings(
        tmp_path / "models" / "vwarn",
        data_dir,
        "2026-01-10 00:00",
        "2026-01-10 02:00",
        horizon=30,
        sample_minutes=10,
        out_path=tmp_path / "warn.json",
        window_chunk=2,
    )
    assert result["rows"] == 8
    assert result["windows"] == 4


def test_api_serves_model_with_area_school_daylight_and_events(tiny_dataset, tmp_path):
    from fastapi.testclient import TestClient

    from bikeflow.api import create_app

    mapping = tmp_path / "mapping.csv"
    pd.DataFrame(
        {
            "trip_station_id": ["a", "b"],
            "trip_lat_mean": [40.7500, 40.7000],
            "trip_lon_mean": [-73.9900, -73.9500],
            "mapping_status": ["matched", "matched"],
            "gbfs_station_id": ["a", "b"],
        }
    ).to_csv(mapping, index=False)
    area = tmp_path / "area.csv"
    pd.DataFrame({"station_id": ["a", "b"], **{name: [1.0, 2.0] for name in AREA_FEATURES}}).to_csv(
        area, index=False
    )
    events = tmp_path / "events.csv"
    pd.DataFrame(
        {
            "venue": ["venue"],
            "latitude": [40.75],
            "longitude": [-73.99],
            "start_utc": ["2026-01-15 00:00:00+00:00"],
            "end_utc": ["2026-01-15 03:00:00+00:00"],
        }
    ).to_csv(events, index=False)
    run_training(
        tiny_dataset,
        tmp_path / "models",
        "vfull",
        mapping_path=mapping,
        months=("tiny",),
        trees=20,
        feature_groups=["calendar", "daylight", "school", "area", "events"],
        area_path=area,
        events_path=events,
    )
    data_dir = tmp_path / "data"
    now = pd.Timestamp.now(tz="UTC")
    station = {
        "station_id": "a",
        "num_bikes_available": 4,
        "num_docks_available": 20,
        "is_installed": 1,
        "is_renting": 1,
        "is_returning": 1,
        "last_reported": int(now.timestamp()),
    }
    _write_test_snapshot(data_dir, "poll1", [station], now)
    client = TestClient(create_app(tmp_path / "models" / "vfull", data_dir))
    forecast = client.get("/forecasts/a?horizon=30")
    assert forecast.status_code == 200, forecast.text
    assert forecast.json()["model_fallback"] is False


def test_cold_start_evaluate_withheld_stations(tiny_dataset, tmp_path):
    from bikeflow.evaluate import cold_start_evaluate

    report = cold_start_evaluate(
        tiny_dataset,
        mapping_path=tmp_path / "missing.csv",
        variants=[{"name": "calendar", "feature_groups": ["calendar"], "trees": 10}],
        folds=1,
        min_train_days=20,
        holdout_fraction=0.5,
    )
    entry = report["variants"]["calendar"]["folds"]["1"]
    assert entry["heldout_stations"] == 1
    assert entry["test_rows"] > 0
    assert entry["mae"] >= 0


def test_warning_outcomes_mark_missing_unevaluable_and_match_inventory(tmp_path):
    from bikeflow.warning_eval import build_availability_outcomes, warning_metrics

    data_dir = tmp_path / "data"
    root = data_dir / "raw" / "gbfs" / "2026" / "01" / "10"
    root.mkdir(parents=True)
    for stamp in (
        pd.Timestamp("2026-01-10 01:00", tz="UTC"),
        pd.Timestamp("2026-01-10 01:32", tz="UTC"),
    ):
        name = stamp.strftime("%Y%m%dT%H%M%S") + "000000Z-test.json.gz"
        status = [
            {
                "station_id": "a",
                "num_bikes_available": 4,
                "num_docks_available": 16,
                "is_installed": 1,
                "is_renting": 1,
                "is_returning": 1,
            }
        ]
        information = [{"station_id": "a", "capacity": 20}]
        with gzip.open(root / name, "wt", encoding="utf-8") as stream:
            json.dump(
                {
                    "poll_id": name,
                    "station_status": {"payload": {"data": {"stations": status}}},
                    "station_information": {"payload": {"data": {"stations": information}}},
                },
                stream,
            )
    # The only later snapshot (01:32) is 2 minutes after the 01:30 horizon end:
    # matched at tolerance=2, missing at tolerance=1. No intermediate sample
    # was observed, so warning outcome is marked unevaluable, not a false negative.
    outcomes = build_availability_outcomes(
        data_dir,
        {"a": 0},
        "2026-01-10 01:00",
        "2026-01-10 02:00",
        horizon=30,
        sample_minutes=10,
        windows=[pd.Timestamp("2026-01-10 01:00", tz="UTC")],
        snapshot_tolerance_minutes=2,
        max_windows=1,
    )
    assert len(outcomes) == 1
    row = outcomes.iloc[0]
    assert bool(row.outcome_observed) is False
    assert bool(row.end_observed) is True
    assert int(row.end_bikes) == 4 and int(row.end_docks) == 16

    strict = build_availability_outcomes(
        data_dir,
        {"a": 0},
        "2026-01-10 01:00",
        "2026-01-10 02:00",
        horizon=30,
        sample_minutes=10,
        windows=[pd.Timestamp("2026-01-10 01:00", tz="UTC")],
        snapshot_tolerance_minutes=1,
        max_windows=1,
    )
    assert bool(strict.iloc[0].end_observed) is False

    scored = outcomes.copy()
    for column, value in (
        ("state", "normal"),
        ("p_empty", 0.1),
        ("p_full", 0.1),
        ("risk_score", 0.0),
        ("priority_score", 0.0),
        ("expected_bikes_after", 4.0),
        ("expected_docks_after", 16.0),
    ):
        scored[column] = value
    metrics = warning_metrics(scored, horizon=30, topk=(1,))
    assert metrics["rows"] == 0
    assert metrics["rows_total"] == 1
    assert metrics["unevaluable_rows"] == 1
    assert metrics["inventory_evaluable_rows"] == 1
    assert metrics["inventory_bikes_mae"] == 0.0
    assert metrics["inventory_docks_mae"] == 0.0


def test_evaluate_warning_lead_times(tiny_dataset, tmp_path):
    from bikeflow.warning_eval import evaluate_lead_times

    run_training(tiny_dataset, tmp_path / "models", "vlead", months=("tiny",), trees=20)
    data_dir = tmp_path / "data"
    _write_availability_polls(data_dir)
    report = evaluate_lead_times(
        tmp_path / "models" / "vlead",
        data_dir,
        "2026-01-10 00:00",
        "2026-01-10 02:00",
        horizon=30,
        sample_minutes=10,
        lead_times=(15,),
        window_chunk=2,
    )
    assert "15" in report["lead_times"]
    entry = report["lead_times"]["15"]
    assert entry["lead_minutes"] == 15
    assert entry["rows"] > 0
    assert "any_recall" in entry and "topk_priority_precision_at_10" in entry
