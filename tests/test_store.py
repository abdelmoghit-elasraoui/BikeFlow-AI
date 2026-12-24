"""Storage backends: SQLite and PostgreSQL share one interface and schema."""

import os
import sqlite3
from datetime import datetime, timezone

import pytest

from bikeflow.store import Store, migrate_sqlite, sqlite_url


def sqlite_store(tmp_path):
    instance = Store(sqlite_url(tmp_path / "observations.sqlite"))
    instance.init_schema()
    return instance


@pytest.fixture(params=["sqlite", "postgres"])
def store(request, tmp_path):
    if request.param == "sqlite":
        return sqlite_store(tmp_path)
    dsn = os.getenv("BIKEFLOW_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("BIKEFLOW_TEST_DATABASE_URL not set")
    instance = Store(dsn)
    instance.init_schema()
    with instance._connect() as conn:
        cursor = conn.cursor()
        cursor.execute("TRUNCATE polls, errors, predictions RESTART IDENTITY")
        cursor.close()
    return instance


def poll(poll_id, retrieved="2026-12-16T08:00:00+00:00", raw_path="raw/gbfs/x.json.gz"):
    return {
        "id": poll_id,
        "retrieved_at": retrieved,
        "source_updated": "1",
        "status_hash": "hash-" + poll_id,
        "repeated_source": 0,
        "raw_path": raw_path,
        "station_count": 2,
        "invalid_count": 0,
        "stale_count": 0,
        "ttl": 60,
        "eligible_count": 2,
    }


def prediction(poll_id, station="a", horizon=30, issued="2026-12-16T08:00:01+00:00", dep=1.0):
    return (
        issued,
        "2026-12-16T08:30:00+00:00",
        horizon,
        station,
        "v5",
        poll_id,
        dep,
        2.0,
        0.5,
        "monitor",
    )


def test_polls_errors_and_latest(store):
    store.insert_poll(poll("p1", "2026-12-16T08:00:00+00:00"))
    store.insert_poll(poll("p2", "2026-12-16T08:01:00+00:00"))
    assert store.latest_poll()["id"] == "p2"
    assert store.poll_by_id("p1")["raw_path"] == "raw/gbfs/x.json.gz"
    assert store.previous_status_hash() == "hash-p2"
    assert [row["retrieved_at"] for row in store.polls_for_coverage()] == [
        "2026-12-16T08:00:00+00:00",
        "2026-12-16T08:01:00+00:00",
    ]
    store.insert_error("2026-12-16T08:02:00+00:00", "boom")
    assert store.errors()[0]["message"] == "boom"


def test_tiny_prediction_values_round_trip(store):
    # Near-zero risk scores and forecast flows are valid; float4 ("real")
    # underflowed on PostgreSQL and turned /map and /queue into HTTP 500.
    store.insert_poll(poll("p1"))
    tiny = (1e-300, 1e-200, 1e-320, "monitor")
    store.record_predictions(
        [
            (
                "2026-12-16T08:00:01+00:00",
                "2026-12-16T08:30:00+00:00",
                30,
                "a",
                "v5",
                "p1",
                *tiny,
            )
        ]
    )
    row = store.recent_predictions(limit=1)[0]
    assert row["departures"] == pytest.approx(1e-300, rel=1e-12)
    assert row["arrivals"] == pytest.approx(1e-200, rel=1e-12)
    assert row["warning_score"] == pytest.approx(1e-320, rel=1e-12)


def test_repeated_predictions_for_one_snapshot_update_instead_of_duplicating(store):
    store.insert_poll(poll("p1"))
    store.record_predictions([prediction("p1", station="a", dep=1.0)])
    store.record_predictions([prediction("p1", station="a", dep=4.0)])
    rows = store.recent_predictions(10)
    assert len(rows) == 1
    assert rows[0]["departures"] == 4.0

    # A new snapshot for the same window and station is a separate row: issue
    # time is what lead-time evaluation needs.
    store.insert_poll(poll("p2", "2026-12-16T08:01:00+00:00"))
    store.record_predictions([prediction("p2", station="a")])
    assert store.count_predictions() == 2
    rows = store.recent_predictions(10)
    assert {row["snapshot_poll_id"] for row in rows} == {"p1", "p2"}
    assert store.window_logged("2026-12-16T08:30:00+00:00", 30, "v5") is True
    assert store.window_logged("2026-12-16T09:00:00+00:00", 30, "v5") is False


def test_evaluation_records_round_trip_and_survive_prediction_pruning(store):
    store.save_evaluation(
        "warning_eval_30min",
        "2026-12-24T10:00:00+00:00",
        {"rows": 10, "any_precision": 0.25},
    )
    assert store.count_evaluations() == 1
    rows = store.evaluations(limit=5)
    assert rows[0]["name"] == "warning_eval_30min"
    assert rows[0]["payload"]["rows"] == 10
    # Prediction retention never deletes evaluation history.
    store.prune_predictions(0)
    assert store.count_evaluations() == 1
    with pytest.raises(ValueError):
        store.save_evaluation("  ", "2026-12-24T10:00:00+00:00", {})


def test_pruning_drops_old_predictions_only(store):
    store.insert_poll(poll("old", "2026-10-01T00:00:00+00:00"))
    store.insert_poll(poll("new", "2026-12-16T00:00:00+00:00"))
    store.record_predictions(
        [
            prediction("old", station="a", issued="2026-10-01T00:00:01+00:00"),
            prediction("new", station="a", issued="2026-12-16T00:00:01+00:00"),
        ]
    )
    deleted = store.prune_predictions(30, now=datetime(2026, 12, 16, tzinfo=timezone.utc))
    assert deleted == 1
    assert [row["snapshot_poll_id"] for row in store.recent_predictions(10)] == ["new"]
    # Raw poll metadata is never pruned by prediction retention.
    assert store.count_polls() == 2


def test_replay_moments_group_by_poll_and_include_horizons(store):
    store.insert_poll(poll("p1", "2026-12-16T08:00:00+00:00"))
    store.record_predictions(
        [
            prediction("p1", station="a", horizon=30),
            prediction("p1", station="b", horizon=30),
            prediction("p1", station="a", horizon=60),
        ]
    )
    moments = store.replay_moments()
    assert len(moments) == 1
    assert moments[0]["poll_id"] == "p1"
    assert moments[0]["predictions"] == 3
    assert moments[0]["horizons"] == [30, 60]
    assert moments[0]["by_horizon"] == {"30": 2, "60": 1}
    rows = store.predictions_for_poll("p1", 30)
    assert len(rows) == 2


def test_legacy_sqlite_table_is_deduplicated_before_the_unique_index(tmp_path):
    path = tmp_path / "legacy.sqlite"
    db = sqlite3.connect(path)
    db.executescript(
        """
        CREATE TABLE predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, issued_at TEXT NOT NULL,
            target_window_utc TEXT NOT NULL, horizon_min INTEGER NOT NULL,
            station_id TEXT NOT NULL, model_version TEXT NOT NULL,
            snapshot_poll_id TEXT, departures REAL NOT NULL, arrivals REAL NOT NULL,
            warning_score REAL, recommendation TEXT
        );
        INSERT INTO predictions (issued_at,target_window_utc,horizon_min,station_id,model_version,
            snapshot_poll_id,departures,arrivals,warning_score,recommendation)
        VALUES ('t1','w',30,'a','v5','p1',1,1,0.1,'monitor'),
               ('t2','w',30,'a','v5','p1',9,1,0.1,'monitor');
        """
    )
    db.commit()
    db.close()
    instance = Store(sqlite_url(path))
    instance.init_schema()
    rows = instance.recent_predictions(10)
    assert len(rows) == 1 and rows[0]["departures"] == 9


def test_migrate_sqlite_copies_and_deduplicates(tmp_path):
    source_path = tmp_path / "source.sqlite"
    source = sqlite3.connect(source_path)
    source.executescript(
        """
        CREATE TABLE polls (
            id TEXT PRIMARY KEY, retrieved_at TEXT NOT NULL, source_updated TEXT,
            status_hash TEXT, repeated_source INTEGER, raw_path TEXT,
            station_count INTEGER, invalid_count INTEGER, stale_count INTEGER,
            ttl INTEGER, eligible_count INTEGER
        );
        CREATE TABLE errors (retrieved_at TEXT NOT NULL, message TEXT NOT NULL);
        CREATE TABLE predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, issued_at TEXT NOT NULL,
            target_window_utc TEXT NOT NULL, horizon_min INTEGER NOT NULL,
            station_id TEXT NOT NULL, model_version TEXT NOT NULL,
            snapshot_poll_id TEXT, departures REAL NOT NULL, arrivals REAL NOT NULL,
            warning_score REAL, recommendation TEXT
        );
        INSERT INTO polls VALUES ('p1','2026-12-16T08:00:00+00:00','1','h',0,'raw/x.gz',2,0,0,60,2);
        INSERT INTO errors VALUES ('2026-12-16T08:00:00+00:00','err');
        INSERT INTO predictions (issued_at,target_window_utc,horizon_min,station_id,model_version,
            snapshot_poll_id,departures,arrivals,warning_score,recommendation)
        VALUES ('t1','w',30,'a','v5','p1',1,1,0.1,'monitor'),
               ('t2','w',30,'a','v5','p1',2,1,0.1,'monitor');
        """
    )
    source.commit()
    source.close()
    target_url = sqlite_url(tmp_path / "target.sqlite")
    result = migrate_sqlite(source_path, target_url)
    assert result["source_polls"] == 1
    assert result["target_polls"] == 1
    assert result["target_predictions"] == 1
    assert result["target_errors"] == 1
    target = Store(target_url)
    assert target.recent_predictions(10)[0]["departures"] == 2
    # Re-running is idempotent for polls, predictions and errors.
    again = migrate_sqlite(source_path, target_url)
    assert again["target_polls"] == 1
    assert again["target_predictions"] == 1
    assert again["target_errors"] == 1
    assert again["copied_errors"] == 0


def test_api_serves_and_logs_against_postgres(tiny_dataset, tmp_path):
    """End-to-end: the API reads polls and writes predictions through PostgreSQL."""
    import gzip
    import json

    import pandas as pd
    from fastapi.testclient import TestClient

    from bikeflow.api import create_app
    from bikeflow.model import run_training

    dsn = os.getenv("BIKEFLOW_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("BIKEFLOW_TEST_DATABASE_URL not set")
    store = Store(dsn)
    store.init_schema()
    with store._connect() as conn:
        cursor = conn.cursor()
        cursor.execute("TRUNCATE polls, errors, predictions RESTART IDENTITY")
        cursor.close()

    run_training(tiny_dataset, tmp_path / "models", "vpg", months=("tiny",))
    data_dir = tmp_path / "data"
    raw_dir = data_dir / "raw" / "gbfs" / "2026" / "01" / "01"
    raw_dir.mkdir(parents=True)
    raw = raw_dir / "poll1.json.gz"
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
    with gzip.open(raw, "wt", encoding="utf-8") as stream:
        json.dump(
            {
                "poll_id": "poll1",
                "station_status": {"payload": {"data": {"stations": [station]}}},
                "station_information": {
                    "payload": {"data": {"stations": [{"station_id": "a", "capacity": 25}]}}
                },
            },
            stream,
        )
    store.insert_poll(
        {
            "id": "poll1",
            "retrieved_at": now.isoformat(),
            "source_updated": str(int(now.timestamp())),
            "status_hash": "h",
            "repeated_source": 0,
            "raw_path": str(raw.relative_to(data_dir)),
            "station_count": 1,
            "invalid_count": 0,
            "stale_count": 0,
            "ttl": 60,
            "eligible_count": 1,
        }
    )

    client = TestClient(create_app(tmp_path / "models" / "vpg", data_dir, store_url=dsn))
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/queue?horizon=30&limit=5").status_code == 200
    assert client.get("/forecasts/a?horizon=30").status_code == 200
    # Same snapshot, window, horizon and station: the forecast upserts the
    # queue row instead of duplicating it.
    assert store.count_predictions() == 1
    assert client.get("/queue?horizon=60&limit=5").status_code == 200
    assert store.count_predictions() == 2
    assert client.get("/predictions").json()["count"] == 2
