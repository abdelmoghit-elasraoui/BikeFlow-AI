"""Scheduled MLOps loop, label matching, promotion trigger and MLflow REST."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pandas as pd
import pytest

from bikeflow.mlops import (
    archive_available,
    evaluate_logged_predictions,
    latest_targets_dir,
    mlops_evaluate,
    mlops_train_if_needed,
    month_bounds,
    next_month_tag,
    next_targets_version,
)
from bikeflow.model import run_training
from bikeflow.store import Store, sqlite_url


def _write_manifest(processed_dir, month="202602"):
    processed_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "generated_at": "2026-03-01T00:00:00+00:00",
        "months": [
            {
                "archive": f"{month}-citibike-tripdata.zip",
                "start_min_utc": "2026-02-01 04:00:00+00:00",
                "start_max_utc": "2026-03-01 18:00:00+00:00",
            }
        ],
        "stations": 2,
        "test_start": "2026-02-15",
    }
    (processed_dir / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def test_month_helpers_and_target_version_detection(tmp_path):
    assert next_month_tag("202611") == "202612"
    assert next_month_tag("202612") == "202701"
    with pytest.raises(ValueError):
        next_month_tag("2026")
    start, end = month_bounds("202612")
    assert start.isoformat() == "2026-12-01T00:00:00+00:00"
    assert end.isoformat() == "2027-01-01T00:00:00+00:00"
    processed = tmp_path / "processed"
    for version in ("v2", "v3"):
        _write_manifest(processed / version)
    assert latest_targets_dir(processed).name == "v3"
    assert next_targets_version(processed) == "v4"


def test_archive_availability_and_download_progress(tmp_path):
    from bikeflow.mlops import download_archive

    class Response:
        def __init__(self, body=b"", status=200, length=None):
            self.body = body
            self.status = status
            self.headers = {"Content-Length": str(length if length is not None else len(body))}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size=-1):
            part, self.body = self.body[:size], self.body[size:]
            return part

    def not_found(request, timeout=20):
        raise __import__("urllib.error").error.HTTPError(request.full_url, 404, "no", {}, None)

    assert archive_available("http://example/202612.zip", opener=not_found) is False
    assert archive_available("http://example/202612.zip", opener=lambda *a, **k: Response()) is True
    path = download_archive(
        "http://example/202612.zip",
        tmp_path / "202612-citibike-tripdata.zip",
        opener=lambda *a, **k: Response(b"x" * 100, length=100),
        chunk_size=16,
        progress_bytes=32,
    )
    assert path.exists() and path.stat().st_size == 100


def test_evaluate_logged_predictions_matches_live_ids_to_trip_labels(tiny_dataset, tmp_path):
    mapping = tmp_path / "mapping.csv"
    pd.DataFrame(
        {
            "trip_station_id": ["a", "b"],
            "gbfs_station_id": ["live-a", "live-b"],
            "mapping_status": ["matched", "matched"],
        }
    ).to_csv(mapping, index=False)
    db_url = sqlite_url(tmp_path / "store.sqlite")
    store = Store(db_url)
    store.init_schema()
    target_time = "2026-01-10T16:30:00+00:00"
    # tiny_dataset has station "a" departure 1 at 16:30 and station "b" arrival 1 at 08:30.
    store.record_predictions(
        [
            (
                "2026-01-10T16:00:00+00:00",
                target_time,
                30,
                "live-a",
                "vtest",
                "poll",
                5.0,
                0.0,
                None,
                None,
                None,
                None,
                None,
            ),
            (
                "2026-01-10T16:00:00+00:00",
                target_time,
                60,
                "live-missing",
                "vtest",
                "poll",
                1.0,
                1.0,
                None,
                None,
                None,
                None,
                None,
            ),
        ]
    )
    result = evaluate_logged_predictions(
        db_url,
        tmp_path,
        tiny_dataset,
        "202601",
        mapping,
    )
    assert result["prediction_rows"] == 2
    assert result["matched_rows"] == 1
    assert result["unmatched_station_rows"] == 1
    report = result["horizons"]["30min"]["models"]["vtest"]
    assert report["rows"] == 1
    # Station "a" has 2 departures at 16:30; prediction 5 => MAE 3.
    assert report["departures_mae"] == pytest.approx(3.0)
    assert report["arrivals_mae"] == pytest.approx(0.0)


def test_mlops_evaluate_no_labels_sets_state_and_retrain_flag(tiny_dataset, tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    processed = data_dir / "processed"
    target_dir = processed / "v1"
    target_dir.mkdir(parents=True)
    # Point the tiny target parquet dirs at v1 by copying the fixture structure.
    for horizon in (30, 60):
        source = tiny_dataset / f"targets_{horizon}min"
        dest = target_dir / f"targets_{horizon}min"
        dest.mkdir()
        for path in source.glob("*.parquet"):
            (dest / path.name).write_bytes(path.read_bytes())
    _write_manifest(target_dir)
    (data_dir / "active_model").write_text("v5\n")
    models = data_dir / "models"
    active_dir = models / "v5"
    active_dir.mkdir(parents=True)
    (active_dir / "metadata.json").write_text("{}")
    drift = {"generated_at": "2026-03-01T00:00:00+00:00", "status": "ok"}
    (data_dir / "drift_latest.json").write_text(json.dumps(drift))
    reports = tmp_path / "reports"
    monkeypatch.setattr("bikeflow.mlops.archive_available", lambda *a, **k: False)
    state = mlops_evaluate(
        data_dir,
        models,
        processed_root=processed,
        mapping_path=tmp_path / "missing.csv",
        reports_dir=reports,
        state_out=data_dir / "mlops" / "state.json",
    )
    assert state["fresh_labels"] is False
    assert state["retrain_required"] is False
    assert state["active_version"] == "v5"
    assert state["next_expected_month"] == "202603"
    assert (data_dir / "mlops" / "state.json").exists()
    # A drift alert now triggers retraining even without new labels.
    (data_dir / "drift_latest.json").write_text(
        json.dumps({"generated_at": "2026-03-02T00:00:00+00:00", "status": "drift"})
    )
    state = mlops_evaluate(
        data_dir,
        models,
        processed_root=processed,
        mapping_path=tmp_path / "missing.csv",
        reports_dir=reports,
        state_out=data_dir / "mlops" / "state.json",
    )
    assert state["monitoring_warrants_retrain"] is True
    assert state["retrain_required"] is True


def test_mlops_evaluate_fresh_archive_extends_and_evaluates(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    processed = data_dir / "processed"
    _write_manifest(processed / "v1", month="202602")
    (data_dir / "active_model").write_text("v5\n")
    (data_dir / "models" / "v5").mkdir(parents=True)
    (data_dir / "models" / "v5" / "metadata.json").write_text("{}")
    (data_dir / "drift_latest.json").write_text(
        json.dumps({"generated_at": "2026-03-02T00:00:00+00:00", "status": "ok"})
    )
    monkeypatch.setattr("bikeflow.mlops.archive_available", lambda *a, **k: True)

    def fake_download(url, path, **kwargs):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"zip")
        return path

    monkeypatch.setattr("bikeflow.mlops.download_archive", fake_download)

    def fake_extend(previous_dir, archive, mapping_path, out_dir, month_tag):
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest = _write_manifest(out_dir, month=month_tag)
        manifest["months"].insert(0, {"archive": "202602-citibike-tripdata.zip"})
        (out_dir / "manifest.json").write_text(json.dumps(manifest))
        return manifest

    monkeypatch.setattr("bikeflow.incremental.extend_targets", fake_extend)
    monkeypatch.setattr(
        "bikeflow.mlops.evaluate_active_on_month",
        lambda *a, **k: {"model_version": "v5", "horizons": {}},
    )
    monkeypatch.setattr(
        "bikeflow.mlops.evaluate_logged_predictions",
        lambda *a, **k: {"month": "202603", "prediction_rows": 0, "matched_rows": 0},
    )
    state = mlops_evaluate(
        data_dir,
        data_dir / "models",
        processed_root=processed,
        mapping_path=tmp_path / "missing.csv",
        reports_dir=tmp_path / "reports",
        state_out=data_dir / "mlops" / "state.json",
        fetch_weather=False,
        active_version="v5",
    )
    assert state["fresh_labels"] is True
    assert state["new_month"] == "202603"
    assert state["retrain_required"] is True
    assert Path(state["latest_targets_dir"]).name == "v2"
    assert Path(state["flow_eval_path"]).exists()
    assert Path(state["prediction_outcomes_path"]).exists()
    assert state["archive_path"].endswith("202603-citibike-tripdata.zip")


def test_mlops_train_if_needed_runs_training_and_promotion_gate(tiny_dataset, tmp_path):
    models = tmp_path / "models"
    data_dir = tmp_path / "data"
    state_path = data_dir / "mlops" / "state.json"
    state_path.parent.mkdir(parents=True)
    run_training(tiny_dataset, models, "vactive", months=("tiny",), trees=15)
    state = {
        "latest_targets_dir": str(tiny_dataset),
        "active_version": "vactive",
        "candidate_version": "vcandidate",
        "retrain_required": True,
        "months": ["tiny"],
        "gate_window": {"start": "2026-02-16", "end": "2026-03-02"},
    }
    state_path.write_text(json.dumps(state))
    calls = []

    def trainer(
        candidate,
        targets_dir,
        models_dir,
        mapping_path,
        weather_cache,
        months,
        trees,
        num_leaves,
        min_child_samples,
        colsample,
        val_days,
        test_days,
        early_stopping,
    ):
        calls.append(candidate)
        run_training(
            targets_dir,
            models_dir,
            candidate,
            months=tuple(months),
            trees=15,
            feature_groups=["calendar"],
        )

    result = mlops_train_if_needed(
        state_path,
        data_dir,
        models,
        mapping_path=tmp_path / "missing.csv",
        weather_cache=tmp_path / "weather",
        reports_dir=tmp_path / "reports",
        trainer=trainer,
        trees=15,
    )
    assert calls == ["vcandidate"]
    assert result["trained"] is True
    assert result["candidate"] == "vcandidate"
    assert (tmp_path / "reports" / "mlops" / "promotion_vcandidate_vs_vactive.json").exists()
    updated = json.loads(state_path.read_text())
    assert updated["last_candidate"] == "vcandidate"
    assert "promotion_accepted" in updated
    # Calling again with retrain_required false is a no-op.
    updated["retrain_required"] = False
    state_path.write_text(json.dumps(updated))
    skipped = mlops_train_if_needed(
        state_path,
        data_dir,
        models,
        mapping_path=tmp_path / "missing.csv",
        weather_cache=tmp_path / "weather",
        reports_dir=tmp_path / "reports",
        trainer=trainer,
    )
    assert skipped["trained"] is False and skipped["reason"] == "no_trigger"


def test_log_to_mlflow_rest_tracks_params_metrics_and_artifacts():
    import bikeflow.monitoring as monitoring

    requests = []

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, body):
            encoded = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            requests.append((path, None))
            if path.endswith("/experiments/get-by-name"):
                self._send(404, {"error_code": "RESOURCE_DOES_NOT_EXIST", "message": "missing"})
                return
            self._send(200, {})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            requests.append((self.path, payload))
            if self.path.endswith("/experiments/create"):
                self._send(200, {"experiment_id": "exp-1"})
            elif self.path.endswith("/runs/create"):
                self._send(200, {"run": {"info": {"run_id": "run-1"}}})
            else:
                self._send(200, {})

        def log_message(self, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    uri = f"http://127.0.0.1:{server.server_port}"
    try:
        record = {
            "generated_at": "2026-12-30T00:00:00+00:00",
            "version": "vtest",
            "metrics": {
                "horizons": {
                    "30min": {
                        "flows": {
                            "departures": {
                                "model_mae": 0.7,
                                "baseline_mae": 0.8,
                                "improvement_pct": 12.5,
                            }
                        }
                    }
                }
            },
            "live_metrics": {},
            "artifact_hashes": {"30min_departures.txt": "abc123"},
        }
        metadata = {
            "dataset_hash": "hash",
            "feature_groups": ["calendar"],
            "months": ["202612"],
            "params": {"n_estimators": 1200},
            "decision_model": {"objective": "poisson"},
        }
        run_id = monitoring.log_to_mlflow_rest(uri, "vtest", record, metadata=metadata)
        assert run_id == "run-1"
    finally:
        server.shutdown()
        server.server_close()
    paths = [path for path, _ in requests]
    assert any(path.endswith("/experiments/get-by-name") for path in paths)
    assert any(path.endswith("/experiments/create") for path in paths)
    assert any(path.endswith("/runs/create") for path in paths)
    batch = next(payload for path, payload in requests if path.endswith("/runs/log-batch"))
    assert batch["run_id"] == "run-1"
    metric_keys = {item["key"] for item in batch["metrics"]}
    assert "30min_departures_model_mae" in metric_keys
    param_keys = {item["key"] for item in batch["params"]}
    assert "n_estimators" in param_keys and "dataset_hash" in param_keys
    assert any(tag["key"] == "artifact.30min_departures.txt.sha256" for tag in batch["tags"])
    assert any(path.endswith("/runs/update") for path in paths)
