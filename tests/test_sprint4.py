"""Sprint 4 MLOps checks: drift, experiment records and promotion gate."""

import json

import pandas as pd
import pytest

from bikeflow.model import run_training
from bikeflow.monitoring import drift_check, log_experiment, promotion_gate
from bikeflow.store import Store, sqlite_url


def _poll_row(poll_id, retrieved_at, station_count=100, stale=0, invalid=0):
    return {
        "id": poll_id,
        "retrieved_at": retrieved_at,
        "source_updated": "1",
        "status_hash": "h-" + poll_id,
        "repeated_source": 0,
        "raw_path": "raw/x.gz",
        "station_count": station_count,
        "invalid_count": invalid,
        "stale_count": stale,
        "ttl": 60,
        "eligible_count": station_count - stale - invalid,
    }


def test_drift_check_detects_stale_or_missing_polls(tmp_path):
    data_dir = tmp_path / "data"
    store = Store.from_data_dir(data_dir)
    now = pd.Timestamp.now(tz="UTC")
    store.insert_poll(_poll_row("ok", now.isoformat()))
    result = drift_check(data_dir=data_dir, out_path=tmp_path / "drift.json")
    assert result["status"] == "ok"
    assert result["checks"]["poll_freshness_seconds"]["ok"] is True
    assert json.loads((tmp_path / "drift.json").read_text())["status"] == "ok"
    # An old poll with stale stations must be flagged and recorded.
    old_dir = tmp_path / "old"
    old_store = Store.from_data_dir(old_dir)
    old_store.insert_poll(
        _poll_row(
            "old",
            (now - pd.Timedelta(hours=3)).isoformat(),
            station_count=80,
            stale=50,
        )
    )
    old_result = drift_check(data_dir=old_dir, record=True)
    assert old_result["status"] == "drift"
    assert old_result["checks"]["poll_freshness_seconds"]["ok"] is False
    assert Store.from_data_dir(old_dir).count_evaluations() == 1
    empty = drift_check(data_dir=tmp_path / "empty")
    assert empty["status"] == "drift"


def test_log_experiment_writes_record_and_store(tiny_dataset, tmp_path):
    run_training(tiny_dataset, tmp_path / "models", "vexp", months=("tiny",), trees=15)
    db_url = sqlite_url(tmp_path / "records.sqlite")
    record = log_experiment(
        "vexp",
        models_dir=tmp_path / "models",
        out_dir=tmp_path / "experiments",
        store_url=db_url,
    )
    assert record["version"] == "vexp"
    assert record["dataset_hash"]
    assert record["artifact_hashes"]
    assert (tmp_path / "experiments" / "vexp.json").exists()
    store = Store(db_url)
    assert store.count_evaluations() == 1
    assert store.evaluations(1)[0]["name"] == "experiment_vexp"


def test_promotion_gate_evaluates_same_window_and_can_accept_or_reject(tiny_dataset, tmp_path):
    run_training(tiny_dataset, tmp_path / "models", "vactive", months=("tiny",), trees=15)
    run_training(tiny_dataset, tmp_path / "models", "vcandidate", months=("tiny",), trees=15)
    common = dict(
        targets_dir=tiny_dataset,
        start="2026-02-16",
        end="2026-03-02",
        models_dir=tmp_path / "models",
        horizons=(30,),
        flows=("departures",),
        data_dir=tmp_path,
    )
    accepted = promotion_gate(
        "vcandidate",
        "vactive",
        min_improvement_pct=-1.0,
        out_path=tmp_path / "gate_accept.json",
        **common,
    )
    assert accepted["accepted"] is True
    assert accepted["checks"]["valid_outputs"] is True
    assert accepted["slices"][0]["rows"] > 0
    assert "candidate_metrics" in accepted and "active_metrics" in accepted
    flow_metrics = accepted["candidate_metrics"]["horizons"]["30min"]["flows"]["departures"]
    assert flow_metrics["model"] == "l1"
    assert flow_metrics["decision"]["model"] == "l1"
    rejected = promotion_gate(
        "vcandidate",
        "vactive",
        min_improvement_pct=5.0,
        out_path=tmp_path / "gate_reject.json",
        **common,
    )
    assert rejected["accepted"] is False
    assert rejected["checks"]["overall_improvement"] is False
    assert json.loads((tmp_path / "gate_reject.json").read_text())["accepted"] is False


def test_forecast_gate_uses_l1_even_when_poisson_decision_exists(tiny_dataset, tmp_path):
    from bikeflow.monitoring import evaluate_version_window

    run_training(
        tiny_dataset,
        tmp_path / "models",
        "vdual",
        months=("tiny",),
        trees=15,
        poisson=True,
        feature_groups=["calendar"],
    )
    report = evaluate_version_window(
        "vdual",
        tiny_dataset,
        "2026-02-16",
        "2026-03-02",
        models_dir=tmp_path / "models",
        horizons=(30,),
        flows=("departures",),
        data_dir=tmp_path,
    )
    flow = report["horizons"]["30min"]["flows"]["departures"]
    assert flow["model"] == "l1"
    assert flow["decision"]["model"] == "poisson"
    assert flow["decision"]["calibration_scale"] > 0


def test_promotion_gate_combines_forecast_and_risk_gates(monkeypatch):
    from bikeflow.monitoring import promotion_gate

    monkeypatch.delenv("BIKEFLOW_DATABASE_URL", raising=False)

    def metrics(mae):
        return {
            "horizons": {
                "30min": {
                    "flows": {
                        "departures": {
                            "rows": 10,
                            "mae": mae,
                            "busy50_mae": mae,
                            "bias": 0.0,
                            "nonfinite": False,
                            "model": "l1",
                            "decision": {"model": "l1"},
                        }
                    }
                }
            }
        }

    active_risk = {
        "any_precision": 0.25,
        "any_recall": 0.90,
        "inventory_bikes_mae": 0.90,
        "inventory_docks_mae": 0.88,
        "mean_p_empty": 0.07,
        "event_rate_empty": 0.069,
        "mean_p_full": 0.08,
        "event_rate_full": 0.080,
    }
    kwargs = dict(
        targets_dir=".",
        start="2026-02-16",
        end="2026-03-02",
        horizons=(30,),
        flows=("departures",),
        candidate_metrics=metrics(0.9),
        active_metrics=metrics(1.0),
        active_risk_metrics=active_risk,
    )
    accepted = promotion_gate(
        "candidate",
        "active",
        candidate_risk_metrics=active_risk,
        **kwargs,
    )
    assert accepted["accepted"] is True
    assert accepted["forecast_accepted"] is True
    assert accepted["risk_accepted"] is True
    rejected = promotion_gate(
        "candidate",
        "active",
        candidate_risk_metrics={**active_risk, "any_recall": 0.5},
        **kwargs,
    )
    assert rejected["accepted"] is False
    assert rejected["forecast_accepted"] is True
    assert rejected["risk_accepted"] is False


def test_risk_gate_accepts_and_rejects_warning_regressions():
    from bikeflow.monitoring import risk_gate

    active = {
        "any_precision": 0.25,
        "any_recall": 0.90,
        "inventory_bikes_mae": 0.90,
        "inventory_docks_mae": 0.88,
        "mean_p_empty": 0.07,
        "event_rate_empty": 0.069,
        "mean_p_full": 0.08,
        "event_rate_full": 0.080,
    }
    candidate = {
        **active,
        "any_precision": 0.27,
        "inventory_bikes_mae": 0.85,
        "mean_p_empty": 0.069,
    }
    accepted = risk_gate(candidate, active)
    assert accepted["accepted"] is True
    rejected = risk_gate({**active, "any_recall": 0.70}, active)
    assert rejected["accepted"] is False
    assert rejected["checks"]["any_recall"]["ok"] is False
    miscalibrated = risk_gate({**active, "mean_p_empty": 0.20}, active)
    assert miscalibrated["accepted"] is False
    assert miscalibrated["checks"]["calibration_p_empty"]["ok"] is False


def test_tile_proxy_caches_and_validates_coordinates(tmp_path):
    from bikeflow.tiles import TileError, TileProxy

    proxy = TileProxy(tmp_path / "tiles")
    calls = []
    proxy.download = lambda url: calls.append(url) or b"\x89PNG\r\n\x1a\nfake"
    first = proxy.get(12, 1205, 1539)
    second = proxy.get(12, 1205, 1539)
    assert first == second and len(calls) == 1
    with pytest.raises(ValueError):
        proxy.get(25, 0, 0)
    with pytest.raises(ValueError):
        proxy.get(2, 4, 0)
    failing = TileProxy(tmp_path / "empty")
    failing.download = lambda url: (_ for _ in ()).throw(TileError("down"))
    with pytest.raises(TileError):
        failing.get(0, 0, 0)


def test_tile_route_serves_same_origin_image_without_auth(tiny_dataset, tmp_path):
    from fastapi.testclient import TestClient

    from bikeflow.api import create_app
    from bikeflow.model import run_training

    run_training(tiny_dataset, tmp_path / "models", "vtile", months=("tiny",))
    app = create_app(tmp_path / "models" / "vtile", tmp_path / "data")
    app.state.tile_proxy.download = lambda url: b"\x89PNG\r\n\x1a\nfake"
    client = TestClient(app)
    response = client.get("/tiles/12/1205/1539.png")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert "max-age" in response.headers["cache-control"]
    assert client.get("/tiles/25/0/0.png").status_code == 422
    assert client.get("/tiles/1/99/99.png").status_code == 404
