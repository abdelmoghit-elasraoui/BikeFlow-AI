"""Sprint 4 MLOps helpers: model comparison, promotion gate, drift checks, run logs.

Lightweight by design: it runs locally without Airflow or a hosted MLflow
server. If ``mlflow`` is installed and ``BIKEFLOW_MLFLOW_TRACKING_URI`` is set
it additionally logs parameters/metrics to MLflow; otherwise run records are
written as versioned JSON and persisted in the store ``evaluations`` table.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from .features import build as features_build
from .features import feature_columns, load_events
from .gbfs import utc_now
from .model import calibration_weight, poisson_predict
from .progress import log
from .weather import load as load_weather


def _load_context(metadata):
    station_context = metadata.get("station_context")
    if not station_context:
        return None
    columns = metadata.get("station_columns") or ["latitude", "longitude", "neighbours_500m"]
    frame = pd.DataFrame(
        [(int(code), *values) for code, values in station_context.items()],
        columns=["station_code", *columns],
    )
    for name in columns:
        if name != "neighbours_500m":
            frame[name] = pd.to_numeric(frame[name], errors="coerce")
    return frame


def _load_events(metadata, data_dir):
    groups = metadata.get("feature_groups") or []
    if "events" not in groups:
        return None
    source = (metadata.get("events") or {}).get("source")
    for candidate in (source, Path(data_dir or "data") / "events" / "nyc_events.csv"):
        if candidate and Path(candidate).exists():
            return load_events(candidate)
    return load_events(None)


def _load_table(path, needed):
    table = np.load(path)
    if table.size < needed:
        table = np.pad(table, (0, needed - table.size), constant_values=float(table.mean()))
    return table


def evaluate_version_window(
    version,
    targets_dir,
    start,
    end,
    models_dir=Path("data/models"),
    weather_cache=Path("data/raw/weather_ext"),
    horizons=(30, 60),
    flows=("departures", "arrivals"),
    data_dir=Path("data"),
    busy_top=50,
):
    """Evaluate version artifacts on a fixed target window (same rows for all models).

    Used by the promotion gate so candidate and active models are compared on
    identical, recent chronological rows instead of incomparable split dates.
    """
    version_dir = Path(models_dir) / version
    metadata = json.loads((version_dir / "metadata.json").read_text())
    groups = metadata.get("feature_groups") or (
        ["calendar", "weather"] if metadata.get("weather") else ["calendar"]
    )
    features = metadata.get("feature_columns") or feature_columns(groups)
    station_codes = metadata.get("station_codes", {})
    unknown = int(metadata.get("unknown_station_code", max(station_codes.values(), default=-1) + 1))
    needed = (unknown + 1) * 336
    context = _load_context(metadata)
    events = _load_events(metadata, data_dir)
    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end, tz="UTC")
    weather_frame = None
    if "weather" in groups:
        weather_frame = load_weather(
            str(start_ts.date()), str((end_ts + pd.Timedelta(days=1)).date()), weather_cache
        )
    calibration = metadata.get("calibration", {})
    decision_meta = metadata.get("decision_model") or {}
    report = {"version": version, "start": str(start_ts), "end": str(end_ts), "horizons": {}}
    for horizon in horizons:
        dataset = ds.dataset(Path(targets_dir) / f"targets_{horizon}min", format="parquet")
        table = dataset.to_table(
            columns=["station_id", "window_start_utc", "departures", "arrivals"],
            filter=(ds.field("window_start_utc") >= start_ts)
            & (ds.field("window_start_utc") < end_ts),
        )
        frame = table.to_pandas()
        if frame.empty:
            raise ValueError(f"No target rows for {horizon}min in {start}..{end}")
        frame["station_id"] = frame.station_id.astype("string")
        frame["station_code"] = frame.station_id.map(station_codes).fillna(unknown).astype("int32")
        frame = features_build(
            frame,
            groups,
            weather=weather_frame,
            context=context,
            events=events,
        )
        slot = (
            frame.minute_slot.to_numpy(np.int64) // 30
            if horizon == 30
            else frame.hour.to_numpy(np.int64)
        )
        key = (
            frame.station_code.to_numpy(np.int64) * 336
            + frame.weekday.to_numpy(np.int64) * 48
            + slot
        )
        horizon_report = {"flows": {}}
        for flow in flows:
            truth = frame[flow].to_numpy(np.float64)
            busy_ids = (
                frame.groupby("station_id", observed=True)[flow].sum().nlargest(int(busy_top)).index
            )
            busy_mask = frame.station_id.isin(busy_ids).to_numpy()

            def _summary(predictions):
                predictions = np.asarray(predictions, dtype=np.float64)
                finite = bool(np.all(np.isfinite(predictions)))
                predictions = np.nan_to_num(predictions, nan=0.0, posinf=0.0, neginf=0.0)
                predictions = np.maximum(0.0, predictions)
                absolute_error = np.abs(predictions - truth)
                return {
                    "rows": int(len(frame)),
                    "mae": float(absolute_error.mean()),
                    "busy50_mae": (
                        float(absolute_error[busy_mask].mean()) if busy_mask.any() else None
                    ),
                    "bias": float(np.mean(predictions - truth)),
                    "nonfinite": not finite,
                }

            # Point forecast: always the L1 median model. This is the
            # dispatcher-facing forecast and the forecast gate metric.
            booster_path = version_dir / f"{horizon}min_{flow}.txt"
            if not booster_path.exists():
                raise FileNotFoundError(booster_path)
            booster = lgb.Booster(model_file=str(booster_path))
            table_path = version_dir / f"{horizon}min_{flow}_base.npy"
            if table_path.exists():
                base_table = _load_table(table_path, needed)
                base = base_table[key].astype(np.float64)
            else:
                base = np.zeros(len(frame), dtype=np.float64)
            cal_entry = calibration.get(f"{horizon}min", {}).get(flow, 1.0)
            weight = calibration_weight(
                cal_entry,
                hours=frame.hour.to_numpy(np.int64) if "hour" in frame else None,
                base=base,
            )
            forecast_predictions = base + weight * booster.predict(frame[features])
            flow_report = {
                **_summary(forecast_predictions),
                "model": "l1",
            }

            # Decision / risk layer: calibrated Poisson mean when present.
            decision_entry = decision_meta.get("models", {}).get(f"{horizon}min", {}).get(flow)
            decision = None
            decision_scale = 1.0
            if decision_entry and (version_dir / decision_entry["model_file"]).exists():
                decision = lgb.Booster(model_file=str(version_dir / decision_entry["model_file"]))
                decision_table = _load_table(version_dir / decision_entry["base_file"], needed)
                cal = decision_entry.get("calibration")
                decision_scale = float(cal.get("scale", 1.0)) if isinstance(cal, dict) else 1.0
                decision_predictions = poisson_predict(
                    decision,
                    frame,
                    features,
                    decision_table[key],
                    scale=decision_scale,
                )
                raw_predictions = poisson_predict(
                    decision,
                    frame,
                    features,
                    decision_table[key],
                    scale=1.0,
                )
                raw_summary = _summary(raw_predictions)
                flow_report["decision"] = {
                    **_summary(decision_predictions),
                    "model": "poisson",
                    "calibration_scale": decision_scale,
                    "raw_mae": raw_summary["mae"],
                    "raw_bias": raw_summary["bias"],
                }
            else:
                flow_report["decision"] = {
                    **{
                        key_: flow_report[key_]
                        for key_ in ("rows", "mae", "busy50_mae", "bias", "nonfinite")
                    },
                    "model": "l1",
                    "calibration_scale": 1.0,
                }
            horizon_report["flows"][flow] = flow_report
        report["horizons"][f"{horizon}min"] = horizon_report
        log(f"Evaluation {version} {horizon}min: {horizon_report['flows']}")
    return report


def promotion_gate(
    candidate,
    active,
    targets_dir,
    start,
    end,
    models_dir=Path("data/models"),
    weather_cache=Path("data/raw/weather_ext"),
    horizons=(30, 60),
    flows=("departures", "arrivals"),
    data_dir=Path("data"),
    min_improvement_pct=0.0,
    max_regression_pct=0.5,
    max_busy_regression_pct=2.0,
    out_path=None,
    store_url=None,
    candidate_metrics=None,
    active_metrics=None,
    candidate_risk_metrics=None,
    active_risk_metrics=None,
    risk_criteria=None,
):
    """Compare candidate vs active on the same recent window and gate promotion.

    The forecast gate always uses L1 point-forecast MAE. If risk/warning
    reports are supplied for both versions, the separate risk gate must also
    pass before the candidate is accepted.
    """
    if candidate_metrics is None:
        candidate_metrics = evaluate_version_window(
            candidate,
            targets_dir,
            start,
            end,
            models_dir=models_dir,
            weather_cache=weather_cache,
            horizons=horizons,
            flows=flows,
            data_dir=data_dir,
        )
    if active_metrics is None:
        active_metrics = evaluate_version_window(
            active,
            targets_dir,
            start,
            end,
            models_dir=models_dir,
            weather_cache=weather_cache,
            horizons=horizons,
            flows=flows,
            data_dir=data_dir,
        )
    slices = []
    decision_slices = []
    for horizon in horizons:
        hkey = f"{horizon}min"
        for flow in flows:
            cand = candidate_metrics["horizons"][hkey]["flows"][flow]
            act = active_metrics["horizons"][hkey]["flows"][flow]
            improvement = (act["mae"] - cand["mae"]) / act["mae"] * 100.0 if act["mae"] else 0.0
            busy_improvement = (
                (act["busy50_mae"] - cand["busy50_mae"]) / act["busy50_mae"] * 100.0
                if act.get("busy50_mae") and cand.get("busy50_mae") is not None
                else 0.0
            )
            slices.append(
                {
                    "horizon_min": horizon,
                    "flow": flow,
                    "candidate_mae": cand["mae"],
                    "active_mae": act["mae"],
                    "improvement_pct": improvement,
                    "candidate_busy50_mae": cand.get("busy50_mae"),
                    "active_busy50_mae": act.get("busy50_mae"),
                    "busy50_improvement_pct": busy_improvement,
                    "nonfinite": bool(cand.get("nonfinite") or act.get("nonfinite")),
                    "rows": cand["rows"],
                    "candidate_decision_mae": cand.get("decision", {}).get("mae"),
                    "active_decision_mae": act.get("decision", {}).get("mae"),
                }
            )
            cand_decision = cand.get("decision") or cand
            act_decision = act.get("decision") or act
            decision_improvement = (
                (act_decision["mae"] - cand_decision["mae"]) / act_decision["mae"] * 100.0
                if act_decision.get("mae")
                else 0.0
            )
            decision_slices.append(
                {
                    "horizon_min": horizon,
                    "flow": flow,
                    "candidate_mae": cand_decision.get("mae"),
                    "active_mae": act_decision.get("mae"),
                    "improvement_pct": decision_improvement,
                    "candidate_bias": cand_decision.get("bias"),
                    "active_bias": act_decision.get("bias"),
                    "candidate_model": cand_decision.get("model"),
                    "active_model": act_decision.get("model"),
                    "rows": cand_decision.get("rows"),
                }
            )
    mean_improvement = float(np.mean([item["improvement_pct"] for item in slices]))
    worst_regression = float(min(item["improvement_pct"] for item in slices))
    worst_busy_regression = float(min(item["busy50_improvement_pct"] for item in slices))
    checks = {
        "valid_outputs": not any(item["nonfinite"] for item in slices),
        "rows_present": all(item["rows"] > 0 for item in slices),
        "overall_improvement": mean_improvement > float(min_improvement_pct),
        "no_slice_regression": worst_regression >= -float(max_regression_pct),
        "no_busy_regression": worst_busy_regression >= -float(max_busy_regression_pct),
    }
    forecast_accepted = all(checks.values())
    risk_result = None
    if candidate_risk_metrics is not None and active_risk_metrics is not None:
        risk_result = risk_gate(
            candidate_risk_metrics,
            active_risk_metrics,
            **(risk_criteria or {}),
        )
    accepted = bool(forecast_accepted and (risk_result is None or risk_result["accepted"]))
    result = {
        "generated_at": utc_now(),
        "candidate": candidate,
        "active": active,
        "window": {"start": str(start), "end": str(end)},
        "criteria": {
            "min_improvement_pct": min_improvement_pct,
            "max_regression_pct": max_regression_pct,
            "max_busy_regression_pct": max_busy_regression_pct,
        },
        "mean_improvement_pct": mean_improvement,
        "worst_slice_improvement_pct": worst_regression,
        "worst_busy50_improvement_pct": worst_busy_regression,
        "checks": checks,
        "forecast_accepted": forecast_accepted,
        "risk_gate": risk_result,
        "risk_accepted": None if risk_result is None else risk_result["accepted"],
        "accepted": accepted,
        "slices": slices,
        "decision_slices": decision_slices,
        "candidate_metrics": candidate_metrics,
        "active_metrics": active_metrics,
    }
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n")
    if store_url or os.getenv("BIKEFLOW_DATABASE_URL"):
        from .store import Store

        try:
            store = Store(store_url or os.environ["BIKEFLOW_DATABASE_URL"])
            store.init_schema()
            store.save_evaluation(f"promotion_gate_{candidate}_vs_{active}", utc_now(), result)
        except Exception as error:
            log(f"Promotion gate evaluation not stored: {error}")
    log(
        f"Promotion gate {candidate} vs {active}: "
        f"{'ACCEPTED' if accepted else 'REJECTED'} "
        f"(forecast gate: mean improvement {mean_improvement:+.2f}%, "
        f"worst slice {worst_regression:+.2f}%, worst busy {worst_busy_regression:+.2f}%, "
        f"accepted={forecast_accepted}; risk gate accepted="
        f"{'n/a' if risk_result is None else risk_result['accepted']}) checks={checks}"
    )
    return result


def risk_gate(
    candidate_metrics,
    active_metrics,
    max_precision_regression_pct=2.0,
    max_recall_regression_pct=2.0,
    max_inventory_regression_pct=2.0,
    max_calibration_error_inflation_pct=5.0,
):
    """Gate the risk/warning layer separately from the point forecast.

    Inputs are warning-eval summaries for the same snapshot window. A
    candidate must not materially regress flagged precision/recall, warning
    probability calibration or end-of-horizon inventory MAE.
    """

    def _value(metrics, key):
        value = metrics.get(key)
        return float(value) if value is not None else None

    checks = {}
    slices = []
    for metric_name, max_reg in (
        ("any_precision", max_precision_regression_pct),
        ("any_recall", max_recall_regression_pct),
        ("critical_any_precision", max_precision_regression_pct),
        ("critical_any_recall", max_recall_regression_pct),
        ("new_any_precision", max_precision_regression_pct),
        ("new_any_recall", max_recall_regression_pct),
        ("inventory_bikes_mae", max_inventory_regression_pct),
        ("inventory_docks_mae", max_inventory_regression_pct),
    ):
        cand = _value(candidate_metrics, metric_name)
        act = _value(active_metrics, metric_name)
        if cand is None or act is None:
            checks[metric_name] = {"ok": True, "skipped": True}
            slices.append(
                {"metric": metric_name, "candidate": cand, "active": act, "skipped": True}
            )
            continue
        # Higher precision/recall is better; lower MAE is better.
        higher_is_better = metric_name.endswith(("_precision", "_recall"))
        if higher_is_better:
            improvement = (cand - act) / act * 100.0 if act else 0.0
        else:
            improvement = (act - cand) / act * 100.0 if act else 0.0
        ok = improvement >= -float(max_reg)
        checks[metric_name] = {
            "ok": ok,
            "candidate": cand,
            "active": act,
            "improvement_pct": improvement,
        }
        slices.append(
            {
                "metric": metric_name,
                "candidate": cand,
                "active": act,
                "improvement_pct": improvement,
                "ok": ok,
            }
        )
    for name, event_key in (("p_empty", "event_rate_empty"), ("p_full", "event_rate_full")):
        cand_pred = _value(candidate_metrics, f"mean_{name}")
        cand_event = _value(candidate_metrics, event_key)
        act_pred = _value(active_metrics, f"mean_{name}")
        act_event = _value(active_metrics, event_key)
        if None in (cand_pred, cand_event, act_pred, act_event):
            checks[f"calibration_{name}"] = {"ok": True, "skipped": True}
            continue
        cand_error = abs(cand_pred - cand_event)
        act_error = abs(act_pred - act_event)
        limit = max(act_error * (1 + float(max_calibration_error_inflation_pct) / 100.0), 1e-9)
        ok = cand_error <= limit
        checks[f"calibration_{name}"] = {
            "ok": ok,
            "candidate_error": cand_error,
            "active_error": act_error,
            "limit": limit,
        }
    accepted = all(item.get("ok", False) for item in checks.values())
    result = {
        "generated_at": utc_now(),
        "criteria": {
            "max_precision_regression_pct": max_precision_regression_pct,
            "max_recall_regression_pct": max_recall_regression_pct,
            "max_inventory_regression_pct": max_inventory_regression_pct,
            "max_calibration_error_inflation_pct": max_calibration_error_inflation_pct,
        },
        "checks": checks,
        "slices": slices,
        "accepted": accepted,
        "candidate_metrics": candidate_metrics,
        "active_metrics": active_metrics,
    }
    log(f"Risk gate: {'ACCEPTED' if accepted else 'REJECTED'} checks={checks}")
    return result


def _mlflow_request(
    base_uri, path, payload=None, method="POST", query=None, timeout=20, allow_404=False
):
    """Call an MLflow tracking server's REST API."""
    url = f"{base_uri.rstrip('/')}/api/2.0/mlflow{path}"
    if query:
        url += "?" + urlencode(query)
    data = json.dumps(payload, default=str).encode("utf-8") if payload is not None else None
    request = Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "BikeFlowAI/0.1",
        },
        method=method,
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except HTTPError as error:
        if allow_404 and error.code == 404:
            return None
        detail = error.read(300).decode("utf-8", errors="replace")
        raise RuntimeError(f"MLflow {path} returned HTTP {error.code}: {detail}") from error
    except URLError as error:
        raise RuntimeError(f"MLflow {path} unreachable: {error}") from error


def _mlflow_post(base_uri, path, payload, timeout=20, allow_404=False):
    return _mlflow_request(base_uri, path, payload, timeout=timeout, allow_404=allow_404)


def log_to_mlflow_rest(tracking_uri, version, record, metadata=None):
    """Track a BikeFlow experiment in MLflow using its REST API (no client dependency)."""
    experiment_name = "bikeflow"
    experiment = _mlflow_request(
        tracking_uri,
        "/experiments/get-by-name",
        method="GET",
        query={"experiment_name": experiment_name},
        allow_404=True,
    )
    if experiment is None:
        created = _mlflow_post(tracking_uri, "/experiments/create", {"name": experiment_name})
        experiment_id = str(created["experiment_id"])
    else:
        experiment_id = str(experiment["experiment"]["experiment_id"])
    now_ms = int(time.time() * 1000)
    run = _mlflow_post(
        tracking_uri,
        "/runs/create",
        {
            "experiment_id": experiment_id,
            "start_time": now_ms,
            "tags": [
                {"key": "mlflow.runName", "value": str(version)},
                {"key": "bikeflow.version", "value": str(version)},
            ],
        },
    )
    run_id = run["run"]["info"]["run_id"]
    metadata = metadata or record.get("metadata") or {}
    metrics_payload = record.get("metrics") or {}
    params = {
        "version": version,
        "dataset_hash": metadata.get("dataset_hash") or "",
        "feature_groups": ",".join(metadata.get("feature_groups") or []),
        "months": ",".join(str(month) for month in (metadata.get("months") or [])),
        "decision_model": (metadata.get("decision_model") or {}).get("objective") or "none",
    }
    for key, value in (metadata.get("params") or {}).items():
        params[str(key)] = value
    metric_values = {}
    for horizon, horizon_metrics in (metrics_payload.get("horizons") or {}).items():
        for flow, flow_metrics in (horizon_metrics.get("flows") or {}).items():
            for name in (
                "model_mae",
                "baseline_mae",
                "improvement_pct",
                "busy50_model_mae",
                "busy50_baseline_mae",
                "poisson_model_mae",
                "poisson_raw_mae",
                "poisson_calibration_scale",
            ):
                value = flow_metrics.get(name)
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    metric_values[f"{horizon}_{flow}_{name}"] = float(value)
    for horizon, horizon_metrics in (record.get("live_metrics") or {}).items():
        for flow, flow_metrics in horizon_metrics.items():
            validation = flow_metrics.get("validation") or {}
            for name in ("improvement_pct", "windows_improved_pct", "mae_calendar", "mae_blended"):
                value = validation.get(name)
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    metric_values[f"live_{horizon}_{flow}_{name}"] = float(value)
    tags = [
        {"key": "bikeflow.dataset_hash", "value": str(meta_value(metadata, "dataset_hash", ""))},
        {
            "key": "bikeflow.feature_groups",
            "value": ",".join(metadata.get("feature_groups") or []),
        },
        {
            "key": "bikeflow.months",
            "value": ",".join(str(month) for month in (metadata.get("months") or [])),
        },
        {"key": "bikeflow.generated_at", "value": str(record.get("generated_at", ""))},
    ]
    for filename, digest in (record.get("artifact_hashes") or {}).items():
        tags.append({"key": f"artifact.{filename}.sha256", "value": str(digest)})
    _mlflow_post(
        tracking_uri,
        "/runs/log-batch",
        {
            "run_id": run_id,
            "params": [
                {"key": str(key)[:250], "value": str(value)[:500]} for key, value in params.items()
            ],
            "metrics": [
                {"key": key, "value": value, "timestamp": now_ms, "step": 0}
                for key, value in metric_values.items()
            ],
            "tags": tags,
        },
    )
    _mlflow_post(
        tracking_uri,
        "/runs/update",
        {"run_id": run_id, "status": "FINISHED", "end_time": int(time.time() * 1000)},
    )
    log(f"Logged {version} to MLflow at {tracking_uri} (run_id={run_id})")
    return run_id


def meta_value(mapping, key, default=None):
    return (mapping or {}).get(key, default)


def log_experiment(
    version,
    models_dir=Path("data/models"),
    out_dir=Path("reports/experiments"),
    store_url=None,
    mlflow_tracking_uri=None,
):
    """Persist a versioned experiment record locally and optionally to MLflow."""
    version_dir = Path(models_dir) / version
    metadata = json.loads((version_dir / "metadata.json").read_text())
    metrics_path = version_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    live_path = version_dir / "live_metrics.json"
    live_metrics = json.loads(live_path.read_text()) if live_path.exists() else None
    artifact_hashes = {}
    for path in sorted(version_dir.iterdir()):
        if path.is_file() and path.suffix in (".txt", ".npy", ".json"):
            artifact_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    record = {
        "generated_at": utc_now(),
        "version": version,
        "dataset_hash": metadata.get("dataset_hash"),
        "months": metadata.get("months"),
        "feature_groups": metadata.get("feature_groups"),
        "feature_columns": metadata.get("feature_columns"),
        "params": metadata.get("params"),
        "calibration": metadata.get("calibration"),
        "decision_model": metadata.get("decision_model"),
        "metrics": metrics,
        "live_metrics": live_metrics,
        "artifact_hashes": artifact_hashes,
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{version}.json"
    out_path.write_text(json.dumps(record, indent=2, default=str) + "\n")
    if store_url or os.getenv("BIKEFLOW_DATABASE_URL"):
        from .store import Store

        try:
            store = Store(store_url or os.environ["BIKEFLOW_DATABASE_URL"])
            store.init_schema()
            store.save_evaluation(f"experiment_{version}", utc_now(), record)
        except Exception as error:
            log(f"Experiment record not stored in DB: {error}")
    tracking_uri = mlflow_tracking_uri or os.getenv("BIKEFLOW_MLFLOW_TRACKING_URI")
    if tracking_uri:
        try:
            log_to_mlflow_rest(tracking_uri, version, record, metadata=metadata)
        except Exception as error:
            log(f"MLflow logging skipped/failed: {error}")
    log(f"Experiment record written to {out_path}")
    return record


def drift_check(
    data_dir=Path("data"),
    lookback_hours=24,
    max_poll_age_seconds=600,
    max_station_drop_pct=20.0,
    max_stale_pct=10.0,
    max_invalid_pct=5.0,
    out_path=None,
    store_url=None,
    record=True,
):
    """Explicit data-quality drift checks on poll index, weather archive and model."""
    from .store import Store

    store = Store.from_data_dir(data_dir, store_url)
    polls = store.polls_for_coverage()
    now = datetime.now(timezone.utc)
    result = {
        "generated_at": utc_now(),
        "checks": {},
        "status": "ok",
    }
    checks = result["checks"]
    if not polls:
        checks["polls_present"] = {"ok": False, "value": 0, "threshold": ">0"}
        result["status"] = "drift"
    else:
        latest = max(pd.Timestamp(row["retrieved_at"]) for row in polls)
        age = (pd.Timestamp(now) - latest).total_seconds()
        checks["poll_freshness_seconds"] = {
            "ok": age <= max_poll_age_seconds,
            "value": round(age, 1),
            "threshold": max_poll_age_seconds,
        }
        recent_cutoff = pd.Timestamp(now) - pd.Timedelta(hours=float(lookback_hours))
        recent = [row for row in polls if pd.Timestamp(row["retrieved_at"]) >= recent_cutoff]
        reference = [row for row in polls if pd.Timestamp(row["retrieved_at"]) < recent_cutoff]
        recent_station = [row["station_count"] or 0 for row in recent] or [0]
        reference_station = [row["station_count"] or 0 for row in reference] or recent_station
        current_median = float(np.median(recent_station))
        reference_median = float(np.median(reference_station))
        drop_pct = (
            (reference_median - current_median) / reference_median * 100.0
            if reference_median
            else 0.0
        )
        checks["station_count_drop_pct"] = {
            "ok": drop_pct <= max_station_drop_pct,
            "value": round(drop_pct, 2),
            "threshold": max_station_drop_pct,
        }
        stale_pct = (
            sum(row["stale_count"] or 0 for row in recent)
            / max(len(recent), 1)
            / max(current_median, 1)
            * 100.0
        )
        checks["stale_station_pct"] = {
            "ok": stale_pct <= max_stale_pct,
            "value": round(float(stale_pct), 2),
            "threshold": max_stale_pct,
        }
        invalid_pct = (
            sum(row["invalid_count"] or 0 for row in recent)
            / max(len(recent), 1)
            / max(current_median, 1)
            * 100.0
        )
        checks["invalid_station_pct"] = {
            "ok": invalid_pct <= max_invalid_pct,
            "value": round(float(invalid_pct), 2),
            "threshold": max_invalid_pct,
        }
        checks["polls_present"] = {"ok": True, "value": len(polls)}
    weather_path = Path(data_dir) / "weather" / "live_forecast.parquet"
    if weather_path.exists():
        try:
            # The archive contains past days and future forecast days; freshness
            # is when the file was last refreshed by weather-collect, not the
            # last forecast timestamp in the future.
            weather_age = max(0.0, now.timestamp() - weather_path.stat().st_mtime)
            checks["weather_archive_age_seconds"] = {
                "ok": weather_age <= 4 * 3600,
                "value": round(weather_age, 1),
                "threshold": 4 * 3600,
            }
        except Exception as error:
            checks["weather_archive_age_seconds"] = {
                "ok": False,
                "error": str(error),
            }
    else:
        checks["weather_archive_age_seconds"] = {
            "ok": True,
            "value": None,
            "note": "live weather archive not present (model may not use weather)",
        }
    result["status"] = "ok" if all(item.get("ok") for item in checks.values()) else "drift"
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2, default=str) + "\n")
    if record:
        try:
            store.save_evaluation("drift_check", result["generated_at"], result)
        except Exception as error:
            log(f"Drift check not stored: {error}")
    log(f"Drift check: {result['status']} checks={checks}")
    return result
