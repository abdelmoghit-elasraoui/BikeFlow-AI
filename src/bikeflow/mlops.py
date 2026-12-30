"""Scheduled MLOps loop: monthly labels -> outcomes -> retrain trigger -> gate.

Lightweight enough for a small VPS for the evaluation/trigger half, while the
same functions are callable from Compose ``trainer`` and the Airflow DAG for
candidate training and promotion-gate execution on a larger host.
"""

from __future__ import annotations

import calendar
import hashlib
import json
import re
import subprocess
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

from .gbfs import utc_now
from .monitoring import evaluate_version_window, log_experiment, promotion_gate
from .progress import log

S3_TRIPDATA_BASE = "https://s3.amazonaws.com/tripdata"
ARCHIVE_RE = re.compile(r"(\d{6})-citibike-tripdata\.zip$")
DEFAULT_ACTIVE_VERSION = "v5"
DEFAULT_TRAIN_FEATURES = ["calendar", "weather", "station"]
DEFAULT_TRAIN_PARAMS = {
    "num_leaves": 63,
    "min_child_samples": 80,
    "colsample_bytree": 0.8,
}


def _parse_month(month_tag):
    text = str(month_tag).strip()
    if len(text) != 6 or not text.isdigit():
        raise ValueError(f"Invalid month tag: {month_tag!r}")
    year, month = int(text[:4]), int(text[4:])
    if not 1 <= month <= 12:
        raise ValueError(f"Invalid month tag: {month_tag!r}")
    return year, month


def next_month_tag(month_tag):
    year, month = _parse_month(month_tag)
    return f"{year + (month == 12):04d}{month % 12 + 1:02d}"


def month_bounds(month_tag):
    year, month = _parse_month(month_tag)
    start = pd.Timestamp(year=year, month=month, day=1, tz="UTC")
    end = start + pd.DateOffset(months=1)
    return start, end


def month_days(month_tag):
    year, month = _parse_month(month_tag)
    return calendar.monthrange(year, month)[1]


def archive_url(month_tag, base=S3_TRIPDATA_BASE):
    return f"{base.rstrip('/')}/{month_tag}-citibike-tripdata.zip"


def archive_available(url, timeout=20, opener=urlopen):
    request = Request(
        url,
        method="HEAD",
        headers={"User-Agent": "BikeFlowAI/0.1 monthly-label-check"},
    )
    try:
        with opener(request, timeout=timeout) as response:
            return 200 <= int(getattr(response, "status", 200)) < 400
    except HTTPError as error:
        if error.code in (403, 404):
            return False
        raise
    except URLError:
        raise


def download_archive(url, path, opener=urlopen, chunk_size=1 << 20, progress_bytes=25 << 20):
    path = Path(path)
    if path.exists() and path.stat().st_size > 0:
        log(f"Mlops: reusing existing archive {path} ({path.stat().st_size:,} bytes)")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    request = Request(
        url,
        headers={"User-Agent": "BikeFlowAI/0.1 monthly-label-download"},
    )
    log(f"Mlops: downloading {url}")
    digest = hashlib.sha256()
    downloaded = 0
    next_report = progress_bytes
    try:
        with opener(request, timeout=120) as response, temp.open("wb") as stream:
            total = int(response.headers.get("Content-Length") or 0)
            while True:
                block = response.read(chunk_size)
                if not block:
                    break
                stream.write(block)
                digest.update(block)
                downloaded += len(block)
                if downloaded >= next_report:
                    total_text = f"/{total:,}" if total else ""
                    log(
                        f"Mlops: downloaded {downloaded:,}{total_text} bytes "
                        f"({digest.hexdigest()[:12]})"
                    )
                    next_report += progress_bytes
        temp.replace(path)
    except Exception:
        if temp.exists():
            temp.unlink()
        raise
    log(f"Mlops: archive saved {path} ({downloaded:,} bytes, sha256={digest.hexdigest()[:12]})")
    return path


def latest_manifest_month(targets_dir):
    manifest_path = Path(targets_dir) / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing target manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    months = []
    for entry in manifest.get("months", []):
        archive = str(entry.get("archive") or "")
        match = ARCHIVE_RE.search(archive)
        if match:
            months.append(match.group(1))
    if not months and manifest.get("extended_with"):
        months = [str(tag) for tag in manifest["extended_with"]]
    if not months:
        raise ValueError(f"No monthly archive tags found in {manifest_path}")
    return max(months)


def manifest_months(targets_dir):
    manifest = json.loads((Path(targets_dir) / "manifest.json").read_text())
    months = []
    for entry in manifest.get("months", []):
        match = ARCHIVE_RE.search(str(entry.get("archive") or ""))
        if match:
            months.append(match.group(1))
    return sorted(months)


def _version_number(path):
    match = re.fullmatch(r"v(\d+)", Path(path).name)
    return int(match.group(1)) if match else -1


def latest_targets_dir(processed_root):
    processed_root = Path(processed_root)
    candidates = [
        path
        for path in processed_root.glob("v*")
        if path.is_dir() and (path / "manifest.json").exists()
    ]
    if not candidates:
        raise FileNotFoundError(f"No versioned targets with manifest under {processed_root}")
    return max(candidates, key=lambda path: (_version_number(path), path.name))


def next_targets_version(processed_root):
    processed_root = Path(processed_root)
    numbers = [
        _version_number(path)
        for path in processed_root.glob("v*")
        if path.is_dir() and (path / "manifest.json").exists()
    ]
    return f"v{max(numbers, default=0) + 1}"


def latest_model_version(models_dir):
    models_dir = Path(models_dir)
    versions = [
        path.name
        for path in models_dir.glob("v*")
        if (path / "metadata.json").exists() and _version_number(path) >= 0
    ]
    if not versions:
        raise FileNotFoundError(f"No model versions under {models_dir}")
    return max(versions, key=_version_number)


def next_model_version(models_dir):
    models_dir = Path(models_dir)
    numbers = [
        _version_number(path)
        for path in models_dir.glob("v*")
        if (path / "metadata.json").exists() and _version_number(path) >= 0
    ]
    return f"v{max(numbers, default=0) + 1}"


def active_model_version(data_dir, explicit=None):
    if explicit:
        return str(explicit).strip()
    path = Path(data_dir) / "active_model"
    if path.exists():
        value = path.read_text().strip()
        if value:
            return value
    return DEFAULT_ACTIVE_VERSION


def recent_gate_window(targets_dir, days=14):
    manifest = json.loads((Path(targets_dir) / "manifest.json").read_text())
    max_times = []
    for entry in manifest.get("months", []):
        raw = entry.get("start_max_utc") or entry.get("start_min_utc")
        if raw:
            stamp = pd.Timestamp(raw)
            if stamp.tzinfo is None:
                stamp = stamp.tz_localize("UTC")
            else:
                stamp = stamp.tz_convert("UTC")
            max_times.append(stamp)
    if not max_times:
        raise ValueError("Manifest has no trip timestamps for gate window")
    latest = max(max_times)
    end = latest.normalize() + pd.Timedelta(days=1)
    start = end - pd.Timedelta(days=int(days))
    return start.date().isoformat(), end.date().isoformat()


def _atomic_write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    temp.replace(path)


def check_and_extend_targets(
    data_dir,
    processed_root=None,
    previous_targets=None,
    archive_dir=None,
    weather_cache=None,
    mapping_path=None,
    s3_base=S3_TRIPDATA_BASE,
    opener=urlopen,
    weather_fetcher=None,
    fetch_weather=True,
    skip_download=False,
):
    """Check S3 for the next monthly archive and extend targets if present."""
    data_dir = Path(data_dir)
    processed_root = Path(processed_root or data_dir / "processed")
    previous = (
        Path(previous_targets)
        if previous_targets is not None
        else latest_targets_dir(processed_root)
    )
    latest_month = latest_manifest_month(previous)
    target_month = next_month_tag(latest_month)
    url = archive_url(target_month, s3_base)
    log(f"Mlops: targets={previous} latest_month={latest_month}; checking {url}")
    if not archive_available(url, opener=opener):
        log(f"Mlops: no new monthly trip archive for {target_month} yet")
        return {
            "fresh_labels": False,
            "latest_month": latest_month,
            "next_expected_month": target_month,
            "targets_dir": str(previous),
            "previous_targets": str(previous),
            "archive_url": url,
        }
    if skip_download:
        log(f"Mlops: archive {target_month} is available (download skipped)")
        return {
            "fresh_labels": False,
            "archive_available": True,
            "latest_month": latest_month,
            "next_expected_month": target_month,
            "targets_dir": str(previous),
            "previous_targets": str(previous),
            "archive_url": url,
        }
    archive_dir = Path(archive_dir or data_dir / "raw" / "trips")
    archive_path = download_archive(
        url, archive_dir / f"{target_month}-citibike-tripdata.zip", opener=opener
    )
    out_dir = processed_root / next_targets_version(processed_root)
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite targets directory {out_dir}")
    mapping_path = Path(mapping_path or Path("reports/first-session/station_mapping.csv"))
    from .incremental import extend_targets

    log(f"Mlops: extending {previous.name} -> {out_dir.name} with month {target_month}")
    manifest = extend_targets(previous, archive_path, mapping_path, out_dir, target_month)
    if fetch_weather:
        from .weather import fetch_month

        weather_cache = Path(weather_cache or data_dir / "raw" / "weather_ext")
        for tag in (target_month, next_month_tag(target_month)):
            year, month = _parse_month(tag)
            log(f"Mlops: ensuring weather cache month {year}-{month:02d}")
            frame = fetch_month(year, month, weather_cache, fetcher=weather_fetcher)
            log(f"Mlops: weather cache {year}-{month:02d}: {len(frame):,} hours")
    return {
        "fresh_labels": True,
        "latest_month": target_month,
        "previous_month": latest_month,
        "next_expected_month": next_month_tag(target_month),
        "targets_dir": str(out_dir),
        "previous_targets": str(previous),
        "archive_path": str(archive_path),
        "archive_url": url,
        "stations": manifest.get("stations"),
        "months": manifest_months(out_dir),
    }


def _mapping_to_trip(mapping_path):
    path = Path(mapping_path)
    if not path.exists():
        return {}
    mapping = pd.read_csv(path, dtype="string")
    matched = mapping[mapping.mapping_status == "matched"]
    return {
        str(live): str(trip)
        for live, trip in zip(matched.gbfs_station_id, matched.trip_station_id)
        if isinstance(live, str) and isinstance(trip, str)
    }


def evaluate_logged_predictions(store_url, data_dir, targets_dir, month_tag, mapping_path):
    """Match stored predictions with newly released trip labels and score them."""
    from .store import Store

    start, end = month_bounds(month_tag)
    start_iso, end_iso = start.isoformat(), end.isoformat()
    store = Store.from_data_dir(data_dir, store_url)
    rows = store.predictions_between(start_iso, end_iso)
    result = {
        "generated_at": utc_now(),
        "month": month_tag,
        "range_start": start_iso,
        "range_end": end_iso,
        "targets_dir": str(targets_dir),
        "prediction_rows": len(rows),
        "matched_rows": 0,
        "unmatched_station_rows": 0,
        "unmatched_window_rows": 0,
        "horizons": {},
    }
    if not rows:
        log(f"Mlops: no logged predictions in {month_tag}")
        return result
    live_to_trip = _mapping_to_trip(mapping_path)
    predictions = pd.DataFrame(rows)
    predictions["target_window_utc"] = pd.to_datetime(
        predictions["target_window_utc"], utc=True, errors="coerce"
    )
    predictions["station_id"] = predictions["station_id"].astype("string")
    predictions["trip_station_id"] = predictions["station_id"].map(live_to_trip)
    unmapped = predictions["trip_station_id"].isna()
    result["unmatched_station_rows"] = int(unmapped.sum())
    predictions = predictions.loc[~unmapped].copy()
    if predictions.empty:
        return result
    import pyarrow.dataset as ds

    for horizon, group in predictions.groupby("horizon_min"):
        horizon = int(horizon)
        dataset = ds.dataset(Path(targets_dir) / f"targets_{horizon}min", format="parquet")
        table = dataset.to_table(
            columns=["station_id", "window_start_utc", "departures", "arrivals"],
            filter=(ds.field("window_start_utc") >= start) & (ds.field("window_start_utc") < end),
        )
        target = table.to_pandas()
        target["station_id"] = target.station_id.astype("string")
        target["window_start_utc"] = pd.to_datetime(target.window_start_utc, utc=True)
        merged = group.merge(
            target,
            left_on=["trip_station_id", "target_window_utc"],
            right_on=["station_id", "window_start_utc"],
            how="inner",
            suffixes=("_pred", "_truth"),
        )
        horizon_report = {
            "prediction_rows": int(len(group)),
            "matched_rows": int(len(merged)),
            "unmatched_window_rows": int(len(group) - len(merged)),
            "models": {},
        }
        for model_version, model_rows in merged.groupby("model_version"):
            dep_error = model_rows["departures_pred"].astype(float) - model_rows[
                "departures_truth"
            ].astype(float)
            arr_error = model_rows["arrivals_pred"].astype(float) - model_rows[
                "arrivals_truth"
            ].astype(float)
            horizon_report["models"][str(model_version)] = {
                "rows": int(len(model_rows)),
                "coverage_pct": round(len(model_rows) / len(group) * 100.0, 2),
                "departures_mae": float(dep_error.abs().mean()),
                "arrivals_mae": float(arr_error.abs().mean()),
                "departures_bias": float(dep_error.mean()),
                "arrivals_bias": float(arr_error.mean()),
            }
        result["horizons"][f"{horizon}min"] = horizon_report
        result["matched_rows"] += int(len(merged))
        result["unmatched_window_rows"] += int(len(group) - len(merged))
    log(
        f"Mlops: logged prediction outcomes {month_tag}: {result['prediction_rows']:,} rows, "
        f"{result['matched_rows']:,} matched"
    )
    return result


def evaluate_active_on_month(
    active_version,
    targets_dir,
    month_tag,
    models_dir,
    weather_cache,
    data_dir,
    eval_days=14,
    horizons=(30, 60),
    flows=("departures", "arrivals"),
):
    """Evaluate the active model's flow MAE on newly released monthly labels."""
    _, next_month = month_bounds(month_tag)
    end = next_month + pd.Timedelta(days=1)
    start = end - pd.Timedelta(days=int(eval_days))
    log(f"Mlops: evaluating active {active_version} on {month_tag} ({start.date()}..{end.date()})")
    report = evaluate_version_window(
        active_version,
        targets_dir,
        start.date().isoformat(),
        end.date().isoformat(),
        models_dir=models_dir,
        weather_cache=weather_cache,
        horizons=tuple(horizons),
        flows=tuple(flows),
        data_dir=data_dir,
    )
    report["month"] = month_tag
    report["evaluation_kind"] = "monthly_active_model_labels"
    return report


def _drift_status(data_dir):
    path = Path(data_dir) / "drift_latest.json"
    if not path.exists():
        return "unknown", None
    try:
        payload = json.loads(path.read_text())
        return str(payload.get("status", "unknown")), payload
    except (OSError, ValueError):
        return "unreadable", None


def mlops_evaluate(
    data_dir,
    models_dir,
    processed_root=None,
    previous_targets=None,
    archive_dir=None,
    weather_cache=None,
    mapping_path=None,
    reports_dir=Path("reports"),
    state_out=None,
    active_version=None,
    s3_base=S3_TRIPDATA_BASE,
    eval_days=14,
    opener=urlopen,
    weather_fetcher=None,
    fetch_weather=True,
    skip_download=False,
    store_url=None,
    force_retrain=False,
):
    """Daily/monthly MLOps evaluation task.

    Checks for a new monthly trip archive, extends targets, evaluates the active
    model on new labels and matches logged predictions to those labels. Writes
    a state file that the train/gate task consumes.
    """
    data_dir = Path(data_dir)
    models_dir = Path(models_dir or data_dir / "models")
    processed_root = Path(processed_root or data_dir / "processed")
    reports_dir = Path(reports_dir)
    state_out = Path(state_out or data_dir / "mlops" / "state.json")
    archive_dir = Path(archive_dir or data_dir / "raw" / "trips")
    weather_cache = Path(weather_cache or data_dir / "raw" / "weather_ext")
    mapping_path = Path(mapping_path or Path("reports/first-session/station_mapping.csv"))
    active = active_model_version(data_dir, active_version)
    previous_state = {}
    if state_out.exists():
        try:
            previous_state = json.loads(state_out.read_text())
        except (OSError, ValueError):
            previous_state = {}
    drift_status, drift_payload = _drift_status(data_dir)
    target_info = check_and_extend_targets(
        data_dir,
        processed_root=processed_root,
        previous_targets=previous_targets,
        archive_dir=archive_dir,
        weather_cache=weather_cache,
        mapping_path=mapping_path,
        s3_base=s3_base,
        opener=opener,
        weather_fetcher=weather_fetcher,
        fetch_weather=fetch_weather,
        skip_download=skip_download,
    )
    targets_dir = Path(target_info["targets_dir"])
    latest_month = target_info.get("latest_month")
    flow_eval_path = None
    outcome_path = None
    flow_eval = None
    outcome_eval = None
    if target_info.get("fresh_labels"):
        month = target_info["latest_month"]
        generated = utc_now()
        flow_eval = evaluate_active_on_month(
            active,
            targets_dir,
            month,
            models_dir,
            weather_cache,
            data_dir,
            eval_days=eval_days,
        )
        flow_eval_path = reports_dir / "mlops" / f"monthly_flow_eval_{month}_{active}.json"
        _atomic_write_json(flow_eval_path, flow_eval)
        outcome_eval = evaluate_logged_predictions(
            store_url, data_dir, targets_dir, month, mapping_path
        )
        outcome_path = reports_dir / "mlops" / f"monthly_prediction_outcomes_{month}.json"
        _atomic_write_json(outcome_path, outcome_eval)
        from .store import Store

        try:
            store = Store.from_data_dir(data_dir, store_url)
            store.save_evaluation(f"monthly_flow_eval_{month}_{active}", generated, flow_eval)
            store.save_evaluation(f"monthly_prediction_outcomes_{month}", generated, outcome_eval)
        except Exception as error:
            log(f"Mlops: evaluation not stored in DB: {error}")
    drift_alert = drift_status not in ("ok", "unknown")
    previous_alert = previous_state.get("drift_status") not in ("ok", "unknown", None)
    if drift_alert:
        if previous_alert and str(previous_state.get("trigger_signature", "")).startswith("drift:"):
            drift_signature = previous_state["trigger_signature"]
        else:
            drift_signature = (
                f"drift:{drift_status}:{(drift_payload or {}).get('generated_at') or utc_now()}"
            )
    else:
        drift_signature = None
    new_trigger = (
        f"labels:{target_info['latest_month']}"
        if target_info.get("fresh_labels")
        else drift_signature
    )
    previous_trigger = previous_state.get("trigger_signature")
    previous_handled = previous_state.get("last_trigger_signature")
    pending_trigger = (
        previous_trigger if previous_trigger and previous_trigger != previous_handled else None
    )
    trigger_signature = new_trigger or pending_trigger
    retrain_required = bool(
        force_retrain or (trigger_signature and trigger_signature != previous_handled)
    )
    try:
        gate_start, gate_end = recent_gate_window(targets_dir, days=14)
    except Exception:
        gate_start = gate_end = None
    try:
        candidate_version = next_model_version(models_dir)
    except Exception:
        candidate_version = "v1"
    state = {
        "generated_at": utc_now(),
        "active_version": active,
        "candidate_version": candidate_version,
        "latest_targets_dir": str(targets_dir),
        "latest_month": latest_month,
        "next_expected_month": target_info.get("next_expected_month"),
        "fresh_labels": bool(target_info.get("fresh_labels")),
        "new_month": target_info.get("latest_month") if target_info.get("fresh_labels") else None,
        "archive_path": target_info.get("archive_path"),
        "archive_url": target_info.get("archive_url"),
        "drift_status": drift_status,
        "drift_generated_at": (drift_payload or {}).get("generated_at"),
        "monitoring_warrants_retrain": bool(drift_alert),
        "trigger_signature": trigger_signature,
        "last_trigger_signature": previous_handled,
        "retrain_required": retrain_required,
        "flow_eval_path": str(flow_eval_path) if flow_eval_path else None,
        "prediction_outcomes_path": str(outcome_path) if outcome_path else None,
        "gate_window": {"start": gate_start, "end": gate_end},
        "months": target_info.get("months") or manifest_months(targets_dir),
    }
    _atomic_write_json(state_out, state)
    try:
        from .store import Store

        store = Store.from_data_dir(data_dir, store_url)
        store.save_evaluation("mlops_state", state["generated_at"], state)
    except Exception as error:
        log(f"Mlops: state not stored in DB: {error}")
    log(
        f"Mlops: evaluate done: fresh_labels={state['fresh_labels']}, "
        f"drift={drift_status}, retrain_required={retrain_required}, "
        f"state={state_out}"
    )
    return state


def _trainer_candidate(
    candidate_version,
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
    from .model import run_training

    log(f"Mlops: training candidate {candidate_version} from {targets_dir}")
    result = run_training(
        targets_dir,
        models_dir,
        candidate_version,
        mapping_path=mapping_path,
        months=tuple(months),
        weather=True,
        weather_cache=weather_cache,
        feature_groups=DEFAULT_TRAIN_FEATURES,
        trees=int(trees),
        offset_statistic="median",
        calibrate=True,
        shrinkage="busy",
        poisson=True,
        extra_params={
            "num_leaves": int(num_leaves),
            "min_child_samples": int(min_child_samples),
            "colsample_bytree": float(colsample),
        },
        val_days=int(val_days),
        test_days=int(test_days),
        early_stopping=int(early_stopping),
    )
    log(f"Mlops: candidate {candidate_version} training complete")
    return result


def mlops_train_if_needed(
    state_path,
    data_dir,
    models_dir,
    mapping_path,
    weather_cache,
    reports_dir=Path("reports"),
    store_url=None,
    active_version=None,
    candidate_version=None,
    trees=1200,
    num_leaves=63,
    min_child_samples=80,
    colsample=0.8,
    val_days=14,
    test_days=14,
    early_stopping=50,
    gate_days=14,
    candidate_risk_file=None,
    active_risk_file=None,
    activate_if_accepted=False,
    force=False,
    trainer=None,
    activator=None,
):
    """Trigger candidate training and promotion gate if state says needed."""
    data_dir = Path(data_dir)
    models_dir = Path(models_dir or data_dir / "models")
    state_path = Path(state_path or data_dir / "mlops" / "state.json")
    if not state_path.exists():
        raise FileNotFoundError(
            f"Missing MLOps state: {state_path}; run mlops-cycle evaluate first"
        )
    state = json.loads(state_path.read_text())
    active = active_version or state.get("active_version") or active_model_version(data_dir)
    candidate = (
        candidate_version or state.get("candidate_version") or next_model_version(models_dir)
    )
    if not force and not state.get("retrain_required"):
        log("Mlops: retrain not triggered (no fresh labels and no drift alert)")
        return {"trained": False, "reason": "no_trigger", "state": state}
    targets_dir = Path(state["latest_targets_dir"])
    mapping_path = Path(mapping_path or Path("reports/first-session/station_mapping.csv"))
    weather_cache = Path(weather_cache or data_dir / "raw" / "weather_ext")
    reports_dir = Path(reports_dir)
    candidate_dir = models_dir / candidate
    trained = False
    if force or not (candidate_dir / "metadata.json").exists():
        trainer_fn = trainer or _trainer_candidate
        months = state.get("months") or manifest_months(targets_dir)
        trainer_fn(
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
        )
        trained = True
        log_experiment(
            candidate,
            models_dir=models_dir,
            out_dir=reports_dir / "experiments",
            store_url=store_url,
        )
    else:
        log(f"Mlops: candidate {candidate} already exists; skipping training")
    window = state.get("gate_window") or {}
    start = window.get("start")
    end = window.get("end")
    if not start or not end:
        start, end = recent_gate_window(targets_dir, days=gate_days)
    candidate_risk = (
        json.loads(Path(candidate_risk_file).read_text()) if candidate_risk_file else None
    )
    active_risk = json.loads(Path(active_risk_file).read_text()) if active_risk_file else None
    promotion_path = reports_dir / "mlops" / f"promotion_{candidate}_vs_{active}.json"
    gate = promotion_gate(
        candidate,
        active,
        targets_dir,
        start,
        end,
        models_dir=models_dir,
        weather_cache=weather_cache,
        data_dir=data_dir,
        out_path=promotion_path,
        store_url=store_url,
        candidate_risk_metrics=candidate_risk,
        active_risk_metrics=active_risk,
    )
    activated = False
    if gate.get("accepted") and activate_if_accepted:
        if activator is not None:
            activator(candidate)
        else:
            script = Path(__file__).resolve().parents[2] / "ops" / "activate-model.sh"
            if not script.exists():
                raise FileNotFoundError(f"Missing activation script: {script}")
            subprocess.run([str(script), candidate], check=True)
        activated = True
        log(f"Mlops: activated candidate {candidate}")
    state.update(
        {
            "last_train_at": utc_now() if trained else state.get("last_train_at"),
            "last_candidate": candidate,
            "promotion_path": str(promotion_path),
            "promotion_accepted": bool(gate.get("accepted")),
            "activated": activated,
            "last_trigger_signature": state.get("trigger_signature")
            or state.get("last_trigger_signature"),
            "retrain_required": False,
            "gate_window": {"start": start, "end": end},
        }
    )
    _atomic_write_json(state_path, state)
    log(
        f"Mlops: candidate {candidate} vs {active}: "
        f"{'ACCEPTED' if gate.get('accepted') else 'REJECTED'} "
        f"(activated={activated})"
    )
    return {
        "trained": trained,
        "candidate": candidate,
        "active": active,
        "accepted": bool(gate.get("accepted")),
        "activated": activated,
        "promotion_path": str(promotion_path),
        "state": state,
    }


def mlops_cycle(
    data_dir,
    models_dir=None,
    processed_root=None,
    previous_targets=None,
    archive_dir=None,
    weather_cache=None,
    mapping_path=None,
    reports_dir=Path("reports"),
    state_out=None,
    active_version=None,
    candidate_version=None,
    s3_base=S3_TRIPDATA_BASE,
    eval_days=14,
    opener=urlopen,
    weather_fetcher=None,
    fetch_weather=True,
    skip_download=False,
    store_url=None,
    force_retrain=False,
    skip_evaluate=False,
    evaluate_only=False,
    trees=1200,
    num_leaves=63,
    min_child_samples=80,
    colsample=0.8,
    val_days=14,
    test_days=14,
    early_stopping=50,
    gate_days=14,
    candidate_risk_file=None,
    active_risk_file=None,
    activate_if_accepted=False,
    trainer=None,
    activator=None,
):
    data_dir = Path(data_dir)
    models_dir = Path(models_dir or data_dir / "models")
    state_out = Path(state_out or data_dir / "mlops" / "state.json")
    if not skip_evaluate:
        state = mlops_evaluate(
            data_dir,
            models_dir,
            processed_root=processed_root,
            previous_targets=previous_targets,
            archive_dir=archive_dir,
            weather_cache=weather_cache,
            mapping_path=mapping_path,
            reports_dir=reports_dir,
            state_out=state_out,
            active_version=active_version,
            s3_base=s3_base,
            eval_days=eval_days,
            opener=opener,
            weather_fetcher=weather_fetcher,
            fetch_weather=fetch_weather,
            skip_download=skip_download,
            store_url=store_url,
            force_retrain=force_retrain,
        )
    else:
        if not state_out.exists():
            raise FileNotFoundError(f"Missing MLOps state: {state_out}")
        state = json.loads(state_out.read_text())
    if evaluate_only:
        return {"evaluated": True, "trained": False, "state": state}
    result = mlops_train_if_needed(
        state_out,
        data_dir,
        models_dir,
        mapping_path=mapping_path,
        weather_cache=weather_cache,
        reports_dir=reports_dir,
        store_url=store_url,
        active_version=active_version,
        candidate_version=candidate_version,
        trees=trees,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        colsample=colsample,
        val_days=val_days,
        test_days=test_days,
        early_stopping=early_stopping,
        gate_days=gate_days,
        candidate_risk_file=candidate_risk_file,
        active_risk_file=active_risk_file,
        activate_if_accepted=activate_if_accepted,
        force=force_retrain,
        trainer=trainer,
        activator=activator,
    )
    result["evaluated"] = not skip_evaluate
    return result
