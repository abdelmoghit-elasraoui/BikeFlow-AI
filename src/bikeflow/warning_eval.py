"""Warning-quality evaluation against archived GBFS snapshots.

A forecast is issued before a target window starts. The archived snapshots tell
us what actually happened during that window: did the station report zero bikes
(empty) or zero docks (full) at any sampled minute? This evaluates the queue
the way a dispatcher experiences it -- flag precision/recall, top-K lift and
probability calibration -- instead of only forecast MAE.

Snapshot truth needs no trip archive, so November and December snapshots can be
scored as soon as they exist. Issue-time state is read from the last snapshot at
or before the target window, matching the serving feature definition.
"""

from __future__ import annotations

import bisect
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .api import assess_stations
from .features import build as features_build
from .features import load_events
from .live import CORRECTION_FEATURES, parse_poll
from .live import list_polls as live_list_polls
from .model import calibration_weight, poisson_predict
from .progress import log
from .weather import load as load_weather


def _eligible_issue(state):
    return (
        bool(state.get("is_installed"))
        and bool(state.get("is_renting"))
        and bool(state.get("is_returning"))
        and (int(state.get("bikes", 0)) + int(state.get("docks", 0))) > 0
    )


def _window_starts(start, end, horizon):
    start_ts = pd.Timestamp(start)
    if start_ts.tzinfo is None:
        start_ts = start_ts.tz_localize("UTC")
    else:
        start_ts = start_ts.tz_convert("UTC")
    end_ts = pd.Timestamp(end)
    if end_ts.tzinfo is None:
        end_ts = end_ts.tz_localize("UTC")
    else:
        end_ts = end_ts.tz_convert("UTC")
    first = start_ts.floor(f"{horizon}min")
    return pd.date_range(first, end_ts, freq=f"{horizon}min", inclusive="left")


def build_availability_outcomes(
    data_dir,
    station_codes,
    start,
    end,
    horizon=30,
    sample_minutes=10,
    max_windows=None,
):
    """Build issue-state + observed empty/full outcomes per station/window."""
    data_dir = Path(data_dir)
    windows = _window_starts(start, end, horizon)
    if max_windows is not None:
        windows = windows[: int(max_windows)]
    if len(windows) == 0:
        raise ValueError("Empty window range")
    # Include polls through one horizon after the last target window.
    search_end = windows[-1] + pd.Timedelta(minutes=horizon + 1)
    polls = live_list_polls(data_dir, windows[0], search_end + pd.Timedelta(days=1))
    if not polls:
        raise FileNotFoundError(
            f"No raw snapshots between {windows[0]} and {search_end} under {data_dir}/raw/gbfs"
        )
    times = [stamp for stamp, _ in polls]
    log(
        f"Warning: {len(polls):,} archived polls, {len(windows):,} target windows "
        f"({horizon}min)"
    )
    cache = {}

    def poll_state(index):
        if index in cache:
            return cache[index]
        try:
            capacity, rows = parse_poll(polls[index][1])
        except Exception:
            cache[index] = {}
            return {}
        states = {}
        for row in rows:
            code = station_codes.get(str(row.get("station_id")))
            if code is None:
                continue
            bikes = int(row.get("num_bikes_available") or 0)
            docks = int(row.get("num_docks_available") or 0)
            size = int(capacity.get(row.get("station_id")) or 0) or (bikes + docks)
            states[int(code)] = {
                "bikes": bikes,
                "docks": docks,
                "capacity": size,
                "is_installed": int(bool(row.get("is_installed"))),
                "is_renting": int(bool(row.get("is_renting"))),
                "is_returning": int(bool(row.get("is_returning"))),
            }
        if len(cache) > 300:
            cache.pop(next(iter(cache)))
        cache[index] = states
        return states

    rows = []
    for number, window in enumerate(windows, 1):
        issue_index = bisect.bisect_right(times, window.to_pydatetime()) - 1
        if issue_index < 0:
            continue
        issue_age = (window.to_pydatetime() - times[issue_index]).total_seconds()
        if issue_age > 900:
            continue
        issue_states = poll_state(issue_index)
        if not issue_states:
            continue
        outcome_indices = []
        sample = window
        while sample <= window + pd.Timedelta(minutes=horizon):
            index = bisect.bisect_right(times, sample.to_pydatetime()) - 1
            if index > issue_index and index not in outcome_indices:
                outcome_indices.append(index)
            sample += pd.Timedelta(minutes=sample_minutes)
        outcome_states = [poll_state(index) for index in outcome_indices]
        for code, state in issue_states.items():
            if not _eligible_issue(state):
                continue
            bikes = int(state["bikes"])
            docks = int(state["docks"])
            capacity = int(state["capacity"]) or (bikes + docks)
            went_empty = False
            went_full = False
            for future in outcome_states:
                next_state = future.get(code)
                if not next_state or not next_state.get("is_installed") or not next_state.get("is_renting"):
                    continue
                if next_state["bikes"] == 0:
                    went_empty = True
                if next_state["docks"] == 0:
                    went_full = True
            rows.append(
                {
                    "station_code": int(code),
                    "window_start_utc": window,
                    "bikes": bikes,
                    "docks": docks,
                    "capacity": capacity,
                    "bike_ratio": bikes / capacity if capacity else 0.0,
                    "dock_ratio": docks / capacity if capacity else 0.0,
                    "is_renting": int(state["is_renting"]),
                    "is_empty": int(bikes == 0),
                    "is_full": int(docks == 0),
                    "went_empty": bool(went_empty),
                    "went_full": bool(went_full),
                    "new_empty": bool(went_empty and bikes > 0),
                    "new_full": bool(went_full and docks > 0),
                }
            )
        if number % 500 == 0:
            log(
                f"Warning: parsed {number:,}/{len(windows):,} windows, "
                f"{len(rows):,} station-window outcomes"
            )
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["window_start_utc"] = pd.to_datetime(frame.window_start_utc, utc=True)
        frame["station_code"] = frame.station_code.astype("int32")
    log(
        f"Warning: {len(frame):,} station-window outcomes, "
        f"{frame.window_start_utc.nunique() if len(frame) else 0:,} windows, "
        f"{frame.went_empty.mean() * 100 if len(frame) else 0:.1f}% empty, "
        f"{frame.went_full.mean() * 100 if len(frame) else 0:.1f}% full"
    )
    return frame


def _load_model_bundle(models_dir, data_dir):
    models_dir = Path(models_dir)
    metadata = json.loads((models_dir / "metadata.json").read_text())
    feature_groups = metadata.get("feature_groups") or (
        ["calendar", "weather"] if metadata.get("weather") else ["calendar"]
    )
    model_features = metadata.get("feature_columns") or []
    context = None
    if metadata.get("station_context"):
        columns = metadata.get("station_columns") or [
            "latitude",
            "longitude",
            "neighbours_500m",
        ]
        context = pd.DataFrame(
            [(int(code), *values) for code, values in metadata["station_context"].items()],
            columns=["station_code", *columns],
        )
        for name in columns:
            if name != "neighbours_500m":
                context[name] = pd.to_numeric(context[name], errors="coerce")
    events = None
    if "events" in feature_groups:
        source = (metadata.get("events") or {}).get("source")
        candidates = [
            source,
            Path(data_dir) / "events" / "nyc_events.csv",
            Path(data_dir) / "events.csv",
        ]
        events = load_events(next((path for path in candidates if path and Path(path).exists()), None))
    l1_models, base_tables, decision_models, decision_tables = {}, {}, {}, {}
    for horizon in (30, 60):
        for flow in ("departures", "arrivals"):
            path = models_dir / f"{horizon}min_{flow}.txt"
            if path.exists():
                l1_models[(horizon, flow)] = lgb.Booster(model_file=str(path))
            base_path = models_dir / f"{horizon}min_{flow}_base.npy"
            if base_path.exists():
                base_tables[(horizon, flow)] = np.load(base_path)
    decision_meta = metadata.get("decision_model") or {}
    if decision_meta.get("objective") == "poisson":
        for horizon in (30, 60):
            for flow in ("departures", "arrivals"):
                entry = decision_meta.get("models", {}).get(f"{horizon}min", {}).get(flow)
                if not entry:
                    continue
                model_path = models_dir / entry["model_file"]
                base_path = models_dir / entry["base_file"]
                if model_path.exists() and base_path.exists():
                    decision_models[(horizon, flow)] = lgb.Booster(model_file=str(model_path))
                    decision_tables[(horizon, flow)] = np.load(base_path)
    live_models = {}
    metrics_path = models_dir / "live_metrics.json"
    if metrics_path.exists():
        live_metrics = json.loads(metrics_path.read_text())
        for horizon in (30, 60):
            for flow in ("departures", "arrivals"):
                entry = live_metrics.get(f"{horizon}min", {}).get(flow)
                if not entry or not entry.get("validation", {}).get("enabled"):
                    continue
                path = models_dir / entry["model_file"]
                if path.exists():
                    live_models[(horizon, flow)] = {
                        "booster": lgb.Booster(model_file=str(path)),
                        "features": entry.get("features", CORRECTION_FEATURES),
                    }
    return {
        "metadata": metadata,
        "feature_groups": feature_groups,
        "model_features": model_features,
        "context": context,
        "events": events,
        "l1_models": l1_models,
        "base_tables": base_tables,
        "decision_models": decision_models,
        "decision_tables": decision_tables,
        "live_models": live_models,
    }


def score_outcomes(outcomes, bundle, weather_frame, horizon):
    """Run the serving model on each (station, window) issue state."""
    metadata = bundle["metadata"]
    frame = outcomes[["station_code", "window_start_utc"]].copy()
    frame = features_build(
        frame,
        bundle["feature_groups"],
        weather=weather_frame,
        context=bundle["context"],
        events=bundle["events"],
    )
    slot = (
        frame.minute_slot.to_numpy(np.int64) // 30 if horizon == 30 else frame.hour.to_numpy(np.int64)
    )
    key = (
        frame.station_code.to_numpy(np.int64) * 336
        + frame.weekday.to_numpy(np.int64) * 48
        + slot
    )
    calibration = metadata.get("calibration", {})
    features = bundle["model_features"]
    predictions = {}
    for flow in ("departures", "arrivals"):
        decision = bundle["decision_models"].get((horizon, flow))
        if decision is not None:
            table = bundle["decision_tables"][(horizon, flow)]
            raw = poisson_predict(decision, frame, features, table[key])
        else:
            booster = bundle["l1_models"].get((horizon, flow))
            table = bundle["base_tables"].get((horizon, flow))
            if booster is None:
                raise ValueError(f"No trained model for {horizon}min {flow}")
            cal_entry = calibration.get(f"{horizon}min", {}).get(flow, 1.0)
            weight = calibration_weight(
                cal_entry, hours=frame.hour.to_numpy(np.int64), base=table[key] if table is not None else None
            )
            raw = (table[key] if table is not None else 0.0) + weight * booster.predict(frame[features])
        correction = bundle["live_models"].get((horizon, flow))
        if correction is not None:
            for name in (
                "bikes",
                "docks",
                "capacity",
                "bike_ratio",
                "dock_ratio",
                "is_renting",
                "is_empty",
                "is_full",
            ):
                frame[name] = outcomes[name].to_numpy()
            frame["calendar"] = raw
            raw = raw + correction["booster"].predict(frame[correction["features"]])
        predictions[flow] = np.maximum(0.0, raw)
    states = [
        {
            "num_bikes_available": int(b),
            "num_docks_available": int(d),
            "capacity": int(c),
        }
        for b, d, c in zip(outcomes.bikes, outcomes.docks, outcomes.capacity)
    ]
    assessments = assess_stations(
        states,
        predictions["departures"].tolist(),
        predictions["arrivals"].tolist(),
    )
    out = outcomes.copy()
    out["forecast_departures"] = predictions["departures"]
    out["forecast_arrivals"] = predictions["arrivals"]
    for field in (
        "risk_score",
        "p_empty",
        "p_full",
        "expected_bikes_shortfall",
        "expected_docks_shortfall",
        "target_bikes",
        "suggested_bikes",
        "imbalance_ratio",
        "priority_score",
        "recommendation",
        "state",
    ):
        out[field] = [assessment[field] for assessment in assessments]
    return out


def _topk_metrics(frame, score_column, event_column, topk):
    """Per-window top-K precision/lift for a ranking score vs observed events."""
    metrics = {}
    if frame.empty:
        return metrics
    base_rate = float(frame[event_column].mean())
    for k in topk:
        precisions, recalls = [], []
        for _, window in frame.groupby("window_start_utc"):
            n = len(window)
            take = min(int(k), n)
            if take == 0:
                continue
            top = window.nlargest(take, score_column)
            hits = int(top[event_column].sum())
            precisions.append(hits / take)
            total_events = int(window[event_column].sum())
            recalls.append(hits / total_events if total_events else np.nan)
        precision = float(np.nanmean(precisions)) if precisions else 0.0
        recall_values = [value for value in recalls if not np.isnan(value)]
        recall = float(np.nanmean(recall_values)) if recall_values else 0.0
        metrics[f"precision_at_{k}"] = precision
        metrics[f"recall_at_{k}"] = recall
        metrics[f"lift_at_{k}"] = precision / base_rate if base_rate > 0 else None
    return metrics


def warning_metrics(scored, horizon=30, topk=(10, 20, 50)):
    frame = scored.copy()
    frame["went_any"] = frame.went_empty | frame.went_full
    frame["new_any"] = frame.new_empty | frame.new_full
    frame["flagged_any"] = frame.state.isin(["warning", "critical"])
    frame["flagged_critical"] = frame.state == "critical"
    frame["current_imbalance"] = (
        (frame.bikes - frame.docks).abs() / (frame.bikes + frame.docks).replace(0, np.nan)
    ).fillna(0.0)
    rows = len(frame)
    windows = int(frame.window_start_utc.nunique()) if rows else 0
    result = {
        "horizon_min": int(horizon),
        "rows": rows,
        "windows": windows,
        "event_rate_any": float(frame.went_any.mean()) if rows else 0.0,
        "event_rate_empty": float(frame.went_empty.mean()) if rows else 0.0,
        "event_rate_full": float(frame.went_full.mean()) if rows else 0.0,
        "event_rate_new_any": float(frame.new_any.mean()) if rows else 0.0,
        "event_rate_new_empty": float(frame.new_empty.mean()) if rows else 0.0,
        "event_rate_new_full": float(frame.new_full.mean()) if rows else 0.0,
        "issue_empty_rate": float(frame.is_empty.mean()) if rows else 0.0,
        "issue_full_rate": float(frame.is_full.mean()) if rows else 0.0,
        "flagged_rate": float(frame.flagged_any.mean()) if rows else 0.0,
        "critical_rate": float(frame.flagged_critical.mean()) if rows else 0.0,
        "mean_p_empty": float(frame.p_empty.mean()) if rows else 0.0,
        "mean_p_full": float(frame.p_full.mean()) if rows else 0.0,
        "mean_risk_score": float(frame.risk_score.mean()) if rows else 0.0,
    }
    for name, flag, truth in (
        ("any", "flagged_any", "went_any"),
        ("critical_any", "flagged_critical", "went_any"),
        ("empty", "flagged_any", "went_empty"),
        ("full", "flagged_any", "went_full"),
    ):
        tp = int((frame[flag] & frame[truth]).sum())
        fp = int((frame[flag] & ~frame[truth]).sum())
        fn = int((~frame[flag] & frame[truth]).sum())
        result[f"{name}_precision"] = tp / (tp + fp) if tp + fp else None
        result[f"{name}_recall"] = tp / (tp + fn) if tp + fn else None
        result[f"{name}_f1"] = (
            2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
        )
    result["topk_priority"] = _topk_metrics(frame, "priority_score", "went_any", topk)
    result["topk_priority_new"] = _topk_metrics(frame, "priority_score", "new_any", topk)
    result["topk_p_empty"] = _topk_metrics(frame, "p_empty", "went_empty", topk)
    result["topk_p_full"] = _topk_metrics(frame, "p_full", "went_full", topk)
    result["topk_baseline_imbalance"] = _topk_metrics(
        frame, "current_imbalance", "went_any", topk
    )
    return result


def evaluate_warnings(
    models_dir,
    data_dir,
    start,
    end,
    horizon=30,
    sample_minutes=10,
    weather_cache=Path("data/raw/weather_ext"),
    out_path=None,
    max_windows=None,
    topk=(10, 20, 50),
):
    bundle = _load_model_bundle(models_dir, data_dir)
    station_codes = bundle["metadata"].get("station_codes", {})
    outcomes = build_availability_outcomes(
        data_dir,
        station_codes,
        start,
        end,
        horizon=horizon,
        sample_minutes=sample_minutes,
        max_windows=max_windows,
    )
    if outcomes.empty:
        raise ValueError("No outcomes produced from the archived snapshots")
    weather_start = str(outcomes.window_start_utc.min().date())
    weather_end = str((outcomes.window_start_utc.max() + pd.Timedelta(days=2)).date())
    weather_frame = None
    if "weather" in bundle["feature_groups"]:
        weather_frame = load_weather(weather_start, weather_end, weather_cache)
    scored = score_outcomes(outcomes, bundle, weather_frame, horizon)
    metrics = warning_metrics(scored, horizon=horizon, topk=topk)
    metrics.update(
        {
            "model_version": bundle["metadata"].get("version"),
            "range_start": str(outcomes.window_start_utc.min()),
            "range_end": str(outcomes.window_start_utc.max()),
            "sample_minutes": sample_minutes,
        }
    )
    log(
        f"Warning {horizon}min: {metrics['rows']:,} station-windows, "
        f"event rate {metrics['event_rate_any'] * 100:.2f}%, "
        f"flagged precision {metrics['any_precision']}, recall {metrics['any_recall']}"
    )
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics
