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
import gc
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
    windows=None,
    snapshot_tolerance_minutes=2,
    issue_lag_minutes=0,
):
    """Build issue-state + observed empty/full outcomes per station/window.

    Rows are accumulated in compact numpy arrays instead of dictionaries: a
    full November run is ~3M station-windows, which would otherwise exhaust a
    3GB VPS.
    """
    data_dir = Path(data_dir)
    if windows is None:
        windows = _window_starts(start, end, horizon)
    else:
        windows = pd.DatetimeIndex(windows)
    if max_windows is not None:
        windows = windows[: int(max_windows)]
    if len(windows) == 0:
        raise ValueError("Empty window range")
    search_end = windows[-1] + pd.Timedelta(minutes=horizon + 1)
    search_start = windows[0] - pd.Timedelta(days=1)
    polls = live_list_polls(data_dir, search_start, search_end + pd.Timedelta(days=1))
    if not polls:
        raise FileNotFoundError(
            f"No raw snapshots between {windows[0]} and {search_end} under {data_dir}/raw/gbfs"
        )
    times = [stamp for stamp, _ in polls]
    log(f"Warning: {len(polls):,} archived polls, {len(windows):,} target windows ({horizon}min)")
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
        if len(cache) > 60:
            cache.pop(next(iter(cache)))
        cache[index] = states
        return states

    columns = {
        "station_code": [],
        "window_index": [],
        "bikes": [],
        "docks": [],
        "capacity": [],
        "bike_ratio": [],
        "dock_ratio": [],
        "is_renting": [],
        "is_empty": [],
        "is_full": [],
        "went_empty": [],
        "went_full": [],
        "new_empty": [],
        "new_full": [],
        "outcome_observed": [],
        "end_bikes": [],
        "end_docks": [],
        "end_observed": [],
    }
    total_rows = 0
    tolerance_seconds = float(snapshot_tolerance_minutes) * 60.0
    for number, window in enumerate(windows, 1):
        issue_anchor = window - pd.Timedelta(minutes=int(issue_lag_minutes))
        issue_index = bisect.bisect_right(times, issue_anchor.to_pydatetime()) - 1
        if issue_index < 0:
            continue
        issue_age = (issue_anchor.to_pydatetime() - times[issue_index]).total_seconds()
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
        # Closest snapshot to the forecast horizon end within the matching
        # tolerance is the target for station-inventory evaluation. Missing or
        # too-distant snapshots are marked unevaluable rather than zero-filled.
        window_end = window + pd.Timedelta(minutes=horizon)
        position = bisect.bisect_left(times, window_end.to_pydatetime())
        end_candidates = []
        if position < len(times):
            end_candidates.append(position)
        if position > 0:
            end_candidates.append(position - 1)
        end_index = None
        best_delta = None
        for candidate in end_candidates:
            delta = abs((times[candidate] - window_end.to_pydatetime()).total_seconds())
            if delta <= tolerance_seconds and (best_delta is None or delta < best_delta):
                best_delta = delta
                end_index = candidate
        end_states = poll_state(end_index) if end_index is not None else {}
        window_index = number - 1
        codes, bikes_list, docks_list, cap_list = [], [], [], []
        rent_list, empty_list, full_list = [], [], []
        went_empty_list, went_full_list, new_empty_list, new_full_list = [], [], [], []
        observed_list, end_bikes_list, end_docks_list, end_observed_list = [], [], [], []
        for code, state in issue_states.items():
            if not _eligible_issue(state):
                continue
            bikes = int(state["bikes"])
            docks = int(state["docks"])
            capacity = int(state["capacity"]) or (bikes + docks)
            went_empty = False
            went_full = False
            observed = False
            for future in outcome_states:
                next_state = future.get(code)
                if (
                    not next_state
                    or not next_state.get("is_installed")
                    or not next_state.get("is_renting")
                ):
                    continue
                observed = True
                if next_state["bikes"] == 0:
                    went_empty = True
                if next_state["docks"] == 0:
                    went_full = True
            end_state = end_states.get(code) if end_states else None
            end_ok = bool(
                end_state and end_state.get("is_installed") and end_state.get("is_renting")
            )
            codes.append(code)
            bikes_list.append(bikes)
            docks_list.append(docks)
            cap_list.append(capacity)
            rent_list.append(int(state["is_renting"]))
            empty_list.append(int(bikes == 0))
            full_list.append(int(docks == 0))
            went_empty_list.append(went_empty)
            went_full_list.append(went_full)
            new_empty_list.append(went_empty and bikes > 0)
            new_full_list.append(went_full and docks > 0)
            observed_list.append(observed)
            end_bikes_list.append(int(end_state["bikes"]) if end_ok else -1)
            end_docks_list.append(int(end_state["docks"]) if end_ok else -1)
            end_observed_list.append(end_ok)
        count = len(codes)
        if count:
            columns["station_code"].append(np.asarray(codes, dtype=np.int32))
            columns["window_index"].append(np.full(count, window_index, dtype=np.int32))
            columns["bikes"].append(np.asarray(bikes_list, dtype=np.int32))
            columns["docks"].append(np.asarray(docks_list, dtype=np.int32))
            columns["capacity"].append(np.asarray(cap_list, dtype=np.int32))
            columns["bike_ratio"].append(
                np.asarray(bikes_list, dtype=np.float32)
                / np.maximum(np.asarray(cap_list, dtype=np.float32), 1.0)
            )
            columns["dock_ratio"].append(
                np.asarray(docks_list, dtype=np.float32)
                / np.maximum(np.asarray(cap_list, dtype=np.float32), 1.0)
            )
            columns["is_renting"].append(np.asarray(rent_list, dtype=np.int8))
            columns["is_empty"].append(np.asarray(empty_list, dtype=np.int8))
            columns["is_full"].append(np.asarray(full_list, dtype=np.int8))
            columns["went_empty"].append(np.asarray(went_empty_list, dtype=bool))
            columns["went_full"].append(np.asarray(went_full_list, dtype=bool))
            columns["new_empty"].append(np.asarray(new_empty_list, dtype=bool))
            columns["new_full"].append(np.asarray(new_full_list, dtype=bool))
            columns["outcome_observed"].append(np.asarray(observed_list, dtype=bool))
            columns["end_bikes"].append(np.asarray(end_bikes_list, dtype=np.int32))
            columns["end_docks"].append(np.asarray(end_docks_list, dtype=np.int32))
            columns["end_observed"].append(np.asarray(end_observed_list, dtype=bool))
            total_rows += count
        if number % 500 == 0:
            log(
                f"Warning: parsed {number:,}/{len(windows):,} windows, "
                f"{total_rows:,} station-window outcomes"
            )
    if total_rows == 0:
        return pd.DataFrame()
    arrays = {name: np.concatenate(values) for name, values in columns.items()}
    window_values = windows.take(arrays.pop("window_index"))
    frame = pd.DataFrame(arrays)
    frame.insert(0, "window_start_utc", window_values)
    frame["station_code"] = frame.station_code.astype("int32")
    frame["window_start_utc"] = pd.to_datetime(frame.window_start_utc, utc=True)
    log(
        f"Warning: {len(frame):,} station-window outcomes, "
        f"{frame.window_start_utc.nunique():,} windows, "
        f"{frame.went_empty.mean() * 100:.1f}% empty, "
        f"{frame.went_full.mean() * 100:.1f}% full"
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
        events = load_events(
            next((path for path in candidates if path and Path(path).exists()), None)
        )
    l1_models, base_tables, decision_models, decision_tables = {}, {}, {}, {}
    decision_calibrations = {}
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
                    cal_entry = entry.get("calibration")
                    decision_calibrations[(horizon, flow)] = (
                        float(cal_entry.get("scale", 1.0)) if isinstance(cal_entry, dict) else 1.0
                    )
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
        "decision_calibrations": decision_calibrations,
        "live_models": live_models,
    }


def score_outcomes(outcomes, bundle, weather_frame, horizon, chunk_size=250_000):
    """Run the serving model on each (station, window) issue state.

    Feature building and inference run in row chunks so a 3M-row November
    archive does not need the whole feature matrix in RAM at once.
    """
    metadata = bundle["metadata"]
    calibration = metadata.get("calibration", {})
    features = bundle["model_features"]
    parts = []
    total = len(outcomes)
    for start in range(0, total, chunk_size):
        chunk = outcomes.iloc[start : start + chunk_size].reset_index(drop=True)
        frame = chunk[["station_code", "window_start_utc"]].copy()
        frame = features_build(
            frame,
            bundle["feature_groups"],
            weather=weather_frame,
            context=bundle["context"],
            events=bundle["events"],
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
        forecasts = {}
        predictions = {}
        for flow in ("departures", "arrivals"):
            booster = bundle["l1_models"].get((horizon, flow))
            table = bundle["base_tables"].get((horizon, flow))
            if booster is None:
                raise ValueError(f"No trained model for {horizon}min {flow}")
            cal_entry = calibration.get(f"{horizon}min", {}).get(flow, 1.0)
            weight = calibration_weight(
                cal_entry,
                hours=frame.hour.to_numpy(np.int64),
                base=table[key] if table is not None else None,
            )
            forecast = (table[key] if table is not None else 0.0) + weight * booster.predict(
                frame[features]
            )
            decision = bundle["decision_models"].get((horizon, flow))
            if decision is not None:
                decision_table = bundle["decision_tables"][(horizon, flow)]
                scale = bundle.get("decision_calibrations", {}).get((horizon, flow), 1.0)
                raw = poisson_predict(decision, frame, features, decision_table[key], scale=scale)
            else:
                raw = forecast.copy()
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
                    frame[name] = chunk[name].to_numpy()
                # Live correction belongs to the L1 point forecast only; the
                # risk probabilities use the calibrated Poisson decision rates.
                frame["calendar"] = forecast
                forecast = forecast + correction["booster"].predict(frame[correction["features"]])
            forecasts[flow] = np.maximum(0.0, forecast)
            predictions[flow] = np.maximum(0.0, raw)
        states = [
            {
                "num_bikes_available": int(b),
                "num_docks_available": int(d),
                "capacity": int(c),
            }
            for b, d, c in zip(chunk.bikes, chunk.docks, chunk.capacity)
        ]
        assessments = assess_stations(
            states,
            predictions["departures"].tolist(),
            predictions["arrivals"].tolist(),
        )
        index = slice(start, min(start + chunk_size, total))
        part = outcomes.iloc[index][
            [
                "window_start_utc",
                "station_code",
                "bikes",
                "docks",
                "capacity",
                "is_empty",
                "is_full",
                "went_empty",
                "went_full",
            ]
            + [
                name
                for name in (
                    "outcome_observed",
                    "end_bikes",
                    "end_docks",
                    "end_observed",
                )
                if name in outcomes
            ]
        ].copy()
        if "new_empty" in outcomes:
            part["new_empty"] = outcomes.iloc[index]["new_empty"].to_numpy()
            part["new_full"] = outcomes.iloc[index]["new_full"].to_numpy()
        else:
            part["new_empty"] = part.went_empty & (part.bikes > 0)
            part["new_full"] = part.went_full & (part.docks > 0)
        if "outcome_observed" not in part:
            part["outcome_observed"] = True
        part["forecast_departures"] = forecasts["departures"].astype("float32")
        part["forecast_arrivals"] = forecasts["arrivals"].astype("float32")
        part["decision_departures"] = predictions["departures"].astype("float32")
        part["decision_arrivals"] = predictions["arrivals"].astype("float32")
        part["expected_bikes_after"] = np.maximum(
            0.0, chunk.bikes.to_numpy() + forecasts["arrivals"] - forecasts["departures"]
        ).astype("float32")
        part["expected_docks_after"] = np.maximum(
            0.0, chunk.docks.to_numpy() + forecasts["departures"] - forecasts["arrivals"]
        ).astype("float32")
        for field, dtype in (
            ("risk_score", "float32"),
            ("p_empty", "float32"),
            ("p_full", "float32"),
            ("priority_score", "float32"),
            ("state", None),
        ):
            values = [assessment[field] for assessment in assessments]
            part[field] = pd.Series(values, dtype=dtype) if dtype else values
        parts.append(part)
        log(f"Warning: scored {min(start + chunk_size, total):,}/{total:,} rows")
    scored = pd.concat(parts, ignore_index=True)
    scored["state"] = pd.Categorical(scored["state"])
    return scored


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


def _topk_composition(frame, score_column, topk=20):
    """Composition of top-K ranking: already failed vs new failure vs no event."""
    if frame.empty:
        return {}
    already_counts, new_counts, none_counts, sizes = [], [], [], []
    for _, window in frame.groupby("window_start_utc"):
        take = min(int(topk), len(window))
        if take == 0:
            continue
        top = window.nlargest(take, score_column)
        already = top["is_empty"].astype(bool) | top["is_full"].astype(bool)
        new = top["new_any"] & ~already
        none = ~(already | new)
        already_counts.append(float(already.mean()))
        new_counts.append(float(new.mean()))
        none_counts.append(float(none.mean()))
        sizes.append(take)
    if not sizes:
        return {"topk": int(topk), "rows": 0}
    return {
        "topk": int(topk),
        "rows": int(sum(sizes)),
        "already_failed_rate": float(np.mean(already_counts)),
        "new_failure_rate": float(np.mean(new_counts)),
        "no_new_failure_rate": float(np.mean(none_counts)),
    }


def warning_metrics(scored, horizon=30, topk=(10, 20, 50)):
    total_rows = len(scored)
    frame = scored.copy()
    if "outcome_observed" in frame:
        frame = frame[frame["outcome_observed"].fillna(False)].copy()
    unevaluable_rows = total_rows - len(frame)
    frame["went_any"] = frame.went_empty | frame.went_full
    frame["new_any"] = frame.new_empty | frame.new_full
    frame["flagged_any"] = frame.state.isin(["warning", "critical"])
    frame["flagged_critical"] = frame.state == "critical"
    frame["current_imbalance"] = (
        (frame.bikes - frame.docks).abs() / (frame.bikes + frame.docks).replace(0, np.nan)
    ).fillna(0.0)
    capacity = frame.capacity.replace(0, np.nan)
    bike_ratio = (frame.bikes / capacity).clip(lower=0.0, upper=1.0)
    dock_ratio = (frame.docks / capacity).clip(lower=0.0, upper=1.0)
    frame["boundary_closeness"] = (1.0 - np.minimum(bike_ratio, dock_ratio)).fillna(0.5)
    frame["working_issue"] = (frame.bikes > 0) & (frame.docks > 0)
    working = frame[frame["working_issue"]].copy()
    rows = len(frame)
    windows = int(frame.window_start_utc.nunique()) if rows else 0
    result = {
        "horizon_min": int(horizon),
        "rows": rows,
        "rows_total": int(total_rows),
        "unevaluable_rows": int(unevaluable_rows),
        "windows": windows,
        "event_rate_any": float(frame.went_any.mean()) if rows else 0.0,
        "event_rate_empty": float(frame.went_empty.mean()) if rows else 0.0,
        "event_rate_full": float(frame.went_full.mean()) if rows else 0.0,
        "event_rate_new_any": float(frame.new_any.mean()) if rows else 0.0,
        "event_rate_new_empty": float(frame.new_empty.mean()) if rows else 0.0,
        "event_rate_new_full": float(frame.new_full.mean()) if rows else 0.0,
        "issue_empty_rate": float(frame.is_empty.mean()) if rows else 0.0,
        "issue_full_rate": float(frame.is_full.mean()) if rows else 0.0,
        "already_failed_rows": int(
            (frame.is_empty.astype(bool) | frame.is_full.astype(bool)).sum()
        ),
        "working_issue_rows": int(len(working)),
        "flagged_rate": float(frame.flagged_any.mean()) if rows else 0.0,
        "critical_rate": float(frame.flagged_critical.mean()) if rows else 0.0,
        "mean_p_empty": float(frame.p_empty.mean()) if rows else 0.0,
        "mean_p_full": float(frame.p_full.mean()) if rows else 0.0,
        "mean_risk_score": float(frame.risk_score.mean()) if rows else 0.0,
    }
    for name, flag, truth in (
        ("any", "flagged_any", "went_any"),
        ("critical_any", "flagged_critical", "went_any"),
        ("new_any", "flagged_any", "new_any"),
        ("new_critical_any", "flagged_critical", "new_any"),
        ("empty", "flagged_any", "went_empty"),
        ("full", "flagged_any", "went_full"),
    ):
        tp = int((frame[flag] & frame[truth]).sum())
        fp = int((frame[flag] & ~frame[truth]).sum())
        fn = int((~frame[flag] & frame[truth]).sum())
        result[f"{name}_precision"] = tp / (tp + fp) if tp + fp else None
        result[f"{name}_recall"] = tp / (tp + fn) if tp + fn else None
        result[f"{name}_f1"] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    result["topk_priority"] = _topk_metrics(frame, "priority_score", "went_any", topk)
    result["topk_priority_new"] = _topk_metrics(frame, "priority_score", "new_any", topk)
    result["topk_p_empty"] = _topk_metrics(frame, "p_empty", "went_empty", topk)
    result["topk_p_full"] = _topk_metrics(frame, "p_full", "went_full", topk)
    result["topk_baseline_imbalance"] = _topk_metrics(frame, "current_imbalance", "went_any", topk)
    result["topk_priority_composition"] = _topk_composition(frame, "priority_score", topk=20)
    # Working-stations-only new-failure evaluation and closest-to-boundary baselines.
    result["topk_priority_working_new"] = _topk_metrics(working, "priority_score", "new_any", topk)
    result["topk_p_empty_working_new_empty"] = _topk_metrics(working, "p_empty", "new_empty", topk)
    result["topk_p_full_working_new_full"] = _topk_metrics(working, "p_full", "new_full", topk)
    result["topk_boundary_new_any"] = _topk_metrics(working, "boundary_closeness", "new_any", topk)
    result["topk_boundary_new_empty"] = _topk_metrics(
        working, "boundary_closeness", "new_empty", topk
    )
    result["topk_boundary_new_full"] = _topk_metrics(
        working, "boundary_closeness", "new_full", topk
    )
    result["topk_baseline_imbalance_new"] = _topk_metrics(
        working, "current_imbalance", "new_any", topk
    )
    # Station inventory estimate evaluated against the later GBFS snapshot at
    # the horizon end, within the matching tolerance. Missing outcomes are
    # reported as unevaluable, never counted as zero error.
    if "end_observed" in scored and "expected_bikes_after" in scored:
        end_mask = scored["end_observed"].fillna(False) & (scored["end_bikes"] >= 0)
        evaluable_inventory = scored[end_mask]
        result["inventory_evaluable_rows"] = int(len(evaluable_inventory))
        result["inventory_missing_rows"] = int(len(scored) - len(evaluable_inventory))
        if len(evaluable_inventory):
            bikes_error = (
                evaluable_inventory["expected_bikes_after"] - evaluable_inventory["end_bikes"]
            )
            docks_error = (
                evaluable_inventory["expected_docks_after"] - evaluable_inventory["end_docks"]
            )
            result["inventory_bikes_mae"] = float(bikes_error.abs().mean())
            result["inventory_docks_mae"] = float(docks_error.abs().mean())
            result["inventory_bikes_bias"] = float(bikes_error.mean())
            result["inventory_docks_bias"] = float(docks_error.mean())
        else:
            result["inventory_bikes_mae"] = None
            result["inventory_docks_mae"] = None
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
    window_chunk=100,
    snapshot_tolerance_minutes=2,
):
    bundle = _load_model_bundle(models_dir, data_dir)
    station_codes = bundle["metadata"].get("station_codes", {})
    windows = _window_starts(start, end, horizon)
    if max_windows is not None:
        windows = windows[: int(max_windows)]
    if len(windows) == 0:
        raise ValueError("Empty window range")
    weather_frame = None
    if "weather" in bundle["feature_groups"]:
        weather_frame = load_weather(
            str(windows[0].date()),
            str((windows[-1] + pd.Timedelta(days=2)).date()),
            weather_cache,
        )
    parts = []
    chunk_count = (len(windows) + int(window_chunk) - 1) // int(window_chunk)
    for number, offset in enumerate(range(0, len(windows), int(window_chunk)), 1):
        chunk_windows = windows[offset : offset + int(window_chunk)]
        log(f"Warning: window chunk {number}/{chunk_count} ({offset:,}/{len(windows):,} windows)")
        outcomes = build_availability_outcomes(
            data_dir,
            station_codes,
            start,
            end,
            horizon=horizon,
            sample_minutes=sample_minutes,
            windows=chunk_windows,
            snapshot_tolerance_minutes=snapshot_tolerance_minutes,
        )
        if outcomes.empty:
            continue
        parts.append(score_outcomes(outcomes, bundle, weather_frame, horizon))
        del outcomes
        gc.collect()
    if not parts:
        raise ValueError("No outcomes produced from the archived snapshots")
    scored = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()
    metrics = warning_metrics(scored, horizon=horizon, topk=topk)
    metrics.update(
        {
            "model_version": bundle["metadata"].get("version"),
            "range_start": str(scored.window_start_utc.min()),
            "range_end": str(scored.window_start_utc.max()),
            "sample_minutes": sample_minutes,
            "snapshot_tolerance_minutes": snapshot_tolerance_minutes,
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


def evaluate_lead_times(
    models_dir,
    data_dir,
    start,
    end,
    horizon=30,
    sample_minutes=10,
    lead_times=(30, 60),
    weather_cache=Path("data/raw/weather_ext"),
    out_path=None,
    max_windows=None,
    window_chunk=60,
):
    """Measure warning capture when the same target window is issued earlier.

    For each lead time L (minutes before the target window start), the issue
    snapshot is moved back to window - L while the target calendar window and
    outcome labels stay fixed. A station flagged on an earlier issue snapshot
    for an event that later occurs therefore gives a lead-time capture.
    """
    bundle = _load_model_bundle(models_dir, data_dir)
    station_codes = bundle["metadata"].get("station_codes", {})
    windows = _window_starts(start, end, horizon)
    if max_windows is not None:
        windows = windows[: int(max_windows)]
    if not len(windows):
        raise ValueError("Empty window range")
    weather_frame = None
    if "weather" in bundle["feature_groups"]:
        weather_frame = load_weather(
            str(windows[0].date()),
            str((windows[-1] + pd.Timedelta(days=2)).date()),
            weather_cache,
        )
    report = {}
    for lag in lead_times:
        lag = int(lag)
        parts = []
        chunk_count = (len(windows) + int(window_chunk) - 1) // int(window_chunk)
        for number, offset in enumerate(range(0, len(windows), int(window_chunk)), 1):
            chunk_windows = windows[offset : offset + int(window_chunk)]
            log(
                f"Lead-time {lag}min: chunk {number}/{chunk_count} "
                f"({offset:,}/{len(windows):,} windows)"
            )
            outcomes = build_availability_outcomes(
                data_dir,
                station_codes,
                start,
                end,
                horizon=horizon,
                sample_minutes=sample_minutes,
                windows=chunk_windows,
                issue_lag_minutes=lag,
            )
            if outcomes.empty:
                continue
            parts.append(score_outcomes(outcomes, bundle, weather_frame, horizon))
            del outcomes
            gc.collect()
        if not parts:
            report[str(lag)] = {"lead_minutes": lag, "rows": 0}
            continue
        scored = pd.concat(parts, ignore_index=True)
        metrics = warning_metrics(scored, horizon=horizon, topk=(10, 20, 50))
        report[str(lag)] = {
            "lead_minutes": lag,
            "rows": metrics["rows"],
            "windows": metrics["windows"],
            "event_rate_any": metrics["event_rate_any"],
            "event_rate_new_any": metrics.get("event_rate_new_any"),
            "flagged_rate": metrics["flagged_rate"],
            "critical_rate": metrics["critical_rate"],
            "any_precision": metrics["any_precision"],
            "any_recall": metrics["any_recall"],
            "critical_any_precision": metrics["critical_any_precision"],
            "critical_any_recall": metrics["critical_any_recall"],
            "new_any_precision": metrics.get("new_any_precision"),
            "new_any_recall": metrics.get("new_any_recall"),
            "topk_priority_precision_at_10": metrics["topk_priority"].get("precision_at_10"),
            "topk_priority_lift_at_10": metrics["topk_priority"].get("lift_at_10"),
        }
        log(
            f"Lead-time {lag}min: flagged rate {metrics['flagged_rate'] * 100:.1f}%, "
            f"any recall {metrics['any_recall']:.3f}, new recall "
            f"{metrics.get('new_any_recall')}"
        )
    result = {
        "model_version": bundle["metadata"].get("version"),
        "range_start": str(windows[0]),
        "range_end": str(windows[-1]),
        "sample_minutes": sample_minutes,
        "lead_times": report,
    }
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n")
    return result
