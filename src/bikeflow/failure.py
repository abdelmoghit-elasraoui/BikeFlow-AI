"""Failure-risk data, features, training, calibration and evaluation.

The deployed flow model stays focused on trip MAE. This module builds a
separate model family for the dispatcher question: among stations that are
currently working (bikes > 0 and docks > 0), which ones will hit empty or full
at any time in the next 30/60 minutes, and how severe will the outage be?
"""

from __future__ import annotations

import json
import shutil
import tempfile
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from .features import add_calendar, add_holidays
from .gbfs import utc_now
from .live import list_polls, parse_poll
from .progress import log
from .weather import WEATHER_FEATURES, add_weather_features, load_live
from .weather import load as load_weather

HISTORY_WINDOWS = (5, 15, 30, 60, 120)
DELTA_WINDOWS = (15, 60)
FAILURE_HORIZONS = (30, 60)
FAILURE_OUTCOMES = ("new_empty", "new_full", "new_any")
DURATION_MINUTES = 240
NON_FEATURE_COLUMNS = {
    "window_start_utc",
    "issue_time",
    "observed_30",
    "observed_60",
    "new_empty_30",
    "new_full_30",
    "new_any_30",
    "new_empty_60",
    "new_full_60",
    "new_any_60",
    "outage_minutes_4h",
    "observed_duration",
    "went_empty",
    "went_full",
}


def current_feature_names():
    return [
        "bikes",
        "docks",
        "capacity",
        "ebikes",
        "bikes_disabled",
        "docks_disabled",
        "bike_ratio",
        "dock_ratio",
        "min_bikes_docks",
        "min_ratio",
        "active_ratio",
        "ebike_ratio",
        "classic_bikes",
        "is_renting",
        "is_returning",
        "is_installed",
        "is_empty",
        "is_full",
        "keys_available",
    ]


def history_feature_names():
    names = []
    for window in HISTORY_WINDOWS:
        for field in (
            "bikes_mean",
            "bikes_min",
            "docks_mean",
            "docks_min",
            "empty_frac",
            "full_frac",
        ):
            names.append(f"{field}_{window}")
    for window in DELTA_WINDOWS:
        names.extend(
            [
                f"bikes_delta_{window}",
                f"docks_delta_{window}",
            ]
        )
    return names


def context_feature_names():
    return [
        "neighbor_500_mean_bike_ratio",
        "neighbor_500_mean_dock_ratio",
        "neighbor_500_empty_frac",
        "neighbor_1000_mean_bike_ratio",
        "neighbor_1000_empty_frac",
        "city_mean_bike_ratio",
        "city_empty_frac",
        "city_full_frac",
        "city_mean_bike_ratio_delta_30",
    ]


def time_feature_names():
    return [
        "weekday",
        "hour",
        "minute_slot",
        "is_weekend",
        "day_of_year",
        "is_holiday",
        "is_day_before_holiday",
        "is_day_after_holiday",
    ]


def failure_feature_columns():
    return [
        *current_feature_names(),
        *history_feature_names(),
        *context_feature_names(),
        *time_feature_names(),
        *WEATHER_FEATURES,
    ]


def _parse_station_codes(metadata):
    return {str(k): int(v) for k, v in (metadata.get("station_codes") or {}).items()}


def _neighbor_structures(metadata, station_codes):
    n_codes = max(station_codes.values(), default=0) + 1
    context = metadata.get("station_context") or {}
    lat = np.full(n_codes, np.nan, dtype=np.float64)
    lon = np.full(n_codes, np.nan, dtype=np.float64)
    for code, values in context.items():
        try:
            code_int = int(code)
        except (TypeError, ValueError):
            continue
        if 0 <= code_int < n_codes and isinstance(values, (list, tuple)) and len(values) >= 2:
            lat[code_int] = float(values[0])
            lon[code_int] = float(values[1])
    valid = np.isfinite(lat) & np.isfinite(lon)
    rows500, cols500, rows1000, cols1000 = [], [], [], []
    if valid.any():
        idx = np.flatnonzero(valid)
        lat_r = np.radians(lat[idx])
        lon_r = np.radians(lon[idx])
        dlat = lat_r[:, None] - lat_r[None, :]
        dlon = lon_r[:, None] - lon_r[None, :]
        a = (
            np.sin(dlat / 2) ** 2
            + np.cos(lat_r)[:, None] * np.cos(lat_r)[None, :] * np.sin(dlon / 2) ** 2
        )
        dist = 2 * 6_371_000 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        mask500 = (dist <= 500) & (dist > 0)
        mask1000 = (dist <= 1000) & (dist > 0)
        rr, cc = np.where(mask500)
        rows500, cols500 = idx[rr], idx[cc]
        rr, cc = np.where(mask1000)
        rows1000, cols1000 = idx[rr], idx[cc]
    a500 = sparse.csr_matrix(
        (np.ones(len(rows500), dtype=np.float32), (rows500, cols500)),
        shape=(n_codes, n_codes),
    )
    a1000 = sparse.csr_matrix(
        (np.ones(len(rows1000), dtype=np.float32), (rows1000, cols1000)),
        shape=(n_codes, n_codes),
    )
    counts500 = np.asarray(a500.sum(axis=1)).ravel()
    counts1000 = np.asarray(a1000.sum(axis=1)).ravel()
    return {
        "n_codes": n_codes,
        "a500": a500,
        "a1000": a1000,
        "counts500": counts500,
        "counts1000": counts1000,
        "lat": lat,
        "lon": lon,
    }


def load_snapshot_matrices(
    data_dir,
    station_codes,
    start,
    end,
    log_every=500,
    max_polls=None,
):
    """Read raw GBFS polls in [start, end) into dense station matrices."""
    data_dir = Path(data_dir)
    start_ts = pd.Timestamp(start)
    start_ts = (
        start_ts.tz_localize("UTC") if start_ts.tzinfo is None else start_ts.tz_convert("UTC")
    )
    end_ts = pd.Timestamp(end)
    end_ts = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")
    polls = [
        (stamp, path)
        for stamp, path in list_polls(data_dir, start, end)
        if start_ts <= stamp < end_ts
    ]
    if max_polls is not None:
        polls = polls[: int(max_polls)]
    if not polls:
        raise FileNotFoundError(f"No raw snapshots between {start} and {end} under {data_dir}")
    n_codes = max(station_codes.values(), default=0) + 1
    fields = (
        "bikes",
        "docks",
        "capacity",
        "ebikes",
        "bikes_disabled",
        "docks_disabled",
        "renting",
        "installed",
        "returning",
        "keys_available",
    )
    arrays = {field: np.full((len(polls), n_codes), np.nan, dtype=np.float32) for field in fields}
    times = pd.DatetimeIndex([stamp for stamp, _ in polls])
    corrupt = 0
    unmapped = 0
    for index, (stamp, path) in enumerate(polls):
        try:
            capacity, rows = parse_poll(path)
        except Exception:
            corrupt += 1
            continue
        for row in rows:
            code = station_codes.get(str(row.get("station_id")))
            if code is None:
                unmapped += 1
                continue
            if not 0 <= code < n_codes:
                continue
            bikes = row.get("num_bikes_available")
            docks = row.get("num_docks_available")
            arrays["bikes"][index, code] = np.nan if bikes is None else float(bikes)
            arrays["docks"][index, code] = np.nan if docks is None else float(docks)
            cap = capacity.get(str(row.get("station_id")))
            arrays["capacity"][index, code] = np.nan if not cap else float(cap)
            ebikes = row.get("num_ebikes_available")
            arrays["ebikes"][index, code] = np.nan if ebikes is None else float(ebikes)
            arrays["bikes_disabled"][index, code] = float(row.get("num_bikes_disabled") or 0)
            arrays["docks_disabled"][index, code] = float(row.get("num_docks_disabled") or 0)
            arrays["renting"][index, code] = float(bool(row.get("is_renting")))
            arrays["installed"][index, code] = float(bool(row.get("is_installed")))
            arrays["returning"][index, code] = float(bool(row.get("is_returning")))
            arrays["keys_available"][index, code] = float(
                bool(row.get("eightd_has_available_keys"))
            )
        if (index + 1) % max(1, int(log_every)) == 0:
            log(f"Failure data: parsed {index + 1:,}/{len(polls):,} polls")
    if corrupt:
        log(f"Failure data: skipped {corrupt:,} corrupt polls, {unmapped:,} unmapped rows")
    return {
        "times": times,
        "arrays": arrays,
        "station_codes": station_codes,
        "corrupt": corrupt,
        "unmapped": unmapped,
    }


def _safe_ratio(num, den):
    result = np.full_like(num, np.nan, dtype=np.float32)
    valid = np.isfinite(num) & np.isfinite(den) & (den > 0)
    result[valid] = (num[valid] / den[valid]).astype(np.float32)
    return result


def _nan_reduce(func, values, axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return func(values, axis=axis)


def _predict_logits_and_apply(booster, frame, feature_names, calibration):
    raw = booster.predict(frame[feature_names])
    raw = np.asarray(raw, dtype=np.float64)
    if calibration and calibration.get("method") == "platt":
        clipped = np.clip(raw, 1e-6, 1 - 1e-6)
        logits = np.log(clipped / (1 - clipped))
        z = calibration.get("slope", 1.0) * logits + calibration.get("intercept", 0.0)
        return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
    return raw


def _topk_metrics(frame, score_column, event_column, topk=(10, 20, 50)):
    if frame.empty:
        return {}
    base_rate = float(frame[event_column].mean())
    result = {}
    for k in topk:
        precision_list, recall_list = [], []
        for _, group in frame.groupby("issue_time"):
            take = min(int(k), len(group))
            if take == 0:
                continue
            top = group.nlargest(take, score_column)
            hits = int(top[event_column].sum())
            precision_list.append(hits / take)
            total_events = int(group[event_column].sum())
            recall_list.append(hits / total_events if total_events else np.nan)
        precision = float(np.mean(precision_list)) if precision_list else 0.0
        recall_values = [value for value in recall_list if not np.isnan(value)]
        recall = float(np.mean(recall_values)) if recall_values else 0.0
        result[f"precision_at_{k}"] = precision
        result[f"recall_at_{k}"] = recall
        result[f"lift_at_{k}"] = precision / base_rate if base_rate > 0 else None
    return result


def _prediction_metrics(frame, score_column, event_column, topk=(10, 20, 50)):
    working = frame[frame["is_working"] & frame["observed"]].copy()
    if working.empty:
        return {"rows": 0}
    values = working[score_column].to_numpy(dtype=np.float64)
    truth = working[event_column].to_numpy(dtype=bool)
    clipped = np.clip(values, 0, 1)
    brier = float(np.mean((clipped - truth.astype(float)) ** 2))
    bins = np.linspace(0, 1, 11)
    ece = 0.0
    for low, high in zip(bins[:-1], bins[1:]):
        mask = (clipped >= low) & (clipped < high if high < 1 else clipped <= 1)
        if mask.any():
            ece += mask.mean() * abs(float(clipped[mask].mean()) - float(truth[mask].mean()))
    return {
        "rows": int(len(working)),
        "event_rate": float(truth.mean()),
        "mean_prediction": float(clipped.mean()),
        "calibration_bias": float(clipped.mean() - truth.mean()),
        "brier": brier,
        "ece": float(ece),
        **_topk_metrics(working, score_column, event_column, topk),
    }


def build_failure_features_at_index(
    index,
    times,
    arrays,
    station_codes,
    metadata,
    neighbors,
    spacing_minutes,
):
    """Build per-station feature rows for one issue index (training or serving)."""
    n_codes = neighbors["n_codes"]
    issue_moment = pd.Timestamp(times[index])

    def history_start_index(window_minutes):
        return int(
            times.searchsorted(issue_moment - pd.Timedelta(minutes=window_minutes), side="left")
        )

    bikes = arrays["bikes"]
    docks = arrays["docks"]
    capacity_raw = arrays["capacity"]
    ebikes = arrays["ebikes"]
    installed = arrays["installed"]
    renting = arrays["renting"]
    returning = arrays["returning"]
    b = bikes[index]
    d = docks[index]
    cap = np.where(
        np.isfinite(capacity_raw[index]) & (capacity_raw[index] > 0),
        capacity_raw[index],
        b + d,
    ).astype(np.float32)
    cap = np.where(np.isfinite(cap) & (cap > 0), cap, np.nan)
    br = _safe_ratio(b, cap)
    dr = _safe_ratio(d, cap)
    eb = ebikes[index]
    ebike_ratio = _safe_ratio(eb, np.maximum(b, 1.0))
    classic_bikes = np.where(np.isfinite(eb) & np.isfinite(b), np.maximum(b - eb, 0), np.nan)
    current = {
        "station_code": np.arange(n_codes, dtype=np.int32),
        "bikes": b.astype(np.float32),
        "docks": d.astype(np.float32),
        "capacity": cap,
        "ebikes": eb.astype(np.float32),
        "bikes_disabled": arrays["bikes_disabled"][index].astype(np.float32),
        "docks_disabled": arrays["docks_disabled"][index].astype(np.float32),
        "bike_ratio": br,
        "dock_ratio": dr,
        "min_bikes_docks": np.fmin(b, d).astype(np.float32),
        "min_ratio": np.fmin(br, dr).astype(np.float32),
        "active_ratio": _safe_ratio(b + d, cap),
        "ebike_ratio": ebike_ratio,
        "classic_bikes": classic_bikes.astype(np.float32),
        "is_renting": renting[index].astype(np.float32),
        "is_returning": returning[index].astype(np.float32),
        "is_installed": installed[index].astype(np.float32),
        "is_empty": (b == 0).astype(np.float32),
        "is_full": (d == 0).astype(np.float32),
        "keys_available": arrays["keys_available"][index].astype(np.float32),
    }
    features = dict(current)
    for window in HISTORY_WINDOWS:
        start = history_start_index(window)
        bikes_slice = bikes[start : index + 1]
        docks_slice = docks[start : index + 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            features[f"bikes_mean_{window}"] = np.nanmean(bikes_slice, axis=0).astype(np.float32)
            features[f"bikes_min_{window}"] = np.nanmin(bikes_slice, axis=0).astype(np.float32)
            features[f"docks_mean_{window}"] = np.nanmean(docks_slice, axis=0).astype(np.float32)
            features[f"docks_min_{window}"] = np.nanmin(docks_slice, axis=0).astype(np.float32)
            empty_slice = np.where(
                np.isfinite(bikes_slice), (bikes_slice == 0).astype(np.float32), np.nan
            )
            full_slice = np.where(
                np.isfinite(docks_slice), (docks_slice == 0).astype(np.float32), np.nan
            )
            features[f"empty_frac_{window}"] = np.nanmean(empty_slice, axis=0).astype(np.float32)
            features[f"full_frac_{window}"] = np.nanmean(full_slice, axis=0).astype(np.float32)
    for window in DELTA_WINDOWS:
        prev = min(history_start_index(window), index)
        features[f"bikes_delta_{window}"] = (b - bikes[prev]).astype(np.float32)
        features[f"docks_delta_{window}"] = (d - docks[prev]).astype(np.float32)

    # Neighbour context (working/operating stations only).
    operating = (installed[index] == 1) & (renting[index] == 1) & np.isfinite(b) & np.isfinite(d)
    br_safe = np.where(np.isfinite(br), br, 0.0)
    dr_safe = np.where(np.isfinite(dr), dr, 0.0)
    empty_now = (b == 0).astype(np.float32)
    for suffix, matrix, counts in (
        ("500", neighbors["a500"], neighbors["counts500"]),
        ("1000", neighbors["a1000"], neighbors["counts1000"]),
    ):
        mean_br = matrix.dot(br_safe) / np.maximum(counts, 1)
        mean_br = np.where(counts > 0, mean_br, np.nan)
        features[f"neighbor_{suffix}_mean_bike_ratio"] = mean_br.astype(np.float32)
        if suffix == "500":
            mean_dr = matrix.dot(dr_safe) / np.maximum(counts, 1)
            mean_dr = np.where(counts > 0, mean_dr, np.nan)
            empty_frac = matrix.dot(empty_now) / np.maximum(counts, 1)
            empty_frac = np.where(counts > 0, empty_frac, np.nan)
            features["neighbor_500_mean_dock_ratio"] = mean_dr.astype(np.float32)
            features["neighbor_500_empty_frac"] = empty_frac.astype(np.float32)
        else:
            empty_frac = matrix.dot(empty_now) / np.maximum(counts, 1)
            empty_frac = np.where(counts > 0, empty_frac, np.nan)
            features["neighbor_1000_empty_frac"] = empty_frac.astype(np.float32)

    city_mask = operating & np.isfinite(br) & np.isfinite(dr)
    city_count = max(int(city_mask.sum()), 1)
    features["city_mean_bike_ratio"] = np.full(
        n_codes,
        float(np.nanmean(np.where(city_mask, br, np.nan))) if city_count else np.nan,
        dtype=np.float32,
    )
    features["city_empty_frac"] = np.full(
        n_codes,
        float(np.nanmean(np.where(city_mask, (b == 0).astype(float), np.nan)))
        if city_count
        else np.nan,
        dtype=np.float32,
    )
    features["city_full_frac"] = np.full(
        n_codes,
        float(np.nanmean(np.where(city_mask, (d == 0).astype(float), np.nan)))
        if city_count
        else np.nan,
        dtype=np.float32,
    )
    prev30 = min(history_start_index(30), index)
    prev_br_mask = operating & np.isfinite(
        _safe_ratio(
            bikes[prev30],
            np.where(
                np.isfinite(capacity_raw[prev30]) & (capacity_raw[prev30] > 0),
                capacity_raw[prev30],
                bikes[prev30] + docks[prev30],
            ),
        )
    )
    current_city = float(np.nanmean(np.where(city_mask, br, np.nan))) if city_mask.any() else np.nan
    prev_ratio_vals = _safe_ratio(
        bikes[prev30],
        np.where(
            np.isfinite(capacity_raw[prev30]) & (capacity_raw[prev30] > 0),
            capacity_raw[prev30],
            bikes[prev30] + docks[prev30],
        ),
    )
    prev_city = (
        float(np.nanmean(np.where(prev_br_mask, prev_ratio_vals, np.nan)))
        if prev_br_mask.any()
        else np.nan
    )
    features["city_mean_bike_ratio_delta_30"] = np.full(
        n_codes, current_city - prev_city, dtype=np.float32
    )
    frame = pd.DataFrame(features)
    frame["window_start_utc"] = pd.Timestamp(times[index])
    return frame


def _future_label_columns(frame, index, times, arrays, horizon, spacing_minutes, outcome):
    end = int(
        times.searchsorted(
            pd.Timestamp(times[index]) + pd.Timedelta(minutes=int(horizon)), side="right"
        )
    )
    future_installed = arrays["installed"][index + 1 : end]
    future_renting = arrays["renting"][index + 1 : end]
    future_returning = arrays["returning"][index + 1 : end]
    future_bikes = arrays["bikes"][index + 1 : end]
    future_docks = arrays["docks"][index + 1 : end]
    valid = (
        (future_installed == 1)
        & (future_renting == 1)
        & (future_returning == 1)
        & np.isfinite(future_bikes)
        & np.isfinite(future_docks)
    )
    observed = valid.any(axis=0)
    went_empty = ((future_bikes == 0) & valid).any(axis=0)
    went_full = ((future_docks == 0) & valid).any(axis=0)
    current_bikes = arrays["bikes"][index]
    current_docks = arrays["docks"][index]
    if outcome == "new_empty":
        event = observed & (current_bikes > 0) & went_empty
    elif outcome == "new_full":
        event = observed & (current_docks > 0) & went_full
    else:
        event = observed & (current_bikes > 0) & (current_docks > 0) & (went_empty | went_full)
    return observed, event, went_empty, went_full


def build_failure_dataset(
    data_dir,
    metadata,
    start,
    end,
    issue_step_minutes=15,
    horizons=FAILURE_HORIZONS,
    duration_minutes=DURATION_MINUTES,
    weather_cache=None,
    log_every=200,
    max_polls=None,
):
    station_codes = _parse_station_codes(metadata)
    matrices = load_snapshot_matrices(data_dir, station_codes, start, end, max_polls=max_polls)
    times = matrices["times"]
    arrays = matrices["arrays"]
    if len(times) < 3:
        raise ValueError("Need at least three snapshots to build failure dataset")
    spacing_minutes = float(np.median(np.diff(times.asi8)) / 1e9 / 60.0)
    if not np.isfinite(spacing_minutes) or spacing_minutes <= 0:
        spacing_minutes = 1.0
    earliest_last_issue = times[-1] - pd.Timedelta(minutes=max(max(horizons), duration_minutes))
    issue_indices = []
    last_time = None
    for idx, stamp in enumerate(times):
        if stamp > earliest_last_issue:
            break
        if last_time is None or (stamp - last_time).total_seconds() >= issue_step_minutes * 60:
            issue_indices.append(idx)
            last_time = stamp
    neighbors = _neighbor_structures(metadata, station_codes)
    log(
        f"Failure features: {len(times):,} polls, spacing {spacing_minutes:.1f} min, "
        f"{len(issue_indices):,} issue times, {neighbors['n_codes']:,} station codes"
    )
    frames = []
    for number, index in enumerate(issue_indices, 1):
        frame = build_failure_features_at_index(
            index, times, arrays, station_codes, metadata, neighbors, spacing_minutes
        )
        frame["issue_time"] = pd.Timestamp(times[index])
        for horizon in horizons:
            for outcome in FAILURE_OUTCOMES:
                observed, event, _, _ = _future_label_columns(
                    frame, index, times, arrays, horizon, spacing_minutes, outcome
                )
                if outcome == "new_any":
                    frame[f"new_any_{horizon}"] = event
                    frame[f"observed_{horizon}"] = observed
                elif outcome == "new_empty":
                    frame[f"new_empty_{horizon}"] = event
                    if f"observed_{horizon}" not in frame:
                        frame[f"observed_{horizon}"] = observed
                elif outcome == "new_full":
                    frame[f"new_full_{horizon}"] = event
                    if f"observed_{horizon}" not in frame:
                        frame[f"observed_{horizon}"] = observed
        # Duration severity: failed minutes in the next 4h.
        d_end = int(
            times.searchsorted(
                pd.Timestamp(times[index]) + pd.Timedelta(minutes=int(duration_minutes)),
                side="right",
            )
        )
        f_bikes = arrays["bikes"][index + 1 : d_end]
        f_docks = arrays["docks"][index + 1 : d_end]
        f_valid = (
            (arrays["installed"][index + 1 : d_end] == 1)
            & (arrays["renting"][index + 1 : d_end] == 1)
            & (arrays["returning"][index + 1 : d_end] == 1)
            & np.isfinite(f_bikes)
            & np.isfinite(f_docks)
        )
        failed = f_valid & ((f_bikes == 0) | (f_docks == 0))
        frame["outage_minutes_4h"] = (failed.sum(axis=0) * spacing_minutes).astype(np.float32)
        frame["observed_duration"] = f_valid.any(axis=0)
        frames.append(frame)
        if number % max(1, int(log_every)) == 0:
            log(f"Failure features: built {number:,}/{len(issue_indices):,} issue times")
    dataset = pd.concat(frames, ignore_index=True)
    add_calendar(dataset)
    add_holidays(dataset)
    dataset["station_code"] = dataset["station_code"].astype("int32")
    if weather_cache is not None and Path(weather_cache).exists() and len(dataset):
        try:
            weather = load_weather(
                str(dataset.issue_time.min().date()),
                str((dataset.issue_time.max() + pd.Timedelta(days=1)).date()),
                Path(weather_cache),
            )
            dataset = add_weather_features(dataset, weather)
        except Exception as error:
            log(f"Failure features: weather join skipped ({error})")
            for name in WEATHER_FEATURES:
                dataset[name] = np.nan
    else:
        for name in WEATHER_FEATURES:
            dataset[name] = np.nan
    dataset["is_empty"] = dataset["is_empty"].astype("float32")
    dataset["is_full"] = dataset["is_full"].astype("float32")
    dataset["is_working"] = ((dataset["bikes"] > 0) & (dataset["docks"] > 0)).astype("int8")
    dataset["boundary_closeness"] = 1.0 - dataset["min_ratio"].fillna(0.5)
    total = dataset["docks"] + dataset["bikes"]
    dataset["current_imbalance"] = (
        (dataset["bikes"] - dataset["docks"]).abs() / total.replace(0, np.nan)
    ).fillna(0.0)
    log(
        f"Failure features: dataset {len(dataset):,} rows, "
        f"{dataset.issue_time.nunique():,} issue times, "
        f"{int(dataset.is_working.sum()):,} working rows"
    )
    return dataset


def _platt_fit(predictions, truth):
    predictions = np.asarray(predictions, dtype=np.float64)
    truth = np.asarray(truth, dtype=int)
    if truth.min() == truth.max():
        return {"method": "platt", "slope": 1.0, "intercept": 0.0}
    logits = np.log(
        np.clip(predictions, 1e-6, 1 - 1e-6) / (1 - np.clip(predictions, 1e-6, 1 - 1e-6))
    )
    model = LogisticRegression(C=1.0, max_iter=1000)
    model.fit(logits.reshape(-1, 1), truth)
    return {
        "method": "platt",
        "slope": float(model.coef_.ravel()[0]),
        "intercept": float(model.intercept_.ravel()[0]),
    }


def _split_issue_times(dataset, train_fraction=0.7, val_fraction=0.15):
    unique_times = np.sort(dataset["issue_time"].unique())
    if len(unique_times) < 3:
        raise ValueError("Need at least three issue times for train/val/test")
    n = len(unique_times)
    train_end = max(1, int(n * train_fraction))
    val_end = min(n - 1, max(train_end + 1, int(n * (train_fraction + val_fraction))))
    return unique_times[train_end - 1], unique_times[val_end - 1]


def evaluate_failure_scores(frame, horizon, score_columns):
    working = frame[frame["is_working"] == 1].copy()
    observed_col = f"observed_{horizon}"
    working = working[working[observed_col] == 1].copy()
    results = {}
    for name, column in score_columns.items():
        results[name] = _prediction_metrics(
            working.assign(observed=True).rename(columns={column: "score_value"}),
            "score_value",
            f"new_any_{horizon}",
            topk=(10, 20, 50),
        )
        results[name]["event_column"] = f"new_any_{horizon}"
    return results


def train_failure_models(
    dataset_path_or_frame,
    models_dir,
    version="v8",
    base_flow_version="v5",
    horizons=FAILURE_HORIZONS,
    outcomes=FAILURE_OUTCOMES,
    train_fraction=0.85,
    val_fraction=0.14,
    trees=150,
    num_leaves=15,
    min_child_samples=100,
    seed=42,
):
    models_dir = Path(models_dir)
    version_dir = models_dir / version
    version_dir.mkdir(parents=True, exist_ok=True)
    if base_flow_version:
        base_dir = models_dir / base_flow_version
        if base_dir.exists() and base_dir.resolve() != version_dir.resolve():
            for path in base_dir.iterdir():
                if path.is_file() and not path.name.startswith("failure"):
                    target = version_dir / path.name
                    if not target.exists():
                        shutil.copy2(path, target)
            metadata_path = version_dir / "metadata.json"
            if metadata_path.exists():
                base_metadata = json.loads(metadata_path.read_text())
                base_metadata["version"] = version
                base_metadata["base_flow_version"] = base_flow_version
                base_metadata["failure_package"] = True
                metadata_path.write_text(json.dumps(base_metadata, indent=2) + "\n")
    if isinstance(dataset_path_or_frame, (str, Path)):
        dataset = pd.read_parquet(dataset_path_or_frame)
    else:
        dataset = dataset_path_or_frame.copy()
    if len(dataset) == 0:
        raise ValueError("Empty failure dataset")
    feature_columns = [name for name in failure_feature_columns() if name in dataset.columns]
    missing = [name for name in failure_feature_columns() if name not in dataset.columns]
    if missing:
        for name in missing:
            dataset[name] = np.nan
    feature_columns = failure_feature_columns()
    train_end, val_end = _split_issue_times(dataset, train_fraction, val_fraction)
    dataset = dataset.sort_values(["issue_time", "station_code"]).reset_index(drop=True)
    log(
        f"Failure training: {len(dataset):,} rows, features {len(feature_columns)}, "
        f"train<={train_end}, val<={val_end}"
    )
    models_meta = {}
    metrics = {
        "generated_at": utc_now(),
        "version": version,
        "features": feature_columns,
        "train_end": str(train_end),
        "val_end": str(val_end),
        "horizons": {},
    }
    for horizon in horizons:
        observed_col = f"observed_{horizon}"
        working = dataset[(dataset["is_working"] == 1) & (dataset[observed_col] == 1)].copy()
        train = working[working["issue_time"] <= train_end]
        val = working[(working["issue_time"] > train_end) & (working["issue_time"] <= val_end)]
        test = working[working["issue_time"] > val_end]
        if len(train) == 0 or len(val) == 0 or len(test) == 0:
            raise ValueError(f"Failure split has empty partition for horizon {horizon}")
        horizon_meta = {}
        for outcome in outcomes:
            label_col = f"{outcome}_{horizon}"
            y_train = train[label_col].astype(int)
            y_val = val[label_col].astype(int)
            positives = int(y_train.sum())
            negatives = len(y_train) - positives
            if positives == 0:
                raise ValueError(f"No positives for {horizon}m {outcome} in training data")
            scale_pos_weight = min(negatives / positives, 100.0)
            params = {
                "objective": "binary",
                "metric": ["binary_logloss", "auc"],
                "boosting_type": "gbdt",
                "learning_rate": 0.05,
                "num_leaves": int(num_leaves),
                "min_child_samples": int(min_child_samples),
                "subsample": 0.9,
                "subsample_freq": 1,
                "colsample_bytree": 0.8,
                "reg_lambda": 1.0,
                "scale_pos_weight": scale_pos_weight,
                "seed": int(seed),
                "n_jobs": 4,
                "verbose": -1,
            }
            dtrain = lgb.Dataset(
                train[feature_columns],
                label=y_train,
                free_raw_data=False,
            )
            booster = lgb.train(
                params,
                dtrain,
                num_boost_round=int(trees),
                callbacks=[lgb.log_evaluation(0)],
            )
            val_pred = booster.predict(val[feature_columns])
            calibration = _platt_fit(val_pred, y_val)
            model_name = f"failure_{horizon}min_{outcome}.txt"
            booster.save_model(str(version_dir / model_name))
            test_pred_raw = booster.predict(test[feature_columns])
            test_pred = _predict_logits_and_apply(booster, test, feature_columns, calibration)
            # Baselines on the same working test rows.
            score_frame = test.assign(
                model=test_pred,
                boundary_closeness=1.0 - test["min_ratio"].fillna(0.5),
                current_imbalance=test["current_imbalance"],
                observed=True,
            )
            report = {
                "model_file": model_name,
                "best_iteration": int(booster.best_iteration or trees),
                "calibration": calibration,
                "event_rate": float(test[label_col].mean()),
                "metrics": {},
                "baselines": {},
            }
            for name, column in (
                ("model", "model"),
                ("boundary", "boundary_closeness"),
                ("imbalance", "current_imbalance"),
            ):
                computed = _prediction_metrics(
                    score_frame.assign(score_value=score_frame[column]),
                    "score_value",
                    label_col,
                    topk=(10, 20, 50),
                )
                if name == "model":
                    report["metrics"]["model"] = computed
                else:
                    report["baselines"][name] = computed
            report["raw_test_predictions"] = {
                "rows": int(len(test)),
                "mae": float(np.mean(np.abs(test_pred_raw - test[label_col]))),
                "calibration_rows": int(len(val)),
            }
            horizon_meta[outcome] = report
            log(
                f"Failure {horizon}m {outcome}: best_iter {booster.best_iteration} "
                f"P@20 model {report['metrics']['model'].get('precision_at_20', 0):.3f} "
                f"boundary {report['baselines']['boundary'].get('precision_at_20', 0):.3f} "
                f"imbalance {report['baselines']['imbalance'].get('precision_at_20', 0):.3f}"
            )
        metrics["horizons"][f"{horizon}min"] = horizon_meta
        models_meta[f"{horizon}min"] = horizon_meta
    # Duration severity model (working stations with observed 4h future).
    duration_data = dataset[
        (dataset["is_working"] == 1)
        & (dataset["observed_duration"] == True)  # noqa: E712
        & (dataset["outage_minutes_4h"].notna())
    ].copy()
    if len(duration_data) > 50:
        train_d = duration_data[duration_data["issue_time"] <= train_end]
        val_d = duration_data[
            (duration_data["issue_time"] > train_end) & (duration_data["issue_time"] <= val_end)
        ]
        test_d = duration_data[duration_data["issue_time"] > val_end]
        if len(train_d) and len(val_d) and len(test_d):
            params_d = {
                "objective": "regression_l1",
                "metric": "l1",
                "learning_rate": 0.05,
                "num_leaves": int(num_leaves),
                "min_child_samples": int(min_child_samples),
                "subsample": 0.9,
                "subsample_freq": 1,
                "colsample_bytree": 0.8,
                "seed": int(seed),
                "n_jobs": 4,
                "verbose": -1,
            }
            dtrain = lgb.Dataset(
                train_d[feature_columns],
                label=train_d["outage_minutes_4h"],
            )
            duration_booster = lgb.train(
                params_d,
                dtrain,
                num_boost_round=int(trees),
                callbacks=[lgb.log_evaluation(0)],
            )
            duration_booster.save_model(str(version_dir / "failure_duration_4h.txt"))
            pred_d = np.clip(duration_booster.predict(test_d[feature_columns]), 0, 240)
            metrics["duration_4h"] = {
                "model_file": "failure_duration_4h.txt",
                "mae": float(np.mean(np.abs(pred_d - test_d["outage_minutes_4h"]))),
                "bias": float(np.mean(pred_d - test_d["outage_minutes_4h"])),
                "rows": int(len(test_d)),
            }
    metadata = {
        "version": version,
        "base_flow_version": base_flow_version,
        "generated_at": utc_now(),
        "features": feature_columns,
        "horizons": list(horizons),
        "outcomes": list(outcomes),
        "duration_model": metrics.get("duration_4h"),
        "models": models_meta,
        "params": {
            "trees": trees,
            "num_leaves": num_leaves,
            "min_child_samples": min_child_samples,
            "seed": seed,
            "train_fraction": train_fraction,
            "val_fraction": val_fraction,
            "train_end": str(train_end),
            "val_end": str(val_end),
        },
    }
    (version_dir / "failure_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str) + "\n"
    )
    (version_dir / "failure_metrics.json").write_text(
        json.dumps(metrics, indent=2, default=str) + "\n"
    )
    log(f"Failure models written to {version_dir / 'failure_metadata.json'}")
    return metadata


def load_failure_bundle(models_dir):
    models_dir = Path(models_dir)
    metadata_path = models_dir / "failure_metadata.json"
    if not metadata_path.exists():
        return None
    metadata = json.loads(metadata_path.read_text())
    bundle = {"metadata": metadata, "models": {}, "duration": None}
    for horizon_key, outcomes in metadata.get("models", {}).items():
        for outcome, entry in outcomes.items():
            path = models_dir / entry["model_file"]
            if not path.exists():
                raise FileNotFoundError(path)
            bundle["models"][(horizon_key, outcome)] = {
                "booster": lgb.Booster(model_file=str(path)),
                "calibration": entry.get("calibration"),
            }
    duration = metadata.get("duration_model") or {}
    if duration.get("model_file"):
        path = models_dir / duration["model_file"]
        if path.exists():
            bundle["duration"] = lgb.Booster(model_file=str(path))
    return bundle


def predict_failure_frame(frame, bundle, horizon):
    feature_columns = bundle["metadata"]["features"]
    predictions = {}
    for outcome in FAILURE_OUTCOMES:
        key = (f"{horizon}min", outcome)
        entry = bundle["models"].get(key)
        if entry is None:
            continue
        values = entry["booster"].predict(frame[feature_columns])
        if entry.get("calibration", {}).get("method") == "platt":
            clipped = np.clip(values, 1e-6, 1 - 1e-6)
            logits = np.log(clipped / (1 - clipped))
            z = entry["calibration"].get("slope", 1.0) * logits + entry["calibration"].get(
                "intercept", 0.0
            )
            values = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
        predictions[outcome] = np.asarray(values, dtype=np.float64)
    if bundle.get("duration") is not None:
        duration = bundle["duration"].predict(frame[feature_columns])
        predictions["outage_minutes_4h"] = np.clip(duration, 0, 240)
    return predictions


def recent_serving_frame(data_dir, metadata, end_time=None, lookback_minutes=125, weather=None):
    """Build failure features for the latest available poll using recent history.

    Weather must match serving's live forecast archive; callers can pass the
    frame already loaded for the flow model to avoid reading it twice.
    """
    data_dir = Path(data_dir)
    station_codes = _parse_station_codes(metadata)
    end_ts = pd.Timestamp(end_time) if end_time is not None else pd.Timestamp.now(tz="UTC")
    end_ts = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")
    start_ts = end_ts - pd.Timedelta(minutes=int(lookback_minutes))
    poll_list = list_polls(data_dir, start_ts, end_ts + pd.Timedelta(minutes=1))
    if not poll_list:
        raise FileNotFoundError("No recent raw snapshots for failure features")
    matrices = load_snapshot_matrices(
        data_dir,
        station_codes,
        start_ts,
        end_ts + pd.Timedelta(minutes=2),
        max_polls=None,
        log_every=1000,
    )
    times = matrices["times"]
    arrays = matrices["arrays"]
    if len(times) == 0:
        raise FileNotFoundError("No recent raw snapshots for failure features")
    target_index = len(times) - 1
    spacing = float(np.median(np.diff(times.asi8)) / 1e9 / 60.0) if len(times) > 1 else 1.0
    neighbors = _neighbor_structures(metadata, station_codes)
    frame = build_failure_features_at_index(
        target_index, times, arrays, station_codes, metadata, neighbors, spacing
    )
    add_calendar(frame)
    add_holidays(frame)
    frame["is_working"] = ((frame["bikes"] > 0) & (frame["docks"] > 0)).astype("int8")
    if weather is None:
        try:
            weather = load_live(data_dir / "weather")
        except Exception as error:
            log(f"Failure serving: live weather unavailable ({error})")
            weather = None
    if weather is not None and len(weather):
        add_weather_features(frame, weather)
    else:
        log("Failure serving: live weather archive missing; weather features will be NaN")
        for name in WEATHER_FEATURES:
            frame[name] = np.nan
    return frame, times[target_index], station_codes


def _summarize_observed_horizon(observed, horizon, working_rows):
    horizon_report = {
        "rows": int(len(observed)),
        "working_rows": int(working_rows),
        "event_rates": {
            "new_empty": float(observed[f"new_empty_{horizon}"].mean()) if len(observed) else 0.0,
            "new_full": float(observed[f"new_full_{horizon}"].mean()) if len(observed) else 0.0,
            "new_any": float(observed[f"new_any_{horizon}"].mean()) if len(observed) else 0.0,
        },
        "model": {},
        "baselines": {},
        "slices": [],
    }
    if len(observed) == 0:
        return horizon_report
    for outcome, label in (
        ("new_empty", f"new_empty_{horizon}"),
        ("new_full", f"new_full_{horizon}"),
        ("new_any", f"new_any_{horizon}"),
    ):
        score = observed.get(f"p_{outcome}", observed["boundary_closeness"])
        horizon_report["model"][outcome] = _prediction_metrics(
            observed.assign(score_value=score),
            "score_value",
            label,
            topk=(10, 20, 50),
        )
    for baseline, column in (
        ("boundary_closeness", "boundary_closeness"),
        ("current_imbalance", "current_imbalance"),
    ):
        horizon_report["baselines"][baseline] = _prediction_metrics(
            observed.assign(score_value=observed[column]),
            "score_value",
            f"new_any_{horizon}",
            topk=(10, 20, 50),
        )
    for day, day_frame in observed.groupby(observed.issue_time.dt.date):
        horizon_report["slices"].append(
            {
                "date": str(day),
                "rows": int(len(day_frame)),
                "model": _prediction_metrics(
                    day_frame.assign(score_value=day_frame["p_new_any"]),
                    "score_value",
                    f"new_any_{horizon}",
                    topk=(20,),
                ),
                "boundary": _prediction_metrics(
                    day_frame.assign(score_value=day_frame["boundary_closeness"]),
                    "score_value",
                    f"new_any_{horizon}",
                    topk=(20,),
                ),
            }
        )
    return horizon_report


def _evaluate_failure_chunked(
    data_dir,
    metadata,
    start,
    end,
    bundle,
    version,
    issue_step_minutes=15,
    horizons=FAILURE_HORIZONS,
    weather_cache=None,
    out_path=None,
    max_polls=None,
    chunk_days=1,
    lookback_minutes=125,
):
    """Evaluate one calendar chunk at a time with warmup for history windows.

    This keeps memory bounded on the 3GB VPS where multi-week raw snapshots do
    not fit in one dense matrix.
    """
    start_ts = pd.Timestamp(start)
    start_ts = (
        start_ts.tz_localize("UTC") if start_ts.tzinfo is None else start_ts.tz_convert("UTC")
    )
    end_ts = pd.Timestamp(end)
    end_ts = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")
    report = {
        "generated_at": utc_now(),
        "version": version,
        "start": str(start),
        "end": str(end),
        "issue_times": 0,
        "horizons": {},
    }
    working_rows = {f"{horizon}min": 0 for horizon in horizons}
    chunk_rows = {f"{horizon}min": 0 for horizon in horizons}
    issue_times = set()
    with tempfile.TemporaryDirectory(prefix="bikeflow_failure_eval_") as temp_dir:
        temp_path = Path(temp_dir)
        reduced_files = {f"{horizon}min": [] for horizon in horizons}
        cursor = start_ts
        while cursor < end_ts:
            chunk_end = min(cursor + pd.Timedelta(days=int(chunk_days)), end_ts)
            load_start = cursor - pd.Timedelta(minutes=int(lookback_minutes))
            load_end = chunk_end + pd.Timedelta(minutes=int(max(horizons)))
            log(
                f"Failure eval chunk: {cursor.isoformat()}..{chunk_end.isoformat()} "
                f"(load {load_start.isoformat()}..{load_end.isoformat()})"
            )
            try:
                dataset = build_failure_dataset(
                    data_dir,
                    metadata,
                    load_start,
                    load_end,
                    issue_step_minutes=issue_step_minutes,
                    horizons=horizons,
                    duration_minutes=max(horizons),
                    weather_cache=weather_cache,
                    max_polls=max_polls,
                )
            except FileNotFoundError as error:
                log(f"Failure eval chunk skipped: {error}")
                cursor = chunk_end
                continue
            mask = (dataset["issue_time"] >= cursor) & (dataset["issue_time"] < chunk_end)
            dataset = dataset[mask].copy()
            if dataset.empty:
                log(f"Failure eval chunk empty after filtering: {cursor.date()}")
                cursor = chunk_end
                continue
            issue_times.update(dataset["issue_time"].unique())
            for horizon in horizons:
                key = f"{horizon}min"
                predictions = predict_failure_frame(dataset, bundle, horizon)
                scored = dataset.copy()
                for outcome, values in predictions.items():
                    scored[f"p_{outcome}"] = values
                working = scored[scored["is_working"] == 1].copy()
                observed = working[working[f"observed_{horizon}"] == 1].copy()
                working_rows[key] += int(len(working))
                if len(observed):
                    observed["observed"] = True
                    observed["boundary_closeness"] = 1.0 - observed["min_ratio"].fillna(0.5)
                    reduced = pd.DataFrame(
                        {
                            "issue_time": observed["issue_time"].to_numpy(),
                            "is_working": np.ones(len(observed), dtype=np.int8),
                            "observed": np.ones(len(observed), dtype=bool),
                            f"new_empty_{horizon}": observed[f"new_empty_{horizon}"]
                            .astype(bool)
                            .to_numpy(),
                            f"new_full_{horizon}": observed[f"new_full_{horizon}"]
                            .astype(bool)
                            .to_numpy(),
                            f"new_any_{horizon}": observed[f"new_any_{horizon}"]
                            .astype(bool)
                            .to_numpy(),
                            "p_new_empty": observed["p_new_empty"].astype(np.float32).to_numpy(),
                            "p_new_full": observed["p_new_full"].astype(np.float32).to_numpy(),
                            "p_new_any": observed["p_new_any"].astype(np.float32).to_numpy(),
                            "boundary_closeness": observed["boundary_closeness"]
                            .astype(np.float32)
                            .to_numpy(),
                            "current_imbalance": observed["current_imbalance"]
                            .astype(np.float32)
                            .to_numpy(),
                        }
                    )
                    path = temp_path / f"{key}_{cursor.date().isoformat()}.parquet"
                    reduced.to_parquet(path, index=False)
                    reduced_files[key].append(path)
                    chunk_rows[key] += int(len(observed))
                log(
                    f"Failure eval chunk done: {cursor.date()} {key} rows={len(dataset):,} "
                    f"working={len(working):,} observed={len(observed):,}"
                )
            cursor = chunk_end
        report["issue_times"] = len(issue_times)
        for horizon in horizons:
            key = f"{horizon}min"
            if reduced_files[key]:
                observed = pd.concat(
                    [pd.read_parquet(path) for path in reduced_files[key]], ignore_index=True
                )
            else:
                observed = pd.DataFrame()
            report["horizons"][key] = _summarize_observed_horizon(
                observed, horizon, working_rows[key]
            )
            log(
                f"Failure eval summary: {key} rows={chunk_rows[key]:,} "
                f"slices={len(report['horizons'][key]['slices'])}"
            )
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    log(f"Failure evaluation written for {version}: {report['issue_times']} issue times")
    return report


def evaluate_failure_on_range(
    data_dir,
    metadata,
    start,
    end,
    models_dir,
    version,
    issue_step_minutes=15,
    horizons=FAILURE_HORIZONS,
    weather_cache=None,
    out_path=None,
    max_polls=None,
    chunk_days=None,
    lookback_minutes=125,
):
    bundle = load_failure_bundle(Path(models_dir) / version)
    if bundle is None:
        raise FileNotFoundError(f"No failure model bundle in {Path(models_dir) / version}")
    if chunk_days is not None:
        return _evaluate_failure_chunked(
            data_dir,
            metadata,
            start,
            end,
            bundle,
            version,
            issue_step_minutes=issue_step_minutes,
            horizons=horizons,
            weather_cache=weather_cache,
            out_path=out_path,
            max_polls=max_polls,
            chunk_days=chunk_days,
            lookback_minutes=lookback_minutes,
        )
    dataset = build_failure_dataset(
        data_dir,
        metadata,
        start,
        end,
        issue_step_minutes=issue_step_minutes,
        horizons=horizons,
        duration_minutes=max(horizons),
        weather_cache=weather_cache,
        max_polls=max_polls,
    )
    report = {
        "generated_at": utc_now(),
        "version": version,
        "start": str(start),
        "end": str(end),
        "issue_times": int(dataset.issue_time.nunique()),
        "horizons": {},
    }
    for horizon in horizons:
        predictions = predict_failure_frame(dataset, bundle, horizon)
        scored = dataset.copy()
        for outcome, values in predictions.items():
            scored[f"p_{outcome}"] = values
        working = scored[scored["is_working"] == 1].copy()
        observed = working[working[f"observed_{horizon}"] == 1].copy()
        if len(observed):
            observed["observed"] = True
        horizon_report = {
            "rows": int(len(observed)),
            "working_rows": int(len(working)),
            "event_rates": {
                "new_empty": float(observed[f"new_empty_{horizon}"].mean())
                if len(observed)
                else 0.0,
                "new_full": float(observed[f"new_full_{horizon}"].mean()) if len(observed) else 0.0,
                "new_any": float(observed[f"new_any_{horizon}"].mean()) if len(observed) else 0.0,
            },
            "model": {},
            "baselines": {},
            "slices": [],
        }
        if len(observed):
            observed["boundary_closeness"] = 1.0 - observed["min_ratio"].fillna(0.5)
            for outcome, label in (
                ("new_empty", f"new_empty_{horizon}"),
                ("new_full", f"new_full_{horizon}"),
                ("new_any", f"new_any_{horizon}"),
            ):
                score = observed.get(f"p_{outcome}", observed["boundary_closeness"])
                horizon_report["model"][outcome] = _prediction_metrics(
                    observed.assign(score_value=score),
                    "score_value",
                    label,
                    topk=(10, 20, 50),
                )
            for baseline, column in (
                ("boundary_closeness", "boundary_closeness"),
                ("current_imbalance", "current_imbalance"),
            ):
                horizon_report["baselines"][baseline] = _prediction_metrics(
                    observed.assign(score_value=observed[column]),
                    "score_value",
                    f"new_any_{horizon}",
                    topk=(10, 20, 50),
                )
            for day, day_frame in observed.groupby(observed.issue_time.dt.date):
                day_metrics = {
                    "date": str(day),
                    "rows": int(len(day_frame)),
                    "model": _prediction_metrics(
                        day_frame.assign(score_value=day_frame["p_new_any"]),
                        "score_value",
                        f"new_any_{horizon}",
                        topk=(20,),
                    ),
                    "boundary": _prediction_metrics(
                        day_frame.assign(score_value=day_frame["boundary_closeness"]),
                        "score_value",
                        f"new_any_{horizon}",
                        topk=(20,),
                    ),
                }
                horizon_report["slices"].append(day_metrics)
        report["horizons"][f"{horizon}min"] = horizon_report
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    log(f"Failure evaluation written for {version}: {report['issue_times']} issue times")
    return report


def failure_gate(
    report,
    min_top20_precision=0.40,
    min_improvement_pp=5.0,
    max_calibration_bias=0.03,
    min_eval_days=14,
):
    checks = {}
    slices = report.get("horizons", {})
    for horizon_key, horizon_report in slices.items():
        model_new = horizon_report.get("model", {}).get("new_any", {})
        boundary = horizon_report.get("baselines", {}).get("boundary_closeness", {})
        model_p20 = model_new.get("precision_at_20")
        base_p20 = boundary.get("precision_at_20")
        improvement_pp = (
            (model_p20 - base_p20) * 100 if model_p20 is not None and base_p20 is not None else None
        )
        bias = abs(model_new.get("calibration_bias", 0.0))
        day_count = len(horizon_report.get("slices", []))
        checks[horizon_key] = {
            "precision_at_20": model_p20,
            "boundary_precision_at_20": base_p20,
            "improvement_pp": improvement_pp,
            "calibration_bias": model_new.get("calibration_bias"),
            "eval_days": day_count,
            "beats_boundary": improvement_pp is not None and improvement_pp >= min_improvement_pp,
            "meets_precision_bar": model_p20 is not None and model_p20 >= min_top20_precision,
            "calibration_ok": bias <= max_calibration_bias,
            "enough_days": day_count >= min_eval_days,
        }
    horizons_complete = all(key in checks for key in ("30min", "60min"))
    accepted = (
        bool(checks)
        and horizons_complete
        and all(
            item["beats_boundary"]
            and item["meets_precision_bar"]
            and item["calibration_ok"]
            and item["enough_days"]
            for item in checks.values()
        )
    )
    result = {
        "generated_at": utc_now(),
        "accepted": bool(accepted),
        "horizons_complete": horizons_complete,
        "criteria": {
            "min_top20_precision": min_top20_precision,
            "min_improvement_pp": min_improvement_pp,
            "max_calibration_bias": max_calibration_bias,
            "min_eval_days": min_eval_days,
        },
        "checks": checks,
    }
    log(f"Failure gate {report.get('version')}: {'ACCEPTED' if accepted else 'REJECTED'} {checks}")
    return result
