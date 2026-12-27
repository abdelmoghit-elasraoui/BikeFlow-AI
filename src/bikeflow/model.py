"""Sprint 1: pooled LightGBM flow models, model-vs-baseline comparison, artifacts.

Local-only. Reads the Session 2 Parquet targets, trains arrivals/departures
models for the 30 and 60 minute horizons, and writes versioned artifacts under
data/models/<version>/ (gitignored).

Leakage rules:
- Chronological split only: train < VAL_START, validation < TEST_START,
  untouched test from TEST_START. TEST_START matches baseline v0 (final 14 days).
- No lag features: only ~5 days of archived snapshots existed when v1 was
  trained, so a lag would be a train-only artifact serving could not
  reproduce. They return once the raw archive is long enough.
- Preprocessing (station category mapping) is fit on training rows only.
"""

import hashlib
import json
from datetime import timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import add_calendar
from .features import build as features_build
from .features import feature_columns as features_columns
from .gbfs import utc_now
from .progress import log
from .session2 import train_key_means

HORIZONS = (30, 60)
FLOWS = ("departures", "arrivals")
VAL_DAYS = 14
TEST_DAYS = 14
PROGRESS_EVERY = 1_000_000


def _iteration_logger(stage, every=50):
    """LightGBM callback that reports progress in the project log format."""

    def callback(env):
        iteration = env.iteration + 1
        if iteration == 1 or iteration % every == 0:
            detail = ""
            results = getattr(env, "evaluation_result_list", None)
            if results:
                try:
                    detail = " | " + ", ".join(
                        f"{item[1]}={item[2]:.4f}" for item in results if len(item) >= 3
                    )
                except (TypeError, ValueError, IndexError):
                    detail = ""
            log(f"{stage}: iteration {iteration}{detail}")

    return callback


def load_targets(out_dir, horizon):
    path = Path(out_dir) / f"targets_{horizon}min"
    frame = pd.read_parquet(
        path, columns=["station_id", "window_start_utc", "departures", "arrivals"]
    )
    frame["station_id"] = frame.station_id.astype("string")
    # No sort: the split is chronological by mask, every aggregation is
    # order-independent, and Parquet read order is already deterministic. At
    # 13 months a station-string sort copies ~40M rows for no benefit.
    return frame.reset_index(drop=True)


def add_features(frame):
    """Calendar columns; kept as a wrapper so older callers keep working."""
    return add_calendar(frame)


def feature_columns(include_weather=False):
    """Column list for the original calendar-only models and the weather build."""
    groups = ["calendar", "weather"] if include_weather else ["calendar"]
    return features_columns(groups)


def encode_stations(train, others):
    """Fit station categorical codes on train rows only."""
    categories = pd.Index(sorted(train.station_id.unique()))
    mapping = {station: i for i, station in enumerate(categories)}
    unknown = len(mapping)
    for frame in [train, *others]:
        frame["station_code"] = frame.station_id.map(mapping).fillna(unknown).astype("int32")
    return mapping, unknown


def utc_naive(values):
    """Naive UTC numpy datetimes; tz-aware Series.to_numpy() returns objects."""
    index = pd.DatetimeIndex(values)
    if index.tz is not None:
        index = index.tz_convert("UTC").tz_localize(None)
    return index.to_numpy()


def per_row_key_offset(frame, horizon, cutoff, flow, statistic="mean"):
    """(station, weekday, slot) offset from rows before cutoff, as a flat array.

    Integer key arithmetic instead of a MultiIndex: a 40M-row tuple index
    costs gigabytes, while ``station_code * 336 + weekday * 48 + slot`` fits a
    lookup table in a few megabytes. The offset is what the trees fit a
    correction to, so they do not spend their leaves re-deriving a level they
    can be handed directly.

    ``statistic="median"`` is the L1-optimal constant per key. Computing it
    costs one lexsort over the training rows (~20s per flow) and returns the
    lower median, which is what MAE scores.
    """
    stations = int(frame.station_code.max()) + 2  # +1 unseen code, +1 inclusive
    width = stations * 7 * 48
    slot = (
        frame.minute_slot.to_numpy(np.int64) // 30
        if horizon == 30
        else frame.hour.to_numpy(np.int64)
    )
    key = frame.station_code.to_numpy(np.int64) * 336 + frame.weekday.to_numpy(np.int64) * 48 + slot
    mask = utc_naive(frame.window_start_utc) < pd.Timestamp(cutoff).to_datetime64()
    values = frame[flow].to_numpy(np.float64)
    if statistic == "mean":
        totals = np.bincount(key[mask], weights=values[mask], minlength=width)
        counts = np.bincount(key[mask], minlength=width).astype(np.float64)
        overall = float(values[mask].mean())
        table = np.divide(totals, counts, out=np.full(width, overall), where=counts > 0)
    elif statistic == "median":
        keys = key[mask]
        targets = values[mask]
        order = np.lexsort((targets, keys))
        sorted_keys = keys[order]
        sorted_values = targets[order]
        unique, starts, counts = np.unique(sorted_keys, return_index=True, return_counts=True)
        table = np.full(width, float(np.median(targets)), dtype=np.float64)
        table[unique] = sorted_values[starts + (counts - 1) // 2]
        del order, sorted_keys, sorted_values
    else:
        raise ValueError(f"Unknown offset statistic {statistic!r}")
    base = table[key]
    return base.astype(np.float32), table.astype(np.float32)


def per_row_key_mean(frame, horizon, cutoff, flow):
    """Mean offset, kept for the diagnostics and for older callers."""
    return per_row_key_offset(frame, horizon, cutoff, flow, statistic="mean")


def fit_shrinkage(base, residual, truth, step=0.05, maximum=1.5):
    """Weight on the correction that minimises validation MAE.

    Zero is the offset table alone and one is the unmodified model, so the
    result can only match or beat both on the rows it was fitted on.
    """
    best_lambda, best_mae = 1.0, float("inf")
    for weight in np.arange(0.0, maximum + step / 2, step):
        score = float(np.abs(base + weight * residual - truth).mean())
        if score < best_mae:
            best_lambda, best_mae = float(weight), score
    return best_lambda


def fit_shrinkage_bins(base, residual, truth, groups, global_weight, min_rows=250):
    """Per-bin shrinkage weights with a minimum row count and fallback.

    Each bin gets its own grid search on validation rows; sparse bins keep the
    global weight so a handful of rows cannot overfit the calibration.
    """
    groups = np.asarray(groups)
    weights = {}
    for key in np.unique(groups):
        mask = groups == key
        if int(mask.sum()) < min_rows:
            weights[str(key)] = float(global_weight)
        else:
            weights[str(key)] = fit_shrinkage(base[mask], residual[mask], truth[mask])
    return weights


def calibration_weight(entry, hours=None, base=None):
    """Resolve the validation-fitted shrinkage weight for one or more rows.

    ``entry`` is the value stored in metadata['calibration'][horizon][flow]:
    either a float (global) or a dict with mode hour/busy. Returns a scalar or
    an array matching ``hours``/``base``.
    """
    if not isinstance(entry, dict):
        value = 1.0 if entry is None else float(entry)
        return value
    mode = entry.get("mode", "global")
    global_weight = float(entry.get("global", 1.0))
    if mode == "hour":
        bins = entry.get("bins", {})
        if hours is None:
            return global_weight
        keys = np.asarray(hours).astype(str)
        values = np.array([float(bins.get(k, global_weight)) for k in np.unique(keys)])
        lookup = dict(zip(np.unique(keys), values))
        return np.array([lookup[k] for k in keys], dtype=np.float64)
    if mode == "busy":
        thresholds = entry.get("thresholds", [])
        bins = entry.get("bins", {})
        if base is None:
            return global_weight
        values = np.asarray(base, dtype=np.float64)
        bucket = np.digitize(values, thresholds)
        return np.array(
            [float(bins.get(str(int(b)), global_weight)) for b in bucket],
            dtype=np.float64,
        )
    return global_weight


def fit_busy_thresholds(base_train, quantiles=(0.25, 0.5, 0.75)):
    return [float(np.quantile(base_train, q)) for q in quantiles]


def train_one(
    horizon, flow, frame, val_start, test_start, params, base, features, early_stopping=50
):
    """Fit one pooled model on the residual around the per-key mean.

    The 13-month build holds ~38M rows; three full-frame copies (train, val,
    test) plus LightGBM's own conversion do not fit in 8GB of RAM. Targets are
    centred on ``base`` so the model learns corrections (season, holidays)
    rather than reproducing a 715k-key lookup table with 31 leaves per tree.
    """
    val_ts = pd.Timestamp(val_start).to_datetime64()
    test_ts = pd.Timestamp(test_start).to_datetime64()
    windows = utc_naive(frame.window_start_utc)
    train_mask = windows < val_ts
    val_mask = (windows >= val_ts) & (windows < test_ts)
    test_mask = windows >= test_ts
    log(
        f"Model {horizon}min {flow}: train {int(train_mask.sum()):,} | "
        f"val {int(val_mask.sum()):,} | test {int(test_mask.sum()):,}"
    )
    booster = lgb.LGBMRegressor(**params)
    booster.fit(
        frame.loc[train_mask, features],
        frame.loc[train_mask, flow].to_numpy() - base[train_mask],
        eval_set=[
            (
                frame.loc[val_mask, features],
                frame.loc[val_mask, flow].to_numpy() - base[val_mask],
            )
        ],
        eval_metric="l1",
        categorical_feature=["station_code"],
        callbacks=[
            lgb.early_stopping(early_stopping, verbose=False),
            lgb.log_evaluation(0),
            _iteration_logger(f"Model {horizon}min {flow}"),
        ],
    )
    log(f"Model {horizon}min {flow}: best_iteration {booster.best_iteration_}")
    test = frame.loc[test_mask, ["station_id", *features, flow]].copy()
    test["base"] = base[test_mask]
    return booster, test


def baseline_means_for_test(frame, horizon, test_start):
    """Baseline v0 means from the same pre-test history the model trains on.

    Delegates to Session 2's train_key_means so the comparison is
    apples-to-apples: identical rows, identical eligibility arithmetic.
    The targets frame already holds one row per (station, window), so the
    old groupby-sum was a no-op that copied the whole frame; columns are
    passed by name instead.
    """
    spans_frame = (
        frame.groupby("station_id", observed=True)
        .agg(first=("window_start_utc", "min"), last=("window_start_utc", "max"))
        .reset_index()
    )
    span_map = {
        row.station_id: (row.first.date().isoformat(), row.last.date().isoformat())
        for row in spans_frame.itertuples()
    }
    result = {}
    for flow, key in (("departures", "departures"), ("arrivals", "arrivals")):
        result[flow] = train_key_means(
            frame,
            span_map,
            test_start,
            horizon,
            columns=("station_id", "window_start_utc", key),
        )
        log(f"Baseline {horizon}min {flow}: {len(result[flow]):,} keys")
    return result, span_map


def mae(predictions, truth):
    return float(
        np.abs(np.asarray(predictions, dtype="float64") - np.asarray(truth, dtype="float64")).mean()
    )


def fit_poisson_scale(validation_predictions, validation_truth):
    """Validation-only multiplicative correction for the Poisson mean rate.

    The model is trained on the mean-rate objective, but log-link boosting and
    finite validation windows can still leave a small level bias. Fit one
    scalar on the validation rows only so the mean prediction is unbiased;
    never fit this on test rows.
    """
    pred = np.asarray(validation_predictions, dtype=np.float64)
    truth = np.asarray(validation_truth, dtype=np.float64)
    finite = np.isfinite(pred) & np.isfinite(truth)
    pred = pred[finite]
    truth = truth[finite]
    if pred.size == 0:
        return 1.0
    mean_pred = float(pred.mean())
    mean_truth = float(truth.mean())
    if not np.isfinite(mean_pred) or mean_pred <= 0 or not np.isfinite(mean_truth):
        return 1.0
    return float(np.clip(mean_truth / mean_pred, 0.5, 2.0))


def poisson_predict(booster, features_frame, feature_names, base, scale=1.0):
    """Poisson mean prediction: scale times base offset times exp(raw trees).

    LightGBM's Poisson objective works on the log link. We pass the per-key
    offset as ``init_score`` so trees model the multiplicative correction on
    top of the historical level; ``raw_score=True`` returns the tree part, not
    the transformed mean, so the offset is applied explicitly here. ``scale``
    is the validation-fitted level correction.
    """
    raw = booster.predict(features_frame[feature_names], raw_score=True)
    prediction = np.asarray(base, dtype=np.float64) * np.exp(raw)
    return float(scale) * prediction


def train_poisson_model(
    horizon,
    flow,
    frame,
    val_start,
    test_start,
    params,
    feature_names,
    version_dir,
    test,
    truth,
    early_stopping=50,
):
    """Fit the Poisson-mean booster for scoring with validation calibration."""
    val_ts = pd.Timestamp(val_start).to_datetime64()
    test_ts = pd.Timestamp(test_start).to_datetime64()
    windows = utc_naive(frame.window_start_utc)
    train_mask = windows < val_ts
    val_mask = (windows >= val_ts) & (windows < test_ts)
    base_mean, key_means = per_row_key_offset(frame, horizon, val_start, flow, statistic="mean")
    np.save(Path(version_dir) / f"{horizon}min_{flow}_poisson_base.npy", key_means)
    offset = np.log(np.maximum(base_mean, 1e-6))
    train_set = lgb.Dataset(
        frame.loc[train_mask, feature_names],
        label=frame.loc[train_mask, flow].to_numpy(np.float64),
        init_score=offset[train_mask],
        categorical_feature=["station_code"],
        free_raw_data=False,
    )
    val_set = lgb.Dataset(
        frame.loc[val_mask, feature_names],
        label=frame.loc[val_mask, flow].to_numpy(np.float64),
        init_score=offset[val_mask],
        categorical_feature=["station_code"],
        reference=train_set,
        free_raw_data=False,
    )
    settings = {
        **params,
        "objective": "poisson",
        "metric": "l2",
        "boost_from_average": False,
    }
    log(f"Poisson {horizon}min {flow}: training")
    booster = lgb.train(
        settings,
        train_set,
        num_boost_round=int(params.get("n_estimators", 600)),
        valid_sets=[val_set],
        callbacks=[
            lgb.early_stopping(early_stopping, verbose=False),
            lgb.log_evaluation(0),
            _iteration_logger(f"Poisson {horizon}min {flow}"),
        ],
    )
    val_base = base_mean[val_mask]
    val_pred_raw = poisson_predict(booster, frame.loc[val_mask], feature_names, val_base, scale=1.0)
    val_truth = frame.loc[val_mask, flow].to_numpy(np.float64)
    scale = fit_poisson_scale(val_pred_raw, val_truth)
    val_mae_raw = mae(val_pred_raw, val_truth)
    val_mae_calibrated = mae(val_pred_raw * scale, val_truth)
    log(
        f"Poisson {horizon}min {flow}: validation scale {scale:.4f}, "
        f"validation MAE {val_mae_raw:.4f} -> {val_mae_calibrated:.4f}"
    )
    test_base = base_mean[(windows >= test_ts)]
    pred_raw = poisson_predict(booster, test, feature_names, test_base, scale=1.0)
    pred = pred_raw * scale
    poisson_mae = mae(pred, truth)
    raw_mae = mae(pred_raw, truth)
    log(
        f"Poisson {horizon}min {flow}: test MAE raw {raw_mae:.4f}, "
        f"calibrated {poisson_mae:.4f} (scale {scale:.4f})"
    )
    booster.save_model(str(Path(version_dir) / f"{horizon}min_{flow}_poisson.txt"))
    return {
        "mae": poisson_mae,
        "raw_mae": raw_mae,
        "scale": scale,
        "validation_mae_raw": val_mae_raw,
        "validation_mae_calibrated": val_mae_calibrated,
        "best_iteration": int(booster.best_iteration or 0),
    }


def run_training(
    out_dir,
    models_dir,
    version,
    mapping_path=Path("reports/first-session/station_mapping.csv"),
    months=("202512", "202601", "202602"),
    weather=False,
    weather_cache=Path("data/raw/weather"),
    feature_groups=None,
    trees=600,
    offset_statistic="mean",
    calibrate=True,
    shrinkage="global",
    poisson=False,
    area_path=None,
    events_path=None,
    extra_params=None,
    val_days=VAL_DAYS,
    test_days=TEST_DAYS,
    early_stopping=50,
):
    """Train 4 models, compare against baseline v0, write artifacts + metrics.

    ``shrinkage`` selects validation-fitted calibration: global (one weight),
    hour (one per local hour) or busy (one per baseline-flow quartile).
    ``poisson`` also trains a Poisson-objective mean model per horizon/flow for
    the scoring layer while the L1 models remain the MAE reference. Poisson
    outputs get a validation-only mean-ratio calibration stored in metadata.
    """
    if shrinkage not in ("global", "hour", "busy"):
        raise ValueError(f"Unknown shrinkage mode {shrinkage!r}")
    out_dir, models_dir = Path(out_dir), Path(models_dir)
    version_dir = models_dir / version
    version_dir.mkdir(parents=True, exist_ok=True)
    live_to_trip = {}
    mapping_path = Path(mapping_path)
    if mapping_path.exists():
        mapping = pd.read_csv(mapping_path, dtype="string")
        matched = mapping[mapping.mapping_status == "matched"]
        live_to_trip = {
            str(live): str(trip)
            for live, trip in zip(matched.gbfs_station_id, matched.trip_station_id)
            if isinstance(live, str) and isinstance(trip, str)
        }
        log(f"Mapping: {len(live_to_trip):,} live GBFS ids bridged to trip ids")
    else:
        log(f"Mapping: {mapping_path} missing; live ids will fall back to unknown codes")
    if feature_groups is None:
        feature_groups = ["calendar", "weather"] if weather else ["calendar"]
    feature_groups = tuple(feature_groups)
    log(
        f"Training run starting: version {version}, months {months}, "
        f"groups {list(feature_groups)}, trees {trees}, val_days {val_days}, "
        f"test_days {test_days}, early_stopping {early_stopping}"
    )
    weather_digest = None
    station_context_meta = None
    station_columns_meta = None
    events_meta = None
    params = {
        "n_estimators": trees,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 40,
        "subsample": 0.9,
        "subsample_freq": 1,
        "colsample_bytree": 0.9,
        "reg_lambda": 1.0,
        "random_state": 42,
        "n_jobs": 4,
        "verbose": -1,
        # MAE is minimised by the conditional median, not the mean. Training
        # with L2 and scoring with L1 capped v2 at the per-key mean baseline
        # (0.896) while the per-key median reaches 0.871 on the same rows.
        "objective": "regression_l1",
    }
    if extra_params:
        params.update(extra_params)
    metrics = {"generated_at": utc_now(), "version": version, "horizons": {}}
    calibration = {}
    decision_models = {}
    events_frame = None
    if "events" in feature_groups:
        if events_path is None or not Path(events_path).exists():
            raise ValueError("The events group needs --events-path pointing to a CSV")
        events_frame = pd.read_csv(events_path)
        events_meta = {"source": str(events_path), "rows": int(len(events_frame))}
    dataset_hash = hashlib.sha256()
    station_mapping = {}
    unknown_code = 0
    for horizon in HORIZONS:
        log(f"Model {horizon}min: loading targets from {out_dir}")
        frame = load_targets(out_dir, horizon)
        log(f"Model {horizon}min: loaded {len(frame):,} rows; dataset hash update")
        # Per column: hashing the 4-column frame at once built a ~1GB copy of
        # the 13-month table just to fingerprint it.
        for column in ("station_id", "window_start_utc", "departures", "arrivals"):
            dataset_hash.update(
                pd.util.hash_pandas_object(frame[column], index=False).values.tobytes()
            )
        last = frame.window_start_utc.max()
        test_start = (last - timedelta(days=test_days - 1)).date().isoformat()
        val_start = (pd.Timestamp(test_start) - timedelta(days=val_days)).date().isoformat()
        log(f"Model {horizon}min: val_start {val_start}, test_start {test_start}")
        baselines, _ = baseline_means_for_test(frame, horizon, test_start)
        train_mask = utc_naive(frame.window_start_utc) < pd.Timestamp(val_start).to_datetime64()
        log(f"Model {horizon}min: fitting station codes on {int(train_mask.sum()):,} train rows")
        # Encoding depends only on the station column, so it is fitted once per
        # horizon instead of once per flow.
        mapping, unknown = encode_stations(frame.loc[train_mask, ["station_id"]], [frame])
        station_mapping.update({k: int(v) for k, v in mapping.items()})
        bridged = {
            live: int(mapping[trip]) for live, trip in live_to_trip.items() if trip in mapping
        }
        unknown_code = int(unknown)
        station_mapping.update(bridged)
        log(
            f"Model {horizon}min: {len(mapping):,} station codes, {len(bridged):,} live ids bridged"
        )
        weather_frame = None
        if "weather" in feature_groups:
            from .weather import load as load_weather

            start = str(frame.window_start_utc.min().date())
            end = str((frame.window_start_utc.max() + pd.Timedelta(days=1)).date())
            weather_frame = load_weather(start, end, weather_cache)
            if weather_digest is None:
                weather_digest = hashlib.sha256(
                    pd.util.hash_pandas_object(weather_frame, index=False).values.tobytes()
                ).hexdigest()
        context = None
        if "station" in feature_groups or "area" in feature_groups or "events" in feature_groups:
            from .features import AREA_FEATURES, STATION_FEATURES, station_context

            context = station_context(mapping_path, area_path=area_path)
            context["station_code"] = context.station_id.map(mapping)
            context = context.dropna(subset=["station_code"])
            context["station_code"] = context.station_code.astype("int32")
            if station_context_meta is None:
                columns = list(STATION_FEATURES)
                if "area" in feature_groups:
                    columns.extend(AREA_FEATURES)
                station_columns_meta = columns
                station_context_meta = {}
                for row in context.itertuples(index=False):
                    values = []
                    for name in columns:
                        value = getattr(row, name, float("nan"))
                        if name in ("neighbours_500m",):
                            values.append(int(value) if pd.notna(value) else 0)
                        elif name in ("latitude", "longitude"):
                            values.append(round(float(value), 5))
                        else:
                            values.append(round(float(value), 4) if pd.notna(value) else None)
                    station_context_meta[str(int(row.station_code))] = values
        log(
            f"Model {horizon}min: building features for {len(frame):,} rows "
            f"({len(feature_groups)} groups)"
        )
        frame = features_build(
            frame,
            feature_groups,
            weather=weather_frame,
            context=context,
            events=events_frame,
        )
        feature_names = features_columns(feature_groups)
        del weather_frame
        log(f"Model {horizon}min: {len(feature_names)} features built")
        horizon_metrics = {"val_start": val_start, "test_start": test_start, "flows": {}}
        for flow in FLOWS:
            log(f"Model {horizon}min {flow}: training")
            # Offset uses train rows only, so val and test see a mean the
            # model never fitted on. The table ships with the booster: the
            # saved model predicts the correction, not the level.
            base, key_means = per_row_key_offset(
                frame, horizon, val_start, flow, statistic=offset_statistic
            )
            np.save(version_dir / f"{horizon}min_{flow}_base.npy", key_means)
            booster, test = train_one(
                horizon,
                flow,
                frame,
                val_start,
                test_start,
                params,
                base,
                feature_names,
                early_stopping=early_stopping,
            )
            # Shrinkage is fitted on validation, never on test: the shipped
            # forecast is base + lambda * correction, and lambda = 0 is the
            # offset table, so calibration cannot make the model worse than
            # the level it started from.
            val_mask = (
                utc_naive(frame.window_start_utc) >= pd.Timestamp(val_start).to_datetime64()
            ) & (utc_naive(frame.window_start_utc) < pd.Timestamp(test_start).to_datetime64())
            residual = booster.predict(frame.loc[val_mask, feature_names])
            truth_val = frame.loc[val_mask, flow].to_numpy(np.float64)
            base_val = base[val_mask]
            global_weight = 1.0
            if calibrate:
                global_weight = fit_shrinkage(base_val, residual, truth_val)
            if calibrate and shrinkage == "hour":
                val_hours = frame.loc[val_mask, "hour"].to_numpy(np.int64)
                bins = fit_shrinkage_bins(base_val, residual, truth_val, val_hours, global_weight)
                entry = {
                    "mode": "hour",
                    "global": float(global_weight),
                    "bins": {str(k): float(v) for k, v in bins.items()},
                }
            elif calibrate and shrinkage == "busy":
                thresholds = fit_busy_thresholds(base[train_mask])
                busy_bins = np.digitize(base_val, thresholds)
                bins = fit_shrinkage_bins(base_val, residual, truth_val, busy_bins, global_weight)
                entry = {
                    "mode": "busy",
                    "global": float(global_weight),
                    "thresholds": thresholds,
                    "bins": {str(k): float(v) for k, v in bins.items()},
                }
            else:
                entry = float(global_weight)
            calibration.setdefault(f"{horizon}min", {})[flow] = entry
            log(
                f"Model {horizon}min {flow}: shrinkage "
                + (
                    f"{global_weight:.2f}"
                    if not isinstance(entry, dict)
                    else f"{shrinkage} mode, global {global_weight:.2f}"
                )
            )
            del base, key_means, residual, base_val, truth_val
            model_path = version_dir / f"{horizon}min_{flow}.txt"
            booster.booster_.save_model(str(model_path))
            weights_test = calibration_weight(
                entry,
                hours=test.hour.to_numpy(np.int64)
                if isinstance(entry, dict) and entry.get("mode") == "hour"
                else None,
                base=test.base.to_numpy()
                if isinstance(entry, dict) and entry.get("mode") == "busy"
                else None,
            )
            model_pred = test.base.to_numpy() + weights_test * booster.predict(test[feature_names])
            base_pred = pd.Series(
                [
                    baselines[flow].get((str(s), int(wd), int(slot)), 0.0)
                    for s, wd, slot in zip(
                        test.station_id,
                        test.weekday,
                        (test.minute_slot // 30 if horizon == 30 else test.hour),
                    )
                ]
            ).values
            truth = test[flow].values
            model_mae = mae(model_pred, truth)
            base_mae = mae(base_pred, truth)
            poisson_result = None
            if poisson:
                poisson_result = train_poisson_model(
                    horizon,
                    flow,
                    frame,
                    val_start,
                    test_start,
                    params,
                    feature_names,
                    version_dir,
                    test,
                    truth,
                    early_stopping=early_stopping,
                )
            busy_ids = (
                frame.loc[
                    utc_naive(frame.window_start_utc) < pd.Timestamp(test_start).to_datetime64(),
                    ["station_id", flow],
                ]
                .groupby("station_id", observed=True)[flow]
                .sum()
                .nlargest(50)
                .index
            )
            busy_mask = test.station_id.isin(busy_ids).values
            log(
                f"Model {horizon}min {flow}: MAE model {model_mae:.3f} vs baseline {base_mae:.3f} "
                f"({len(test):,} test windows)"
            )
            horizon_metrics["flows"][flow] = {
                "model_mae": model_mae,
                "baseline_mae": base_mae,
                "improvement_pct": (base_mae - model_mae) / base_mae * 100 if base_mae else None,
                "busy50_model_mae": mae(model_pred[busy_mask], truth[busy_mask]),
                "busy50_baseline_mae": mae(base_pred[busy_mask], truth[busy_mask]),
                "test_windows": int(len(test)),
                "best_iteration": int(booster.best_iteration_ or params["n_estimators"]),
                "station_categories": len(mapping),
                "unknown_station_code": int(unknown),
                "model_file": model_path.name,
                **(
                    {
                        "poisson_model_mae": poisson_result["mae"],
                        "poisson_raw_mae": poisson_result["raw_mae"],
                        "poisson_calibration_scale": poisson_result["scale"],
                    }
                    if poisson_result is not None
                    else {}
                ),
            }
            if poisson:
                decision_models[f"{horizon}min"] = decision_models.get(f"{horizon}min", {})
                decision_models[f"{horizon}min"][flow] = {
                    "objective": "poisson",
                    "model_file": f"{horizon}min_{flow}_poisson.txt",
                    "base_file": f"{horizon}min_{flow}_poisson_base.npy",
                    "calibration": {
                        "method": "validation_mean_ratio",
                        "scale": poisson_result["scale"],
                        "validation_mae_raw": poisson_result["validation_mae_raw"],
                        "validation_mae_calibrated": poisson_result["validation_mae_calibrated"],
                    },
                }
        metrics["horizons"][f"{horizon}min"] = horizon_metrics
        # Free this horizon before the next load; keeping both frames alive
        # doubles peak memory at 13-month scale.
        del frame, baselines
    metadata = {
        "version": version,
        "generated_at": utc_now(),
        "dataset_hash": dataset_hash.hexdigest(),
        "months": list(months),
        "targets_dir": str(out_dir),
        "feature_columns": feature_names,
        "feature_groups": list(feature_groups),
        "calibration": calibration,
        "shrinkage_mode": shrinkage,
        "station_context": station_context_meta,
        "station_columns": station_columns_meta,
        "events": events_meta,
        "decision_model": (
            {"objective": "poisson", "models": decision_models} if poisson else None
        ),
        "weather": (
            {
                "source": "open-meteo historical forecast",
                "variables": __import__(
                    "bikeflow.weather", fromlist=["WEATHER_FEATURES"]
                ).WEATHER_FEATURES,
                "cache": str(weather_cache),
                "digest": weather_digest,
            }
            if "weather" in feature_groups
            else None
        ),
        "station_codes": station_mapping,
        "unknown_station_code": int(unknown_code),
        "base_offset": f"per (station, weekday, slot) train {offset_statistic}, additive",
        "params": params,
        "val_days": int(val_days),
        "test_days": int(test_days),
        "early_stopping": int(early_stopping),
    }
    (version_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (version_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    log(f"Artifacts written to {version_dir}")
    return {"metadata": metadata, "metrics": metrics}
