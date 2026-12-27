"""Rolling-origin evaluation across the year, plus feature-variant comparison.

A single 14-day test window cannot tell a 0.5% improvement from noise. This
module retrains each variant on several chronological folds spread through the
year and reports per-fold and aggregate metrics. Each fold trains only on rows
before its validation window, validates on the following 14 days, and tests on
the next 14 days; nothing from the test window is used for offsets, models or
shrinkage.

Warning quality is evaluated separately against archived GBFS snapshots in
``warning_eval.py``; this module focuses on mean absolute error and bias.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .features import build as features_build
from .features import feature_columns, station_context
from .model import (
    _iteration_logger,
    baseline_means_for_test,
    calibration_weight,
    encode_stations,
    fit_busy_thresholds,
    fit_poisson_scale,
    fit_shrinkage,
    fit_shrinkage_bins,
    load_targets,
    mae,
    per_row_key_offset,
    poisson_predict,
    utc_naive,
)
from .progress import log
from .weather import load as load_weather


def _load_targets_until(out_dir, horizon, cutoff):
    """Load only target rows before ``cutoff`` to keep rolling folds laptop-sized."""
    import pyarrow.dataset as ds

    dataset = ds.dataset(Path(out_dir) / f"targets_{horizon}min", format="parquet")
    table = dataset.to_table(
        columns=["station_id", "window_start_utc", "departures", "arrivals"],
        filter=ds.field("window_start_utc") < pd.Timestamp(cutoff).to_pydatetime(),
    )
    frame = table.to_pandas()
    frame["station_id"] = frame.station_id.astype("string")
    return frame.reset_index(drop=True)


def rolling_origin_folds(
    targets_dir,
    horizon=30,
    folds=6,
    val_days=14,
    test_days=14,
    min_train_days=120,
):
    """Evenly spaced non-overlapping test windows over the target period.

    Uses actual target timestamps so holidays/boundaries do not shift the folds.
    """
    frame = load_targets(targets_dir, horizon)
    windows = pd.DatetimeIndex(frame.window_start_utc)
    start = windows.min()
    end = windows.max() + pd.Timedelta(days=1)
    earliest_test = start + pd.Timedelta(days=min_train_days + val_days)
    latest_test = end - pd.Timedelta(days=test_days)
    if latest_test < earliest_test:
        raise ValueError(
            f"Not enough history for {folds} folds: need at least "
            f"{min_train_days + val_days + test_days} days, have "
            f"{(end - start).days}"
        )
    span_days = (latest_test - earliest_test).days
    if folds == 1:
        offsets = [0]
    else:
        max_start = max(0, span_days - (folds - 1) * test_days)
        if max_start <= 0:
            offsets = [int(round(i * span_days / max(folds - 1, 1))) for i in range(folds)]
        else:
            offsets = [int(round(i * max_start / (folds - 1))) for i in range(folds)]
    result = []
    for fold_index, offset in enumerate(offsets, 1):
        test_start = earliest_test + pd.Timedelta(days=offset)
        test_end = test_start + pd.Timedelta(days=test_days)
        val_start = test_start - pd.Timedelta(days=val_days)
        result.append(
            {
                "fold": fold_index,
                "train_end": val_start.isoformat(),
                "val_start": val_start.isoformat(),
                "test_start": test_start.isoformat(),
                "test_end": test_end.isoformat(),
            }
        )
    return result


def _compute_metrics(
    base_pred, model_pred, truth, station_ids, busy_ids, prefix="", quiet_ids=None
):
    busy_mask = pd.Series(station_ids).isin(busy_ids).to_numpy()
    result = {
        f"{prefix}mae": float(mae(model_pred, truth)),
        f"{prefix}mae_baseline": float(mae(base_pred, truth)),
        f"{prefix}bias": float(np.mean(model_pred - truth)),
        f"{prefix}bias_baseline": float(np.mean(base_pred - truth)),
    }
    result[f"{prefix}improvement_pct"] = (
        (result[f"{prefix}mae_baseline"] - result[f"{prefix}mae"])
        / result[f"{prefix}mae_baseline"]
        * 100
        if result[f"{prefix}mae_baseline"]
        else 0.0
    )
    if busy_mask.any():
        result[f"{prefix}busy50_mae"] = float(mae(model_pred[busy_mask], truth[busy_mask]))
        result[f"{prefix}busy50_mae_baseline"] = float(mae(base_pred[busy_mask], truth[busy_mask]))
    if quiet_ids is not None:
        quiet_mask = pd.Series(station_ids).isin(quiet_ids).to_numpy()
        if quiet_mask.any():
            result[f"{prefix}quiet25_mae"] = float(mae(model_pred[quiet_mask], truth[quiet_mask]))
            result[f"{prefix}quiet25_mae_baseline"] = float(
                mae(base_pred[quiet_mask], truth[quiet_mask])
            )
    return result


def _train_poisson_fold(
    frame,
    horizon,
    flow,
    val_start,
    test_start,
    test_end,
    params,
    features,
    base_mean,
    early_stopping=50,
    stage="Poisson",
):
    """Lightweight Poisson fold trainer; mirrors model.train_poisson_model."""
    import lightgbm as lgb

    windows = utc_naive(frame.window_start_utc)
    val_ts = pd.Timestamp(val_start).to_datetime64()
    test_ts = pd.Timestamp(test_start).to_datetime64()
    end_ts = pd.Timestamp(test_end).to_datetime64()
    train_mask = windows < val_ts
    val_mask = (windows >= val_ts) & (windows < test_ts)
    test_mask = (windows >= test_ts) & (windows < end_ts)
    offset = np.log(np.maximum(base_mean, 1e-6))
    train_set = lgb.Dataset(
        frame.loc[train_mask, features],
        label=frame.loc[train_mask, flow].to_numpy(np.float64),
        init_score=offset[train_mask],
        categorical_feature=["station_code"],
        free_raw_data=False,
    )
    val_set = lgb.Dataset(
        frame.loc[val_mask, features],
        label=frame.loc[val_mask, flow].to_numpy(np.float64),
        init_score=offset[val_mask],
        categorical_feature=["station_code"],
        reference=train_set,
        free_raw_data=False,
    )
    settings = {**params, "objective": "poisson", "metric": "l2", "boost_from_average": False}
    booster = lgb.train(
        settings,
        train_set,
        num_boost_round=int(params.get("n_estimators", 600)),
        valid_sets=[val_set],
        callbacks=[
            lgb.early_stopping(early_stopping, verbose=False),
            lgb.log_evaluation(0),
            _iteration_logger(stage),
        ],
    )
    val_pred = poisson_predict(booster, frame.loc[val_mask], features, base_mean[val_mask])
    truth_val = frame.loc[val_mask, flow].to_numpy(np.float64)
    scale = fit_poisson_scale(val_pred, truth_val)
    raw_pred = poisson_predict(booster, frame.loc[test_mask], features, base_mean[test_mask])
    pred = raw_pred * scale
    return pred, raw_pred, scale


def rolling_evaluate(
    targets_dir,
    mapping_path=Path("reports/first-session/station_mapping.csv"),
    variants=None,
    folds=6,
    val_days=14,
    test_days=14,
    min_train_days=120,
    horizons=(30, 60),
    flows=("departures", "arrivals"),
    weather_cache=Path("data/raw/weather"),
    area_path=None,
    events_path=None,
    out_path=None,
    trees_override=None,
    progress_every=1,
    station_fraction=1.0,
):
    """Evaluate one or more model variants on rolling-origin folds.

    ``variants`` is a list of dicts with ``name``, optional ``feature_groups``,
    ``shrinkage`` (global/hour/busy), ``poisson`` (bool), ``offset_statistic``
    (mean/median) and ``trees``. The union of requested feature groups is built
    once per fold/horizon so an ablation does not re-read the feature sources
    for every variant.
    """
    targets_dir = Path(targets_dir)
    mapping_path = Path(mapping_path)
    variants = variants or [
        {"name": "default", "feature_groups": ["calendar", "weather", "holiday", "station"]}
    ]
    for variant in variants:
        variant.setdefault("feature_groups", ["calendar", "weather", "holiday", "station"])
        variant.setdefault("shrinkage", "global")
        variant.setdefault("poisson", False)
        variant.setdefault("offset_statistic", "median")
        variant.setdefault("trees", 300)
        variant.setdefault("early_stopping", 50)
    all_groups = []
    for variant in variants:
        for group in variant["feature_groups"]:
            if group not in all_groups:
                all_groups.append(group)
    weather_frame = None
    first_frame = load_targets(targets_dir, horizons[0])
    weather_start = str(first_frame.window_start_utc.min().date())
    weather_end = str((first_frame.window_start_utc.max() + pd.Timedelta(days=1)).date())
    del first_frame
    if "weather" in all_groups:
        weather_frame = load_weather(weather_start, weather_end, weather_cache)
    events_frame = None
    if "events" in all_groups:
        from .features import load_events

        events_frame = load_events(events_path)
        if events_frame.empty:
            raise ValueError("An events variant needs a non-empty events CSV")
    context = None
    if any(group in all_groups for group in ("station", "area", "events")):
        context = station_context(mapping_path, area_path=area_path)
    report = {
        "targets_dir": str(targets_dir),
        "folds_requested": folds,
        "val_days": val_days,
        "test_days": test_days,
        "station_fraction": float(station_fraction),
        "variants": {
            v["name"]: {
                "config": {
                    "feature_groups": v["feature_groups"],
                    "shrinkage": v["shrinkage"],
                    "poisson": v["poisson"],
                    "offset_statistic": v["offset_statistic"],
                    "trees": v["trees"],
                    "early_stopping": v["early_stopping"],
                    "params": v.get("params", {}),
                },
                "horizons": {},
            }
            for v in variants
        },
    }
    fold_definition = rolling_origin_folds(
        targets_dir,
        horizon=horizons[0],
        folds=folds,
        val_days=val_days,
        test_days=test_days,
        min_train_days=min_train_days,
    )
    report["folds"] = fold_definition
    for horizon in horizons:
        full_frame = None
        if station_fraction < 1.0:
            full_frame = load_targets(targets_dir, horizon)
            stations = np.array(sorted(full_frame.station_id.unique()))
            rng = np.random.default_rng(42)
            chosen = set(
                rng.choice(
                    stations,
                    size=max(2, int(round(len(stations) * station_fraction))),
                    replace=False,
                )
            )
            full_frame = full_frame[full_frame.station_id.isin(chosen)].reset_index(drop=True)
            log(
                f"Rolling {horizon}min: station screening sample {len(chosen):,}/"
                f"{len(stations):,} stations, {len(full_frame):,} rows"
            )
        for fold_index, fold in enumerate(fold_definition):
            if fold_index % max(progress_every, 1) != 0 and fold_index != len(fold_definition) - 1:
                continue
            test_end_ts = pd.Timestamp(fold["test_end"]).to_datetime64()
            val_ts = pd.Timestamp(fold["val_start"]).to_datetime64()
            test_start_ts = pd.Timestamp(fold["test_start"]).to_datetime64()
            if full_frame is None:
                fold_frame = _load_targets_until(targets_dir, horizon, fold["test_end"])
                rows_loaded = len(fold_frame)
            else:
                mask = utc_naive(full_frame.window_start_utc) < test_end_ts
                fold_frame = full_frame.loc[mask].reset_index(drop=True)
                rows_loaded = int(mask.sum())
            train_mask = utc_naive(fold_frame.window_start_utc) < val_ts
            log(
                f"Rolling {horizon}min fold {fold['fold']}: "
                f"{rows_loaded:,} rows through {fold['test_end']}, "
                f"{int(train_mask.sum()):,} train rows"
            )
            mapping, unknown = encode_stations(
                fold_frame.loc[train_mask, ["station_id"]], [fold_frame]
            )
            bridged = {}
            if mapping_path.exists():
                raw_mapping = pd.read_csv(mapping_path, dtype="string")
                matched = raw_mapping[raw_mapping.mapping_status == "matched"]
                bridged = {
                    str(live): int(mapping[trip])
                    for live, trip in zip(matched.gbfs_station_id, matched.trip_station_id)
                    if isinstance(live, str) and isinstance(trip, str) and trip in mapping
                }
            station_mapping = {k: int(v) for k, v in mapping.items()}
            station_mapping.update(bridged)
            fold_context = None
            if context is not None:
                fold_context = context.copy()
                fold_context["station_code"] = fold_context.station_id.map(station_mapping)
                fold_context = fold_context.dropna(subset=["station_code"])
                fold_context["station_code"] = fold_context.station_code.astype("int32")
            fold_frame = features_build(
                fold_frame,
                all_groups,
                weather=weather_frame,
                context=fold_context,
                events=events_frame,
            )
            baselines, _ = baseline_means_for_test(fold_frame, horizon, fold["test_start"])
            offset_cache = {}
            for variant in variants:
                name = variant["name"]
                params = {
                    "n_estimators": int(trees_override or variant["trees"]),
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
                    "objective": "regression_l1",
                }
                params.update(variant.get("params", {}))
                if trees_override:
                    params["n_estimators"] = int(trees_override)
                features = feature_columns(variant["feature_groups"])
                horizon_report = report["variants"][name]["horizons"].setdefault(
                    f"{horizon}min", {"flows": {}}
                )
                for flow in flows:
                    cache_key = (flow, variant["offset_statistic"])
                    if cache_key in offset_cache:
                        base = offset_cache[cache_key]
                    else:
                        base, _key_means = per_row_key_offset(
                            fold_frame,
                            horizon,
                            fold["val_start"],
                            flow,
                            statistic=variant["offset_statistic"],
                        )
                        offset_cache[cache_key] = base
                    import lightgbm as lgb

                    windows = utc_naive(fold_frame.window_start_utc)
                    train_mask2 = windows < val_ts
                    val_mask = (windows >= val_ts) & (windows < test_start_ts)
                    test_mask = (windows >= test_start_ts) & (windows < test_end_ts)
                    booster = lgb.LGBMRegressor(**params)
                    booster.fit(
                        fold_frame.loc[train_mask2, features],
                        fold_frame.loc[train_mask2, flow].to_numpy() - base[train_mask2],
                        eval_set=[
                            (
                                fold_frame.loc[val_mask, features],
                                fold_frame.loc[val_mask, flow].to_numpy() - base[val_mask],
                            )
                        ],
                        eval_metric="l1",
                        categorical_feature=["station_code"],
                        callbacks=[
                            lgb.early_stopping(
                                int(variant.get("early_stopping", 50)), verbose=False
                            ),
                            lgb.log_evaluation(0),
                            _iteration_logger(
                                f"Rolling {name} {horizon}min {flow} fold {fold['fold']}"
                            ),
                        ],
                    )
                    residual = booster.predict(fold_frame.loc[val_mask, features])
                    truth_val = fold_frame.loc[val_mask, flow].to_numpy(np.float64)
                    base_val = base[val_mask]
                    global_weight = fit_shrinkage(base_val, residual, truth_val)
                    if variant["shrinkage"] == "hour":
                        hours = fold_frame.loc[val_mask, "hour"].to_numpy(np.int64)
                        bins = fit_shrinkage_bins(
                            base_val, residual, truth_val, hours, global_weight
                        )
                        entry = {
                            "mode": "hour",
                            "global": float(global_weight),
                            "bins": {str(k): float(v) for k, v in bins.items()},
                        }
                    elif variant["shrinkage"] == "busy":
                        thresholds = fit_busy_thresholds(base[train_mask2])
                        busy_bins = np.digitize(base_val, thresholds)
                        bins = fit_shrinkage_bins(
                            base_val, residual, truth_val, busy_bins, global_weight
                        )
                        entry = {
                            "mode": "busy",
                            "global": float(global_weight),
                            "thresholds": thresholds,
                            "bins": {str(k): float(v) for k, v in bins.items()},
                        }
                    else:
                        entry = float(global_weight)
                    truth = fold_frame.loc[test_mask, flow].to_numpy(np.float64)
                    station_ids = fold_frame.loc[test_mask, "station_id"].to_numpy()
                    hours_test = fold_frame.loc[test_mask, "hour"].to_numpy(np.int64)
                    weights_test = calibration_weight(
                        entry,
                        hours=hours_test,
                        base=base[test_mask],
                    )
                    model_pred = base[test_mask] + weights_test * booster.predict(
                        fold_frame.loc[test_mask, features]
                    )
                    base_pred = pd.Series(
                        [
                            baselines[flow].get((str(s), int(wd), int(slot)), 0.0)
                            for s, wd, slot in zip(
                                station_ids,
                                fold_frame.loc[test_mask, "weekday"].to_numpy(),
                                (
                                    fold_frame.loc[test_mask, "minute_slot"].to_numpy() // 30
                                    if horizon == 30
                                    else fold_frame.loc[test_mask, "hour"].to_numpy()
                                ),
                            )
                        ]
                    ).to_numpy()
                    # Busy stations are defined on pre-test history only.
                    volume = (
                        fold_frame.loc[train_mask2, ["station_id", flow]]
                        .groupby("station_id", observed=True)[flow]
                        .sum()
                    )
                    busy_ids = volume.nlargest(50).index
                    quiet_ids = volume.nsmallest(max(1, len(volume) // 4)).index
                    metrics = _compute_metrics(
                        base_pred,
                        model_pred,
                        truth,
                        station_ids,
                        busy_ids,
                        quiet_ids=quiet_ids,
                    )
                    if variant["poisson"]:
                        mean_key = (flow, "mean")
                        if mean_key in offset_cache:
                            poisson_base = offset_cache[mean_key]
                        else:
                            poisson_base, _mean_table = per_row_key_offset(
                                fold_frame,
                                horizon,
                                fold["val_start"],
                                flow,
                                statistic="mean",
                            )
                            offset_cache[mean_key] = poisson_base
                        poisson_pred, poisson_raw, poisson_scale = _train_poisson_fold(
                            fold_frame,
                            horizon,
                            flow,
                            fold["val_start"],
                            fold["test_start"],
                            fold["test_end"],
                            params,
                            features,
                            poisson_base,
                            early_stopping=int(variant.get("early_stopping", 50)),
                            stage=f"Poisson {name} {horizon}min {flow} fold {fold['fold']}",
                        )
                        metrics.update(
                            _compute_metrics(
                                base_pred,
                                poisson_pred,
                                truth,
                                station_ids,
                                busy_ids,
                                prefix="poisson_",
                                quiet_ids=quiet_ids,
                            )
                        )
                        raw_metrics = _compute_metrics(
                            base_pred,
                            poisson_raw,
                            truth,
                            station_ids,
                            busy_ids,
                            prefix="poisson_raw_",
                            quiet_ids=quiet_ids,
                        )
                        metrics["poisson_raw_mae"] = raw_metrics["poisson_raw_mae"]
                        metrics["poisson_raw_bias"] = raw_metrics["poisson_raw_bias"]
                        metrics["poisson_calibration_scale"] = poisson_scale
                    metrics["test_rows"] = int(test_mask.sum())
                    metrics["best_iteration"] = int(
                        booster.best_iteration_ or params["n_estimators"]
                    )
                    metrics["shrinkage"] = entry
                    metrics["unknown_station_code"] = int(unknown)
                    flow_report = horizon_report["flows"].setdefault(
                        flow, {"folds": {}, "summary": {}}
                    )
                    flow_report["folds"][str(fold["fold"])] = {
                        "test_start": fold["test_start"],
                        "test_end": fold["test_end"],
                        **metrics,
                    }
                    log(
                        f"Rolling {name} {horizon}min {flow} fold {fold['fold']}: "
                        f"MAE {metrics['mae']:.4f} vs baseline {metrics['mae_baseline']:.4f} "
                        f"({metrics['improvement_pct']:+.2f}%)"
                    )
            del fold_frame
        for variant in variants:
            name = variant["name"]
            for horizon_key, horizon_report in report["variants"][name]["horizons"].items():
                for flow, flow_report in horizon_report["flows"].items():
                    rows = list(flow_report["folds"].values())
                    if not rows:
                        continue
                    summary = {}
                    for metric_name in (
                        "mae",
                        "mae_baseline",
                        "improvement_pct",
                        "bias",
                        "bias_baseline",
                        "busy50_mae",
                        "busy50_mae_baseline",
                        "quiet25_mae",
                        "quiet25_mae_baseline",
                        "poisson_mae",
                        "poisson_mae_baseline",
                        "poisson_improvement_pct",
                        "poisson_bias",
                        "poisson_raw_mae",
                        "poisson_raw_bias",
                        "poisson_calibration_scale",
                    ):
                        values = [
                            row.get(metric_name) for row in rows if row.get(metric_name) is not None
                        ]
                        if values:
                            summary[metric_name] = {
                                "mean": float(np.mean(values)),
                                "median": float(np.median(values)),
                                "std": float(np.std(values)),
                                "min": float(np.min(values)),
                                "max": float(np.max(values)),
                            }
                    improvements = [row.get("improvement_pct", 0.0) for row in rows]
                    summary["folds"] = len(rows)
                    summary["wins"] = int(sum(value > 0 for value in improvements))
                    flow_report["summary"] = summary
        if full_frame is not None:
            del full_frame
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, default=str) + "\n")
        log(f"Rolling evaluation written to {out_path}")
    return report


def cold_start_evaluate(
    targets_dir,
    mapping_path=Path("reports/first-session/station_mapping.csv"),
    variants=None,
    folds=3,
    horizon=30,
    flow="departures",
    holdout_fraction=0.15,
    trees=50,
    val_days=14,
    test_days=14,
    min_train_days=120,
    weather_cache=Path("data/raw/weather"),
    area_path=None,
    events_path=None,
    out_path=None,
    station_fraction=1.0,
):
    """Evaluate variants on stations entirely withheld from training.

    Simulates a newly opened station: the held-out stations never appear in
    train or validation rows, map to the unknown station code, and start from
    the global offset rather than a station-specific median. Area features can
    only help here if they carry transferable neighbourhood signal.
    """
    from .features import build as features_build
    from .features import feature_columns, station_context

    targets_dir = Path(targets_dir)
    variants = variants or [
        {"name": "calendar", "feature_groups": ["calendar"]},
        {"name": "calendar_area", "feature_groups": ["calendar", "area", "daylight", "school"]},
    ]
    for variant in variants:
        variant.setdefault("feature_groups", ["calendar"])
        variant.setdefault("offset_statistic", "median")
        variant.setdefault("trees", trees)
    all_groups = []
    for variant in variants:
        for group in variant["feature_groups"]:
            if group not in all_groups:
                all_groups.append(group)
    fold_definition = rolling_origin_folds(
        targets_dir,
        horizon=horizon,
        folds=folds,
        val_days=val_days,
        test_days=test_days,
        min_train_days=min_train_days,
    )
    report = {
        "targets_dir": str(targets_dir),
        "horizon_min": horizon,
        "flow": flow,
        "holdout_fraction": holdout_fraction,
        "station_fraction": float(station_fraction),
        "variants": {v["name"]: {"folds": {}, "summary": {}} for v in variants},
    }
    frame = load_targets(targets_dir, horizon)
    if station_fraction < 1.0:
        stations = np.array(sorted(frame.station_id.unique()))
        rng = np.random.default_rng(42)
        chosen = set(
            rng.choice(
                stations,
                size=max(2, int(round(len(stations) * station_fraction))),
                replace=False,
            )
        )
        frame = frame[frame.station_id.isin(chosen)].reset_index(drop=True)
    weather_frame = None
    if "weather" in all_groups:
        weather_frame = load_weather(
            str(frame.window_start_utc.min().date()),
            str((frame.window_start_utc.max() + pd.Timedelta(days=1)).date()),
            weather_cache,
        )
    events_frame = None
    if "events" in all_groups:
        from .features import load_events

        events_frame = load_events(events_path)
    context_static = None
    if any(group in all_groups for group in ("station", "area", "events")):
        context_static = station_context(mapping_path, area_path=area_path)
    for fold in fold_definition:
        test_end_ts = pd.Timestamp(fold["test_end"]).to_datetime64()
        val_ts = pd.Timestamp(fold["val_start"]).to_datetime64()
        test_start_ts = pd.Timestamp(fold["test_start"]).to_datetime64()
        windows = utc_naive(frame.window_start_utc)
        fold_mask = windows < test_end_ts
        fold_frame = frame.loc[fold_mask].copy().reset_index(drop=True)
        stations = np.array(sorted(fold_frame.station_id.unique()))
        rng = np.random.default_rng(7)
        heldout = set(
            rng.choice(
                stations,
                size=max(1, int(round(len(stations) * holdout_fraction))),
                replace=False,
            )
        )
        is_heldout = fold_frame.station_id.isin(heldout)
        windows = utc_naive(fold_frame.window_start_utc)
        train_mask = (windows < val_ts) & (~is_heldout)
        val_mask = (windows >= val_ts) & (windows < test_start_ts) & (~is_heldout)
        test_mask = (windows >= test_start_ts) & (windows < test_end_ts) & is_heldout
        train_ids = set(fold_frame.loc[train_mask, "station_id"].unique())
        train_stations = fold_frame.station_id.isin(train_ids)
        keep = train_stations | is_heldout
        fold_frame = fold_frame.loc[keep].reset_index(drop=True)
        is_heldout = fold_frame.station_id.isin(heldout)
        windows = utc_naive(fold_frame.window_start_utc)
        train_mask = (windows < val_ts) & (~is_heldout)
        val_mask = (windows >= val_ts) & (windows < test_start_ts) & (~is_heldout)
        test_mask = (windows >= test_start_ts) & (windows < test_end_ts) & is_heldout
        # Keep real codes while joining static context, then collapse held-out
        # rows to the unknown code after the feature join so area features are
        # available while the model still cannot identify the station.
        all_ids = sorted(set(fold_frame.station_id.unique()))
        mapping = {station: index for index, station in enumerate(all_ids)}
        unknown_code = len(mapping)
        fold_frame["station_code"] = fold_frame.station_id.map(mapping).astype("int32")
        fold_context = None
        if context_static is not None:
            fold_context = context_static.copy()
            fold_context["station_code"] = fold_context.station_id.map(mapping)
            fold_context = fold_context.dropna(subset=["station_code"])
            fold_context["station_code"] = fold_context.station_code.astype("int32")
        fold_frame = features_build(
            fold_frame,
            all_groups,
            weather=weather_frame,
            context=fold_context,
            events=events_frame,
        )
        fold_frame.loc[is_heldout, "station_code"] = unknown_code
        train_frame = fold_frame.loc[train_mask].reset_index(drop=True)
        log(
            f"Cold-start fold {fold['fold']}: {len(heldout)} held-out stations, "
            f"{int(test_mask.sum()):,} test rows, {len(train_frame):,} train rows"
        )
        for variant in variants:
            name = variant["name"]
            features = feature_columns(variant["feature_groups"])
            base_subset, table = per_row_key_offset(
                train_frame,
                horizon,
                fold["val_start"],
                flow,
                statistic=variant["offset_statistic"],
            )
            needed = (unknown_code + 1) * 336
            if len(table) < needed:
                table = np.pad(
                    table,
                    (0, needed - len(table)),
                    constant_values=float(np.median(train_frame[flow])),
                )
            # Reconstruct the per-row offset for all rows from the table; held
            # out stations use the unknown-code/global block.
            slot = (
                fold_frame.minute_slot.to_numpy(np.int64) // 30
                if horizon == 30
                else fold_frame.hour.to_numpy(np.int64)
            )
            key = (
                fold_frame.station_code.to_numpy(np.int64) * 336
                + fold_frame.weekday.to_numpy(np.int64) * 48
                + slot
            )
            base_all = table[np.minimum(key, len(table) - 1)].astype(np.float64)
            # train_frame indices align with fold_frame[train_mask] in order.
            truth_train = train_frame[flow].to_numpy(np.float64) - base_subset
            import lightgbm as lgb

            params = {
                "n_estimators": int(variant.get("trees", trees)),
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
                "objective": "regression_l1",
            }
            params.update(variant.get("params", {}))
            booster = lgb.LGBMRegressor(**params)
            booster.fit(
                train_frame[features],
                truth_train,
                eval_set=[
                    (
                        fold_frame.loc[val_mask, features],
                        fold_frame.loc[val_mask, flow].to_numpy(np.float64) - base_all[val_mask],
                    )
                ],
                eval_metric="l1",
                categorical_feature=["station_code"],
                callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
            )
            weight = fit_shrinkage(
                base_all[val_mask],
                booster.predict(fold_frame.loc[val_mask, features]),
                fold_frame.loc[val_mask, flow].to_numpy(np.float64),
            )
            pred = base_all[test_mask] + weight * booster.predict(
                fold_frame.loc[test_mask, features]
            )
            truth = fold_frame.loc[test_mask, flow].to_numpy(np.float64)
            constant = float(train_frame[flow].median())
            entry = {
                "test_start": fold["test_start"],
                "test_end": fold["test_end"],
                "mae": float(mae(pred, truth)),
                "mae_constant": float(mae(np.full(len(truth), constant), truth)),
                "bias": float(np.mean(pred - truth)),
                "test_rows": int(test_mask.sum()),
                "heldout_stations": len(heldout),
            }
            report["variants"][name]["folds"][str(fold["fold"])] = entry
            log(
                f"Cold-start {name} fold {fold['fold']}: MAE {entry['mae']:.4f} "
                f"vs constant {entry['mae_constant']:.4f}"
            )
    for name, variant in report["variants"].items():
        rows = list(variant["folds"].values())
        if rows:
            variant["summary"] = {
                "mae": {
                    "mean": float(np.mean([r["mae"] for r in rows])),
                    "std": float(np.std([r["mae"] for r in rows])),
                },
                "mae_constant": float(np.mean([r["mae_constant"] for r in rows])),
                "folds": len(rows),
            }
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    return report
