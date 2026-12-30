import argparse
import json
import os
from pathlib import Path

from .collector import collect, coverage, raw_coverage
from .gbfs import DEFAULT_URL


def main():
    parser = argparse.ArgumentParser(description="BikeFlow first-session data tools")
    parser.add_argument(
        "--data-dir", type=Path, default=Path(os.getenv("BIKEFLOW_DATA_DIR", "data"))
    )
    sub = parser.add_subparsers(dest="command", required=True)
    poll = sub.add_parser("collect", help="Collect GBFS; count=0 runs until interrupted")
    poll.add_argument("--count", type=int, default=1)
    poll.add_argument("--interval", type=int, default=60)
    poll.add_argument("--url", default=os.getenv("BIKEFLOW_GBFS_URL", DEFAULT_URL))
    health = sub.add_parser("coverage")
    health.add_argument("--raw-root", type=Path, help="Summarize downloaded raw archives")
    audit = sub.add_parser("audit-trips", help="Scan every CSV in a monthly ZIP")
    audit.add_argument("archive", type=Path)
    audit.add_argument("--snapshot", type=Path, required=True)
    audit.add_argument("--report-dir", type=Path, default=Path("reports"))
    second = sub.add_parser("session2", help="Build 30/60-min targets and baseline v0")
    second.add_argument("--months", nargs="+", default=["202512", "202601", "202602"])
    second.add_argument(
        "--mapping", type=Path, default=Path("reports/first-session/station_mapping.csv")
    )
    second.add_argument("--out", type=Path, default=Path("data/processed/session2"))
    extend = sub.add_parser(
        "extend-targets", help="Add one new monthly trip archive to an existing target build"
    )
    extend.add_argument("--previous", type=Path, required=True)
    extend.add_argument("--archive", type=Path, required=True)
    extend.add_argument("--month", required=True, help="Month tag, e.g. 202611")
    extend.add_argument(
        "--mapping", type=Path, default=Path("reports/first-session/station_mapping.csv")
    )
    extend.add_argument("--out", type=Path, required=True)
    train = sub.add_parser("train", help="Train pooled LightGBM models and compare to baseline")
    train.add_argument("--version", default="v1")
    train.add_argument("--targets", type=Path, default=Path("data/processed/session2"))
    train.add_argument(
        "--months",
        nargs="+",
        default=["202512", "202601", "202602"],
        help="month tags recorded in metadata (defaults to the Sprint 1 slice)",
    )
    train.add_argument("--models", type=Path, default=Path("data/models"))
    train.add_argument(
        "--weather", action="store_true", help="Join hourly weather features (v3 and later)"
    )
    train.add_argument("--weather-cache", type=Path, default=Path("data/raw/weather"))
    train.add_argument(
        "--feature-groups",
        nargs="+",
        default=None,
        help="calendar weather holiday station (defaults from --weather)",
    )
    train.add_argument("--trees", type=int, default=600)
    train.add_argument("--num-leaves", type=int, default=31)
    train.add_argument("--min-child-samples", type=int, default=40)
    train.add_argument("--colsample", type=float, default=0.9)
    train.add_argument("--learning-rate", type=float, default=0.05)
    train.add_argument("--offset", choices=("mean", "median"), default="mean")
    train.add_argument("--shrinkage", choices=("global", "hour", "busy"), default="global")
    train.add_argument("--val-days", type=int, default=14)
    train.add_argument("--test-days", type=int, default=14)
    train.add_argument("--early-stopping", type=int, default=50)
    train.add_argument(
        "--poisson", action="store_true", help="Also train Poisson mean models for scoring"
    )
    train.add_argument("--area", type=Path, default=None, help="Static area features CSV")
    train.add_argument("--events", type=Path, default=None, help="Event schedule CSV")
    train.add_argument("--no-calibration", action="store_true")
    train.add_argument(
        "--mapping",
        type=Path,
        default=Path("reports/first-session/station_mapping.csv"),
    )
    live_features = sub.add_parser(
        "live-features", help="Build live-state features from archived GBFS snapshots"
    )
    live_features.add_argument("--version", default="v2")
    live_features.add_argument("--models", type=Path, default=Path("data/models"))
    live_features.add_argument("--start", required=True, help="First day, e.g. 2026-11-12")
    live_features.add_argument("--end", required=True, help="Day after the last, e.g. 2026-11-20")
    live_features.add_argument("--horizon", type=int, choices=(30, 60), default=30)
    live_features.add_argument("--out", type=Path, required=True)
    train_live = sub.add_parser(
        "train-live", help="Fit the live-state correction on the labelled trip/snapshot overlap"
    )
    train_live.add_argument("--version", default="v2")
    train_live.add_argument("--targets", type=Path, default=Path("data/processed/v2"))
    train_live.add_argument("--live", type=Path, required=True)
    train_live.add_argument("--models", type=Path, default=Path("data/models"))
    train_live.add_argument("--horizon", type=int, choices=(30, 60), default=30)
    train_live.add_argument("--flow", choices=("departures", "arrivals"), default="departures")
    train_live.add_argument("--weather-cache", type=Path, default=Path("data/raw/weather_ext"))
    train_live.add_argument("--events", type=Path, default=None)
    train_live.add_argument("--min-improvement-pct", type=float, default=0.5)
    train_live.add_argument("--min-windows-improved-pct", type=float, default=50.0)
    weather_fetch = sub.add_parser(
        "weather-fetch", help="Cache historical hourly forecasts for training"
    )
    weather_fetch.add_argument("--start", required=True)
    weather_fetch.add_argument("--end", required=True)
    weather_fetch.add_argument("--cache", type=Path, default=Path("data/raw/weather"))
    weather_collect = sub.add_parser(
        "weather-collect", help="Archive the live hourly forecast for serving"
    )
    weather_collect.add_argument("--cache", type=Path, default=Path("data/weather"))
    migrate = sub.add_parser(
        "migrate-store", help="Copy polls, errors and predictions from SQLite into a store URL"
    )
    migrate.add_argument(
        "--sqlite",
        type=Path,
        default=None,
        help="source SQLite file (default: <data-dir>/observations.sqlite)",
    )
    migrate.add_argument("--to", required=True, help="target URL, e.g. postgresql://...")
    prune = sub.add_parser(
        "prune-predictions", help="Delete prediction rows older than the retention period"
    )
    prune.add_argument(
        "--days", type=int, default=None, help="default: BIKEFLOW_PREDICTIONS_RETENTION_DAYS or 30"
    )
    prune.add_argument(
        "--store", default=None, help="store URL (default: BIKEFLOW_DATABASE_URL or SQLite)"
    )
    static = sub.add_parser(
        "static-features", help="Build static station area features from free public sources"
    )
    static.add_argument(
        "--mapping",
        type=Path,
        default=Path("reports/first-session/station_mapping.csv"),
    )
    static.add_argument("--cache", type=Path, default=Path("data/static/sources"))
    static.add_argument("--out", type=Path, default=Path("data/static/station_area_features.csv"))
    rolling = sub.add_parser("rolling-eval", help="Rolling-origin model evaluation across the year")
    rolling.add_argument("--targets", type=Path, default=Path("data/processed/v2"))
    rolling.add_argument("--folds", type=int, default=6)
    rolling.add_argument("--val-days", type=int, default=14)
    rolling.add_argument("--test-days", type=int, default=14)
    rolling.add_argument("--trees", type=int, default=300)
    rolling.add_argument("--num-leaves", type=int, default=31)
    rolling.add_argument("--min-child-samples", type=int, default=40)
    rolling.add_argument("--colsample", type=float, default=0.9)
    rolling.add_argument("--learning-rate", type=float, default=0.05)
    rolling.add_argument("--horizons", nargs="+", type=int, default=[30, 60])
    rolling.add_argument("--flows", nargs="+", default=["departures", "arrivals"])
    rolling.add_argument(
        "--variants",
        type=Path,
        default=None,
        help="JSON list of variant dicts (name, feature_groups, shrinkage, poisson, ...)",
    )
    rolling.add_argument("--feature-groups", nargs="+", default=None)
    rolling.add_argument("--shrinkage", choices=("global", "hour", "busy"), default="global")
    rolling.add_argument("--offset", choices=("mean", "median"), default="median")
    rolling.add_argument("--poisson", action="store_true")
    rolling.add_argument("--weather-cache", type=Path, default=Path("data/raw/weather_ext"))
    rolling.add_argument("--area", type=Path, default=None)
    rolling.add_argument("--events", type=Path, default=None)
    rolling.add_argument(
        "--mapping",
        type=Path,
        default=Path("reports/first-session/station_mapping.csv"),
    )
    rolling.add_argument(
        "--station-fraction",
        type=float,
        default=1.0,
        help="Optional deterministic station screening fraction (default 1.0)",
    )
    rolling.add_argument("--out", type=Path, default=None)
    events = sub.add_parser(
        "events-fetch", help="Cache major-venue sports schedules for the events feature group"
    )
    events.add_argument("--out", type=Path, default=Path("data/events/nyc_events.csv"))
    cold = sub.add_parser(
        "cold-start-eval", help="Evaluate variants on stations withheld entirely from training"
    )
    cold.add_argument("--targets", type=Path, default=Path("data/processed/v2"))
    cold.add_argument("--folds", type=int, default=3)
    cold.add_argument("--horizon", type=int, choices=(30, 60), default=30)
    cold.add_argument("--flow", choices=("departures", "arrivals"), default="departures")
    cold.add_argument("--holdout-fraction", type=float, default=0.15)
    cold.add_argument("--station-fraction", type=float, default=1.0)
    cold.add_argument("--trees", type=int, default=50)
    cold.add_argument("--val-days", type=int, default=14)
    cold.add_argument("--test-days", type=int, default=14)
    cold.add_argument("--min-train-days", type=int, default=120)
    cold.add_argument("--variants", type=Path, default=None)
    cold.add_argument("--weather-cache", type=Path, default=Path("data/raw/weather_ext"))
    cold.add_argument("--area", type=Path, default=None)
    cold.add_argument("--events", type=Path, default=None)
    cold.add_argument(
        "--mapping",
        type=Path,
        default=Path("reports/first-session/station_mapping.csv"),
    )
    cold.add_argument("--out", type=Path, default=None)
    warning = sub.add_parser(
        "warning-eval", help="Warning precision/recall/lead metrics vs archived snapshots"
    )
    warning.add_argument("--models", type=Path, default=Path("data/models"))
    warning.add_argument("--version", default="v5")
    warning.add_argument("--data-dir", type=Path, default=Path("data"))
    warning.add_argument("--start", required=True)
    warning.add_argument("--end", required=True)
    warning.add_argument("--horizon", type=int, choices=(30, 60), default=30)
    warning.add_argument("--sample-minutes", type=int, default=10)
    warning.add_argument("--window-chunk", type=int, default=100)
    warning.add_argument("--snapshot-tolerance-minutes", type=int, default=2)
    warning.add_argument("--max-windows", type=int, default=None)
    warning.add_argument("--topk", nargs="+", type=int, default=[10, 20, 50])
    warning.add_argument("--weather-cache", type=Path, default=Path("data/raw/weather_ext"))
    warning.add_argument("--out", type=Path, default=None)
    lead = sub.add_parser(
        "warning-lead-eval", help="Warning capture when issued earlier (lead-time evaluation)"
    )
    lead.add_argument("--models", type=Path, default=Path("data/models"))
    lead.add_argument("--version", default="v5")
    lead.add_argument("--data-dir", type=Path, default=Path("data"))
    lead.add_argument("--start", required=True)
    lead.add_argument("--end", required=True)
    lead.add_argument("--horizon", type=int, choices=(30, 60), default=30)
    lead.add_argument("--sample-minutes", type=int, default=10)
    lead.add_argument("--window-chunk", type=int, default=60)
    lead.add_argument("--lead-times", nargs="+", type=int, default=[30, 60])
    lead.add_argument("--max-windows", type=int, default=None)
    lead.add_argument("--weather-cache", type=Path, default=Path("data/raw/weather_ext"))
    lead.add_argument("--out", type=Path, default=None)
    hash_password = sub.add_parser(
        "hash-password", help="Generate a PBKDF2 password hash for BIKEFLOW_USERS_FILE"
    )
    hash_password.add_argument("--iterations", type=int, default=260000)
    hash_password.add_argument(
        "--password-env",
        default=None,
        help="Read the password from this environment variable instead of prompting",
    )
    sub.add_parser("generate-secret", help="Generate a random BIKEFLOW_JWT_SECRET value")
    save_eval = sub.add_parser(
        "record-evaluation", help="Store an evaluation JSON report in the configured store"
    )
    save_eval.add_argument("--name", required=True)
    save_eval.add_argument("--file", type=Path, required=True)
    save_eval.add_argument("--store", default=None)
    drift = sub.add_parser("drift-check", help="Run explicit data-quality drift checks")
    drift.add_argument("--data-dir", type=Path, default=None)
    drift.add_argument("--lookback-hours", type=float, default=24.0)
    drift.add_argument("--store", default=None)
    drift.add_argument("--out", type=Path, default=None)

    log_experiment = sub.add_parser(
        "log-experiment", help="Write a versioned experiment record and optional MLflow log"
    )
    log_experiment.add_argument("--version", required=True)
    log_experiment.add_argument("--models", type=Path, default=Path("data/models"))
    log_experiment.add_argument("--out-dir", type=Path, default=Path("reports/experiments"))
    log_experiment.add_argument("--store", default=None)
    log_experiment.add_argument("--mlflow-uri", default=None)

    promotion = sub.add_parser(
        "promotion-gate", help="Compare candidate vs active model on the same recent window"
    )
    promotion.add_argument("--candidate", required=True)
    promotion.add_argument("--active", required=True)
    promotion.add_argument("--targets", type=Path, default=Path("data/processed/v3"))
    promotion.add_argument("--start", required=True)
    promotion.add_argument("--end", required=True)
    promotion.add_argument("--models", type=Path, default=Path("data/models"))
    promotion.add_argument("--weather-cache", type=Path, default=Path("data/raw/weather_ext"))
    promotion.add_argument("--horizons", nargs="+", type=int, default=[30, 60])
    promotion.add_argument("--flows", nargs="+", default=["departures", "arrivals"])
    promotion.add_argument("--data-dir", type=Path, default=Path("data"))
    promotion.add_argument("--min-improvement-pct", type=float, default=0.0)
    promotion.add_argument("--max-regression-pct", type=float, default=0.5)
    promotion.add_argument("--max-busy-regression-pct", type=float, default=2.0)
    promotion.add_argument("--candidate-risk-file", type=Path, default=None)
    promotion.add_argument("--active-risk-file", type=Path, default=None)
    promotion.add_argument("--store", default=None)
    promotion.add_argument("--out", type=Path, default=None)

    risk = sub.add_parser(
        "risk-gate", help="Compare warning/risk evaluation reports for candidate vs active"
    )
    risk.add_argument("--candidate-file", type=Path, required=True)
    risk.add_argument("--active-file", type=Path, required=True)
    risk.add_argument("--max-precision-regression-pct", type=float, default=2.0)
    risk.add_argument("--max-recall-regression-pct", type=float, default=2.0)
    risk.add_argument("--max-inventory-regression-pct", type=float, default=2.0)
    risk.add_argument("--max-calibration-error-inflation-pct", type=float, default=5.0)
    risk.add_argument("--out", type=Path, default=None)

    mlops = sub.add_parser(
        "mlops-cycle",
        help="Check monthly labels, evaluate outcomes, trigger retraining and promotion gate",
    )
    mlops.add_argument("--models", type=Path, default=None)
    mlops.add_argument("--targets-root", type=Path, default=None)
    mlops.add_argument("--previous-targets", type=Path, default=None)
    mlops.add_argument("--archive-dir", type=Path, default=None)
    mlops.add_argument("--weather-cache", type=Path, default=None)
    mlops.add_argument("--mapping", type=Path, default=None)
    mlops.add_argument("--reports-dir", type=Path, default=None)
    mlops.add_argument("--state-out", type=Path, default=None)
    mlops.add_argument("--active-version", default=None)
    mlops.add_argument("--candidate-version", default=None)
    mlops.add_argument("--s3-base", default=None)
    mlops.add_argument("--eval-days", type=int, default=14)
    mlops.add_argument("--gate-days", type=int, default=14)
    mlops.add_argument("--store", default=None)
    mlops.add_argument("--trees", type=int, default=1200)
    mlops.add_argument("--num-leaves", type=int, default=63)
    mlops.add_argument("--min-child-samples", type=int, default=80)
    mlops.add_argument("--colsample", type=float, default=0.8)
    mlops.add_argument("--val-days", type=int, default=14)
    mlops.add_argument("--test-days", type=int, default=14)
    mlops.add_argument("--early-stopping", type=int, default=50)
    mlops.add_argument("--skip-evaluate", action="store_true")
    mlops.add_argument("--evaluate-only", action="store_true")
    mlops.add_argument("--skip-download", action="store_true")
    mlops.add_argument("--skip-weather-fetch", action="store_true")
    mlops.add_argument("--force-retrain", action="store_true")
    mlops.add_argument("--candidate-risk-file", type=Path, default=None)
    mlops.add_argument("--active-risk-file", type=Path, default=None)
    mlops.add_argument("--activate-if-accepted", action="store_true")

    f_train = sub.add_parser(
        "failure-train", help="Train failure-risk models from raw GBFS snapshots"
    )
    f_train.add_argument("--models", type=Path, default=Path("data/models"))
    f_train.add_argument("--version", default="v8")
    f_train.add_argument("--base-flow-version", default="v5")
    f_train.add_argument("--start", required=True)
    f_train.add_argument("--end", required=True)
    f_train.add_argument("--issue-step", type=int, default=15)
    f_train.add_argument("--trees", type=int, default=150)
    f_train.add_argument("--num-leaves", type=int, default=15)
    f_train.add_argument("--min-child-samples", type=int, default=100)
    f_train.add_argument("--train-fraction", type=float, default=0.85)
    f_train.add_argument("--val-fraction", type=float, default=0.14)
    f_train.add_argument("--weather-cache", type=Path, default=Path("data/raw/weather_ext"))
    f_train.add_argument("--dataset-out", type=Path, default=None)
    f_train.add_argument("--max-polls", type=int, default=None)

    f_eval = sub.add_parser(
        "failure-eval", help="Evaluate failure-risk models and baselines on raw snapshots"
    )
    f_eval.add_argument("--models", type=Path, default=Path("data/models"))
    f_eval.add_argument("--version", default="v8")
    f_eval.add_argument("--start", required=True)
    f_eval.add_argument("--end", required=True)
    f_eval.add_argument("--issue-step", type=int, default=15)
    f_eval.add_argument("--weather-cache", type=Path, default=Path("data/raw/weather_ext"))
    f_eval.add_argument("--out", type=Path, default=None)
    f_eval.add_argument("--max-polls", type=int, default=None)
    f_eval.add_argument(
        "--chunk-days",
        type=int,
        default=None,
        help="Evaluate one chunk of N calendar days at a time with history warmup",
    )
    f_eval.add_argument("--lookback-minutes", type=int, default=125)

    f_gate = sub.add_parser(
        "failure-gate", help="Gate failure-risk candidate vs closest-to-boundary baseline"
    )
    f_gate.add_argument("--report-file", type=Path, required=True)
    f_gate.add_argument("--min-top20-precision", type=float, default=0.40)
    f_gate.add_argument("--min-improvement-pp", type=float, default=5.0)
    f_gate.add_argument("--max-calibration-bias", type=float, default=0.03)
    f_gate.add_argument("--min-eval-days", type=int, default=14)
    f_gate.add_argument("--out", type=Path, default=None)
    f_gate.add_argument("--activate-if-accepted", action="store_true")
    f_gate.add_argument("--models", type=Path, default=Path("data/models"))
    f_gate.add_argument("--version", default="v8")

    serve = sub.add_parser("serve", help="Serve forecasts and the ranked queue")
    serve.add_argument("--version", default="v1")
    serve.add_argument("--models", type=Path, default=Path("data/models"))
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.command == "collect":
        if args.count < 0 or args.interval < 1:
            parser.error("count must be nonnegative and interval must be positive")
        raise SystemExit(bool(collect(args.data_dir, args.url, args.count, args.interval)))
    if args.command == "coverage":
        result = raw_coverage(args.raw_root) if args.raw_root else coverage(args.data_dir)
        print(json.dumps(result, indent=2))
    if args.command == "audit-trips":
        from .trips import audit_archive

        print(
            json.dumps(
                audit_archive(args.archive, args.snapshot, args.data_dir, args.report_dir), indent=2
            )
        )
    if args.command == "session2":
        from .session2 import run_session2

        print(
            json.dumps(
                run_session2(args.data_dir / "raw" / "trips", args.mapping, args.out, args.months),
                indent=2,
                default=str,
            )
        )
    if args.command == "extend-targets":
        from .incremental import extend_targets

        manifest = extend_targets(args.previous, args.archive, args.mapping, args.out, args.month)
        print(json.dumps({"months": len(manifest["months"]), "out": str(args.out)}, indent=2))
    if args.command == "train":
        from .model import run_training

        print(
            json.dumps(
                run_training(
                    args.targets,
                    args.models,
                    args.version,
                    args.mapping,
                    args.months,
                    weather=args.weather,
                    weather_cache=args.weather_cache,
                    feature_groups=args.feature_groups,
                    trees=args.trees,
                    offset_statistic=args.offset,
                    calibrate=not args.no_calibration,
                    shrinkage=args.shrinkage,
                    poisson=args.poisson,
                    area_path=args.area,
                    events_path=args.events,
                    extra_params={
                        "num_leaves": args.num_leaves,
                        "min_child_samples": args.min_child_samples,
                        "colsample_bytree": args.colsample,
                        "learning_rate": args.learning_rate,
                    },
                    val_days=args.val_days,
                    test_days=args.test_days,
                    early_stopping=args.early_stopping,
                ),
                indent=2,
                default=str,
            )
        )
    if args.command == "live-features":
        from .live import build_live_features

        metadata = json.loads((args.models / args.version / "metadata.json").read_text())
        frame = build_live_features(
            args.data_dir, args.start, args.end, args.horizon, metadata["station_codes"]
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(args.out, index=False)
        print(
            json.dumps(
                {
                    "rows": len(frame),
                    "stations": int(frame.station_code.nunique()),
                    "windows": int(frame.window_start_utc.nunique()),
                    "out": str(args.out),
                }
            )
        )
    if args.command == "weather-fetch":
        from .weather import load

        frame = load(args.start, args.end, args.cache)
        print(
            json.dumps(
                {
                    "hours": len(frame),
                    "start": str(frame.weather_hour.min()),
                    "end": str(frame.weather_hour.max()),
                }
            )
        )
    if args.command == "weather-collect":
        from .weather import fetch_live

        frame = fetch_live(args.cache)
        print(
            json.dumps(
                {
                    "hours": len(frame),
                    "start": str(frame.weather_hour.min()),
                    "end": str(frame.weather_hour.max()),
                }
            )
        )
    if args.command == "train-live":
        from .live import train_live_correction

        print(
            json.dumps(
                train_live_correction(
                    args.targets,
                    args.live,
                    args.models,
                    args.version,
                    args.horizon,
                    args.flow,
                    weather_cache=args.weather_cache,
                    event_path=args.events,
                    data_dir=args.data_dir,
                    min_improvement_pct=args.min_improvement_pct,
                    min_windows_improved_pct=args.min_windows_improved_pct,
                ),
                indent=2,
                default=str,
            )
        )
    if args.command == "migrate-store":
        from .store import migrate_sqlite

        source = args.sqlite or (args.data_dir / "observations.sqlite")
        print(json.dumps(migrate_sqlite(str(source), args.to), indent=2))
    if args.command == "prune-predictions":
        from .store import Store, default_retention_days

        store = Store.from_data_dir(args.data_dir, args.store)
        days = default_retention_days() if args.days is None else args.days
        deleted = store.prune_predictions(days)
        print(json.dumps({"deleted": deleted, "retention_days": days}))
    if args.command == "static-features":
        from .static_data import build_area_features

        frame = build_area_features(args.mapping, args.cache, args.out)
        print(json.dumps({"rows": len(frame), "out": str(args.out)}, indent=2))
    if args.command == "rolling-eval":
        from .evaluate import rolling_evaluate

        if args.variants is not None:
            variants = json.loads(args.variants.read_text())
        else:
            variants = [
                {
                    "name": "default",
                    "feature_groups": args.feature_groups
                    or ["calendar", "weather", "holiday", "station"],
                    "shrinkage": args.shrinkage,
                    "poisson": args.poisson,
                    "offset_statistic": args.offset,
                    "trees": args.trees,
                    "params": {
                        "num_leaves": args.num_leaves,
                        "min_child_samples": args.min_child_samples,
                        "colsample_bytree": args.colsample,
                        "learning_rate": args.learning_rate,
                    },
                }
            ]
        report = rolling_evaluate(
            args.targets,
            mapping_path=args.mapping,
            variants=variants,
            folds=args.folds,
            val_days=args.val_days,
            test_days=args.test_days,
            horizons=args.horizons,
            flows=args.flows,
            weather_cache=args.weather_cache,
            area_path=args.area,
            events_path=args.events,
            out_path=args.out,
            trees_override=args.trees if args.variants is None else None,
            station_fraction=args.station_fraction,
        )
        print(json.dumps({v: list(d["horizons"]) for v, d in report["variants"].items()}, indent=2))
    if args.command == "cold-start-eval":
        from .evaluate import cold_start_evaluate

        variants = json.loads(args.variants.read_text()) if args.variants else None
        report = cold_start_evaluate(
            args.targets,
            mapping_path=args.mapping,
            variants=variants,
            folds=args.folds,
            horizon=args.horizon,
            flow=args.flow,
            holdout_fraction=args.holdout_fraction,
            trees=args.trees,
            val_days=args.val_days,
            test_days=args.test_days,
            min_train_days=args.min_train_days,
            weather_cache=args.weather_cache,
            area_path=args.area,
            events_path=args.events,
            out_path=args.out,
            station_fraction=args.station_fraction,
        )
        print(json.dumps(report["variants"], indent=2, default=str))
    if args.command == "events-fetch":
        from .events_data import fetch_espn_events

        frame = fetch_espn_events(args.out)
        print(json.dumps({"rows": len(frame), "out": str(args.out)}, indent=2))
    if args.command == "warning-eval":
        from .warning_eval import evaluate_warnings

        result = evaluate_warnings(
            args.models / args.version,
            args.data_dir,
            args.start,
            args.end,
            horizon=args.horizon,
            sample_minutes=args.sample_minutes,
            weather_cache=args.weather_cache,
            out_path=args.out,
            max_windows=args.max_windows,
            topk=tuple(args.topk),
            window_chunk=args.window_chunk,
            snapshot_tolerance_minutes=args.snapshot_tolerance_minutes,
        )
        print(json.dumps(result, indent=2, default=str))
    if args.command == "hash-password":
        import getpass

        from .auth import hash_password as make_hash

        password = os.getenv(args.password_env) if args.password_env else None
        if password is None:
            password = getpass.getpass("Password: ")
            confirm = getpass.getpass("Confirm password: ")
            if password != confirm:
                raise SystemExit("Passwords do not match")
        print(make_hash(password, iterations=args.iterations))
    if args.command == "generate-secret":
        import secrets

        print(secrets.token_urlsafe(48))
    if args.command == "warning-lead-eval":
        from .warning_eval import evaluate_lead_times

        result = evaluate_lead_times(
            args.models / args.version,
            args.data_dir,
            args.start,
            args.end,
            horizon=args.horizon,
            sample_minutes=args.sample_minutes,
            lead_times=tuple(args.lead_times),
            weather_cache=args.weather_cache,
            out_path=args.out,
            max_windows=args.max_windows,
            window_chunk=args.window_chunk,
        )
        print(json.dumps(result, indent=2, default=str))
    if args.command == "record-evaluation":
        from .gbfs import utc_now
        from .store import Store

        payload = json.loads(args.file.read_text())
        store = Store.from_data_dir(args.data_dir, args.store)
        count = store.save_evaluation(args.name, payload.get("generated_at", utc_now()), payload)
        print(json.dumps({"saved": count, "name": args.name, "storage": store.backend}, indent=2))
    if args.command == "drift-check":
        from .monitoring import drift_check

        result = drift_check(
            data_dir=args.data_dir or Path(os.getenv("BIKEFLOW_DATA_DIR", "data")),
            lookback_hours=args.lookback_hours,
            out_path=args.out,
            store_url=args.store,
        )
        print(json.dumps(result, indent=2, default=str))
    if args.command == "log-experiment":
        from .monitoring import log_experiment

        record = log_experiment(
            args.version,
            models_dir=args.models,
            out_dir=args.out_dir,
            store_url=args.store,
            mlflow_tracking_uri=args.mlflow_uri,
        )
        print(
            json.dumps(
                {"version": record["version"], "out": str(args.out_dir / f"{args.version}.json")},
                indent=2,
            )
        )
    if args.command == "promotion-gate":
        from .monitoring import promotion_gate

        result = promotion_gate(
            args.candidate,
            args.active,
            args.targets,
            args.start,
            args.end,
            models_dir=args.models,
            weather_cache=args.weather_cache,
            horizons=tuple(args.horizons),
            flows=tuple(args.flows),
            data_dir=args.data_dir,
            min_improvement_pct=args.min_improvement_pct,
            max_regression_pct=args.max_regression_pct,
            max_busy_regression_pct=args.max_busy_regression_pct,
            candidate_risk_metrics=(
                json.loads(args.candidate_risk_file.read_text())
                if args.candidate_risk_file
                else None
            ),
            active_risk_metrics=(
                json.loads(args.active_risk_file.read_text()) if args.active_risk_file else None
            ),
            out_path=args.out,
            store_url=args.store,
        )
        print(
            json.dumps(
                {
                    "accepted": result["accepted"],
                    "forecast_accepted": result["forecast_accepted"],
                    "risk_accepted": result["risk_accepted"],
                    "checks": result["checks"],
                    "mean_improvement_pct": result["mean_improvement_pct"],
                },
                indent=2,
            )
        )
    if args.command == "risk-gate":
        from .monitoring import risk_gate

        candidate_metrics = json.loads(args.candidate_file.read_text())
        active_metrics = json.loads(args.active_file.read_text())
        result = risk_gate(
            candidate_metrics,
            active_metrics,
            max_precision_regression_pct=args.max_precision_regression_pct,
            max_recall_regression_pct=args.max_recall_regression_pct,
            max_inventory_regression_pct=args.max_inventory_regression_pct,
            max_calibration_error_inflation_pct=args.max_calibration_error_inflation_pct,
        )
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=2, default=str) + "\n")
        print(
            json.dumps(
                {"accepted": result["accepted"], "checks": result["checks"]},
                indent=2,
                default=str,
            )
        )
    if args.command == "mlops-cycle":
        from .mlops import S3_TRIPDATA_BASE, mlops_cycle

        result = mlops_cycle(
            data_dir=args.data_dir,
            models_dir=args.models,
            processed_root=args.targets_root,
            previous_targets=args.previous_targets,
            archive_dir=args.archive_dir,
            weather_cache=args.weather_cache,
            mapping_path=args.mapping,
            reports_dir=args.reports_dir or Path("reports"),
            state_out=args.state_out,
            active_version=args.active_version,
            candidate_version=args.candidate_version,
            s3_base=args.s3_base or S3_TRIPDATA_BASE,
            eval_days=args.eval_days,
            fetch_weather=not args.skip_weather_fetch,
            skip_download=args.skip_download,
            store_url=args.store,
            force_retrain=args.force_retrain,
            skip_evaluate=args.skip_evaluate,
            evaluate_only=args.evaluate_only,
            trees=args.trees,
            num_leaves=args.num_leaves,
            min_child_samples=args.min_child_samples,
            colsample=args.colsample,
            val_days=args.val_days,
            test_days=args.test_days,
            early_stopping=args.early_stopping,
            gate_days=args.gate_days,
            candidate_risk_file=args.candidate_risk_file,
            active_risk_file=args.active_risk_file,
            activate_if_accepted=args.activate_if_accepted,
        )
        print(json.dumps(result, indent=2, default=str))
    if args.command == "failure-train":
        from .failure import build_failure_dataset, train_failure_models

        metadata = json.loads((args.models / args.base_flow_version / "metadata.json").read_text())
        dataset = build_failure_dataset(
            args.data_dir,
            metadata,
            args.start,
            args.end,
            issue_step_minutes=args.issue_step,
            weather_cache=args.weather_cache,
            max_polls=args.max_polls,
        )
        if args.dataset_out is not None:
            args.dataset_out.parent.mkdir(parents=True, exist_ok=True)
            dataset.to_parquet(args.dataset_out, index=False)
        result = train_failure_models(
            dataset,
            args.models,
            version=args.version,
            base_flow_version=args.base_flow_version,
            train_fraction=args.train_fraction,
            val_fraction=args.val_fraction,
            trees=args.trees,
            num_leaves=args.num_leaves,
            min_child_samples=args.min_child_samples,
        )
        print(json.dumps(result, indent=2, default=str))
    if args.command == "failure-eval":
        from .failure import evaluate_failure_on_range

        metadata = json.loads((args.models / args.version / "metadata.json").read_text())
        result = evaluate_failure_on_range(
            args.data_dir,
            metadata,
            args.start,
            args.end,
            args.models,
            args.version,
            issue_step_minutes=args.issue_step,
            weather_cache=args.weather_cache,
            out_path=args.out,
            max_polls=args.max_polls,
            chunk_days=args.chunk_days,
            lookback_minutes=args.lookback_minutes,
        )
        print(json.dumps(result, indent=2, default=str))
    if args.command == "failure-gate":
        from .failure import failure_gate

        report = json.loads(args.report_file.read_text())
        result = failure_gate(
            report,
            min_top20_precision=args.min_top20_precision,
            min_improvement_pp=args.min_improvement_pp,
            max_calibration_bias=args.max_calibration_bias,
            min_eval_days=args.min_eval_days,
        )
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=2, default=str) + "\n")
        if result["accepted"] and args.activate_if_accepted:
            import subprocess

            script = Path(__file__).resolve().parents[2] / "ops" / "activate-model.sh"
            subprocess.run([str(script), args.version], check=True)
        print(json.dumps(result, indent=2, default=str))
    if args.command == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(
            create_app(args.models / args.version, args.data_dir),
            host=args.host,
            port=args.port,
        )
