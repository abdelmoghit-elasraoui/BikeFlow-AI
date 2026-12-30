# MLOps loop completion (30 December 2026)

Branch: `feat/forecast-risk-separation` (includes `bdbc357` forecast/risk separation).
Production remains on `v5`, systemd services, and the accepted lightweight
experiment registry.

## 1. Scheduled outcome matching and evaluation

Implemented `src/bikeflow/mlops.py` and the `bikeflow mlops-cycle` CLI:

- `--evaluate-only` checks S3 for the next monthly
  `YYYYMM-citibike-tripdata.zip`. When present it downloads with progress
  logging, extends targets incrementally to the next `vN` (generalised
  `extend_targets` spillover handling for any month), and fetches weather
  cache months.
- Evaluates the active model on the new month's last 14 days
  (`monthly_flow_eval_<month>_<active>.json`) and stores the result in the
  `evaluations` table.
- Matches stored prediction rows (`predictions_between`) to newly released trip
  labels using the live-to-trip station mapping, computes matched-row
  coverage/MAE/bias per horizon/model, writes
  `monthly_prediction_outcomes_<month>.json` and stores the evaluation.
- Reads `data/drift_latest.json` and writes `data/mlops/state.json` with
  `fresh_labels`, `drift_status`, `monitoring_warrants_retrain`,
  `trigger_signature`, `last_trigger_signature`, `retrain_required`,
  `gate_window`, active/candidate version and evidence paths. Persistent drift
  or unhandled triggers are de-duplicated until handled, so the daily check
  does not retrain every day.
- Added `ops/bikeflow-mlops.service` + `.timer` running this lightweight check
  daily at 05:30 UTC on the VPS (after the 04:05 drift timer).

## 2. Triggered candidate training and promotion gate

- `bikeflow mlops-cycle` (without `--evaluate-only`) reads state and trains
  only when fresh labels or a new monitoring alert requires it:
  - selected recipe: feature groups `calendar/weather/station`, median offset,
    busy shrinkage, 63 leaves, min child 80, colsample 0.8, calibrated Poisson,
    configurable tree cap (default 1,200).
  - writes an experiment record (`reports/experiments/<candidate>.json`,
    PostgreSQL `evaluations`, and MLflow when configured).
  - executes the identical-row forecast promotion gate on the recent
    chronological gate window (and requires the risk gate when
    `--candidate-risk-file/--active-risk-file` are supplied).
  - never auto-activates unless `--activate-if-accepted` is explicitly passed.
  - drift alone triggers candidate training but cannot bypass the promotion
    gate.
- Compose `trainer` profile (`--profile jobs`) runs `mlops-cycle`.
- Airflow DAG `dags/bikeflow_mlops.py` schedules `mlops_evaluate_outcomes`
  then `mlops_retrain_and_promotion_gate` daily at 05:30 UTC; updated
  `dags/bikeflow_daily.py` to drift + prune and Airflow image mount setup.
- Test coverage in `tests/test_mlops.py`: month helpers, S3 check/download,
  prediction-to-label matching, no-label/drift trigger state, fresh archive
  extension/evaluation path, triggered training + promotion gate, and MLflow
  REST logging.

## 3. MLflow tracking and accepted lightweight registry

- Primary production registry (accepted for the 3 GB VPS): versioned JSON
  experiment records in `reports/experiments/` plus PostgreSQL/SQLite
  `evaluations` rows written by `bikeflow log-experiment`.
- Real MLflow tracking is implemented without requiring the MLflow Python
  package: `log_to_mlflow_rest` calls MLflow's REST API to find/create the
  `bikeflow` experiment, create a run, log params, metrics, tags and artifact
  SHA-256 tags, and mark the run `FINISHED`. Enabled by
  `--mlflow-uri` / `BIKEFLOW_MLFLOW_TRACKING_URI`.
- Verified against the Compose `mlflow` profile (evidence below).

## 4. Airflow/MLflow Compose profiles and full-stack Docker verification

- Production stays on systemd because the VPS has 2 vCPU / 3 GB RAM; full
  training, Airflow and MLflow run via the packaged Compose profiles on a
  larger host (documented in `ops/ubuntu-host.md` and
  `docs/PROJECT_GUIDE.md`).
- Added `ops/verify-compose.sh` to verify the full stack locally:
  postgres, api, collector, weather, prune, MLflow, Airflow, the trainer
  profile smoke, MLflow experiment logging through the API container, Airflow
  DAG listing and both MLOps Airflow tasks.
- **Verified 30 Dec 2026:** full stack passed end-to-end (exit 0):
  - API `/health` ok `model_version=v5`, `storage=postgres`, `has_snapshot=true`;
    `/dashboard/` HTTP 200.
  - MLflow HTTP 200; `bikeflow log-experiment --version v5 --mlflow-uri
    http://mlflow:5000` created experiment `bikeflow` and run
    `3006394e596f46e483995ff21a18b011`.
  - Trainer profile smoke ran `mlops-cycle` (no 202612 labels yet → clean no-op,
    exit 0).
  - Airflow displayed `bikeflow_daily` and `bikeflow_mlops`; both MLOps tasks
    executed successfully (`mlops_evaluate_outcomes`, then
    `mlops_retrain_and_promotion_gate` logged no retrain trigger).
  - Fixed issues found by verification: Postgres 18 volume path
    (`/var/lib/postgresql`), Airflow standalone executor (`SequentialExecutor`
    with SQLite), and disabled inherited API healthchecks on non-API services.
- Full verification evidence: `reports/mlops/COMPOSE_VERIFICATION.txt`.

## 5. Automated tests

- `pytest -q -W ignore::DeprecationWarning`: **114 passed, 7 skipped**.
- `ruff check src tests` and `ruff format --check src tests`: clean.
- Compose config validation passes with required vars.
