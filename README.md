# BikeFlow AI

Local-first, CPU-only Citi Bike NYC short-horizon forecasting and rebalancing decision support.
BikeFlow predicts 30- and 60-minute departures and arrivals per station, combines forecasts with live
GBFS inventory to score shortage/surplus risk and recommend capacity-aware bike moves, and serves an
authenticated FastAPI API and React/Leaflet dispatcher dashboard.

- **Repository:** `abdelmoghit-elasraoui/BikeFlow-AI`
- **Public dashboard (Cloudflare quick tunnel, ephemeral):** https://ward-bargain-enabled-repeated.trycloudflare.com/dashboard/
- **Current production model:** `v8` (`v5` flow model + calibrated failure-risk bundle; `data/active_model` on VPS)
- **Current status:** Sprints 1–4 complete and deployed; forecast/risk separation, v6/v7 evaluation, scheduled MLOps loop, MLflow REST logging, full-stack Compose verification and v8 failure-risk bundle accepted by a 14-day real-snapshot gate and activated on 30 December 2026.

## Current status

| Area | Status |
| --- | --- |
| Sprint 1 — data foundation, pooled LightGBM models, API, scoring, prediction logging | Complete |
| Sprint 2 — 13-month data/weather, models v2–v5, PostgreSQL, React dashboard/replay, live correction | Complete |
| Sprint 3 — robustness, JWT auth/roles, validation/rate limits, warning/inventory/lead-time evaluation | Complete and deployed |
| Sprint 4 — Docker/Compose, GitHub Actions CI/CD, public tunnel, live tile proxy, backups, drift, promotion gate, rollback | Complete and deployed |
| Post-Sprint-4 — forecast/risk separation, calibrated Poisson, rolling evaluation, v6/v7 candidates | Complete; v6/v7 rejected by forecast gate |
| v8 failure risk — calibrated 30/60 min new-empty/full models, 4h outage severity, queue split, 14-day gate | Accepted and deployed (`v5` flow + failure bundle) |
| MLOps loop — monthly label check, outcome matching, triggered retrain + promotion gate, MLflow REST, Airflow/Compose profiles | Complete |
| December 2026 final labels / 15-month v4 retrain | Pending archive release (expected mid-January 2027) |

## Architecture

```text
Citi Bike GBFS (60 s collector) ──► raw gzip snapshots (/data/bikeflow_raw/gbfs)
                                          │
                                          ├─► API station state / replay / risk scoring
                                          └─► live-state features (VPS snapshots)

Monthly Citi Bike trip archives ──► audited targets (30/60 min Parquet) + weather forecast caches
                                          │
                                          ▼
                              Four pooled LightGBM models per version
                              L1 point forecast + calibrated Poisson risk rate
                                          │
                                          ▼
FastAPI (127.0.0.1:8000) ── JWT auth/roles, validation, rate limits, fallback, prediction log
      │                                  │
      ├─► PostgreSQL index (polls/errors/predictions/evaluations) or SQLite fallback
      ├─► React/Vite/Leaflet dashboard + recorded replay + live OSM tiles via /tiles proxy
      └─► Cloudflare quick tunnel (HTTPS) ──► public dashboard

Ops: systemd services/timers, backups + SHA-256 + restore drill, drift check, MLOps monthly check,
     GitHub Actions checks/deploy, Docker Compose profiles (postgres/api/collector/weather/prune/
     trainer/MLflow/Airflow), MLflow REST experiment tracking, promotion gate + rollback script.
```

## Data foundation

- **Live GBFS:** discovery + validation + collector with retries, raw gzip archive, poll/error index,
  repeated-source detection; continuous polling every 60 seconds on the VPS.
- **Historical trips:** monthly Citi Bike archives audited with SHA-256, schema and row checks; 2,130
  matched stations verified by ID/name/coordinates; UTC + `America/New_York` DST handling; partitioned
  Parquet 30/60-minute targets with explicit eligibility flags.
- **Weather:** cached Open-Meteo historical **forecast** runs (no look-ahead) for training; live forecast
  archive every 30 minutes for serving.
- **Current targets:** `data/processed/v3` — 14 months (Oct 2025–Nov 2026), 43,335,120 30-minute rows and
  21,667,560 60-minute rows; December 2026 will extend to `v4` when released.

## Models and decision layer

Model history (all comparisons on chronological held-out rows against the historical-average baseline):

| Version | Changes | Result |
| --- | --- | --- |
| `v1` | 3-month pooled LightGBM (30/60 min × dep/arr) | first vertical slice |
| `v2` | 13 months, L1 objective, per-key mean offset | first full-history model |
| `v3` | + 15 hourly weather features | 60m gap closed |
| `v4` | holidays, station context, median offset, calibration | 60m improved further |
| `v5` | 1,200 trees; flow model kept inside **v8** | 30m dep/arr `0.8659/0.8615` vs baseline `0.8958/0.8974`; 60m `1.3892/1.3941` vs `1.4682/1.4763` |
| `v6` | 14 months (`v3`), busy shrinkage, Poisson decision models | rejected by gate |
| `v7` | no-holiday tuned 2,000-tree candidate + calibrated Poisson + live corrections | rejected narrowly by forecast gate; risk gate accepted on Nov sample; local artifacts only |
| `v8` | `v5` flow + six calibrated failure classifiers (30/60 min empty/full/any) + 4h outage severity, 85 snapshot/live/e-bike/history/context/calendar/weather features | **deployed**; 14-day VPS held-out gate accepted: P@20 `0.528/0.633` vs boundary `0.445/0.533`, calibration bias `+0.001/-0.001` |

- **Point forecast:** L1 median model is the dispatcher-facing forecast and the forecast MAE gate metric.
- **Risk layer:** calibrated Poisson mean rates (validation-only mean-ratio scale) drive `p_empty`,
  `p_full`, expected blocked trips, capacity targets and move quantities.
- **Failure-risk layer (v8):** separate calibrated LightGBM bundle scores currently working stations for
  `new_empty`, `new_full` and `new_any` at 30/60 min plus `expected_outage_minutes_4h`. The queue separates
  `about_to_fail` working stations from `already_failed` stations; `/health` exposes
  `failure_model_loaded`. Promotion requires a 14-day held-out gate (P@20 ≥0.40, ≥+5pp over
  closest-to-boundary, |calibration bias| ≤0.03 at both horizons).
- **Live-state correction:** additive model on L1 forecast, trained on archived GBFS snapshot/trip
  overlap; enabled only when validation improvement ≥0.5% and ≥50% windows improved.
- **Promotion gate:** identical-row recent chronological validation; requires overall improvement, no
  slice regression beyond 0.5%, no busy-50 regression beyond 2%, valid outputs. Separate `risk-gate`
  checks warning precision/recall/calibration/inventory MAE.
- **Rollback:** `/srv/bikeflow/data/active_model` + `ops/activate-model.sh`; rollback drill `v5→v4→v5`
  verified.

## Security and reliability

- JWT HS256 authentication (`sub`, `role`, `iat`, `exp`, `jti`), operator/admin roles, dashboard login,
  PBKDF2-HMAC-SHA256 password hashes (260k iterations), fail-closed env configuration, no secrets in Git.
- Per-client rate limits: 120/min API, 10/min `/auth/token`, separate `/tiles` bucket; input validation;
  security headers; explicit fallback/unavailable behaviour; feed/weather validation.
- Reproducible tests: `uv run pytest -q` — **120 passed, 7 skipped** (Postgres-env store tests);
  `uv run ruff check src tests` and `uv run ruff format --check src tests` pass.
- Full security documentation is maintained locally in `security.md`; deployment controls are documented
  in `ops/ubuntu-host.md`.

## Quick start (local laptop)

Requires Python 3.12 with [uv](https://docs.astral.sh/uv/getting-started/installation/) and Node 20 for
the dashboard.

```sh
uv sync --locked --extra dev
uv run pytest -q
uv run ruff check src tests
uv run ruff format --check src tests

cd dashboard && npm ci && npm run build && cd ..
uv run bikeflow serve --version v5 --port 8000
# open http://127.0.0.1:8000/dashboard/
```

No API keys are needed. `.env.example` documents optional environment overrides; the CLI reads exported
environment variables, not `.env` files automatically. Data and models are local/gitignored.

## Reproduce data and training

```sh
# Monthly trip archives (example range; see docs/PROJECT_GUIDE.md for full commands)
for m in 202510 202511 202512 202601 202602 202603 202604 202605 202606 202607 202608 202609 202610; do
  curl --fail --location --retry 3 --output data/raw/trips/$m-citibike-tripdata.zip \
    https://s3.amazonaws.com/tripdata/$m-citibike-tripdata.zip
done

# Build 13-month targets and baseline v0
uv run bikeflow session2 --months 202510 202511 202512 202601 202602 202603 202604 202605 202606 202607 202608 202609 202610 --out data/processed/v2

# Extend with November 2026 archive to 14 months
uv run bikeflow extend-targets --previous data/processed/v2 --archive data/raw/trips/202611-citibike-tripdata.zip --month 202611 --out data/processed/v3

# Weather caches
uv run bikeflow weather-fetch --start 2025-10-01 --end 2026-12-31 --cache data/raw/weather_ext

# Train current production recipe (v5)
uv run bikeflow train --version v5 --targets data/processed/v2 --months 202510 202511 202512 202601 202602 202603 202604 202605 202606 202607 202608 202609 202610 --feature-groups calendar weather holiday station --weather-cache data/raw/weather_ext --offset median --trees 1200

# v8 failure-risk bundle (keeps v5 flow artifacts; real raw snapshots only)
uv run bikeflow --data-dir data failure-train --models data/models --version v8 \
  --base-flow-version v5 --start "2026-11-10 00:00" --end "2026-11-10 15:45" \
  --issue-step 15 --weather-cache data/raw/weather_ext

# Multi-week evaluation with bounded memory (one day at a time on the VPS)
uv run bikeflow --data-dir data failure-eval --models data/models --version v8 \
  --start "2026-11-12 00:00" --end "2026-11-26 00:00" --issue-step 15 \
  --weather-cache data/raw/weather_ext --chunk-days 1 \
  --out reports/v8/failure_eval_multiday_nov12_nov25.json
uv run bikeflow failure-gate --report-file reports/v8/failure_eval_multiday_nov12_nov25.json \
  --out reports/v8/failure_gate.json

# Full details: docs/PROJECT_GUIDE.md, reports/v7/REPORT.md, reports/v8/REPORT.md
```

## MLOps loop

- `bikeflow mlops-cycle --evaluate-only` (daily at 05:30 UTC via `ops/bikeflow-mlops.timer` on VPS):
  checks S3 for next monthly trip archive, downloads/extends targets, evaluates active model on new
  labels, matches stored predictions to new trip labels, reads drift state, writes
  `data/mlops/state.json`.
- `bikeflow mlops-cycle` (Compose `trainer` profile / Airflow `bikeflow_mlops` DAG): conditionally
  trains the next candidate with the validated recipe, logs experiment (JSON + PostgreSQL + MLflow
  when configured), runs promotion gate; activation only with explicit `--activate-if-accepted`.
- Systemd units: `bikeflow-mlops.service` + `.timer`, plus collector, API, public tunnel, weather,
  prune, backup and drift timers.
- **MLflow:** optional Compose `mlflow` profile; `bikeflow log-experiment --version v5 --mlflow-uri
  http://127.0.0.1:5000` logs params/metrics/tags/artifact SHA-256 tags via MLflow REST. The lightweight
  JSON/PostgreSQL registry is the accepted production registry for the 3 GB VPS; production stays on
  systemd while Compose Airflow/MLflow profiles run on a larger host. Full-stack verification:
  `COMPOSE_ENV_FILE=.env.docker ops/verify-compose.sh` (evidence in `reports/mlops/`).

## Operations and deployment

- **VPS:** Sydney Ubuntu host, 2 vCPU / 3 GB RAM; API bound `127.0.0.1:8000`, PostgreSQL bound
  `127.0.0.1:5432`; public HTTPS via Cloudflare quick tunnel (`bikeflow-public.service`) because
  provider NAT blocks inbound 80/443 (Caddy disabled).
- **CI/CD:** GitHub Actions `checks.yml` (Python/lint/tests, dashboard build, Compose config, Docker
  image build + smoke) and `deploy.yml` (on push main: builds dashboard, resets VPS to `origin/main`,
  syncs dist, restarts services, verifies `/health` + `/dashboard/`) using encrypted secrets.
- **Backups:** `ops/backup.sh` + daily timer: PostgreSQL custom dump, models/reports/manifests,
  `SHA256SUMS`, optional rclone/S3; verified off-host copy and restore drill (79,715 polls / 17,332
  predictions restored). Raw snapshots remain opt-in due size.
- **Drift:** `bikeflow drift-check` + daily timer; checks poll freshness, station count drop,
  stale/invalid rates, weather archive age; stores `evaluations`.
- **Live tiles:** `/tiles/{z}/{x}/{y}.png` same-origin cached OSM proxy with fallback mirror and
  server-side User-Agent.
- **Runbooks:** `ops/ubuntu-host.md` (deployment, security, tunnel, backups, drift, MLOps,
  activation/rollback).

## Documentation index

- `PLAN.md` — original sprint plan and requirements.
- `road_so_far.md` — chronological project history through Sprint 4.
- `docs/PROJECT_GUIDE.md` — architecture, status, reference and reproduction guide.
- `reports/sprint1/REPORT.md`, `reports/sprint2/REPORT.md`, `reports/sprint3/REPORT.md`,
  `reports/sprint4/REPORT.md` — sprint evidence and metrics.
- `reports/session-7/REPORT.md`, `reports/session-8/REPORT.md` — dashboard integration and Sprint 2/3
  modelling/session evidence.
- `reports/v7/REPORT.md` — forecast/risk separation, rolling evaluation, v6/v7 results and live
  correction.
- `reports/v8/REPORT.md` — v8 failure-risk models, 14-day VPS held-out gate, local holdout, duration
  severity and serving/deployment evidence.
- `reports/mlops/REPORT.md`, `reports/mlops/COMPOSE_VERIFICATION.txt` — MLOps loop, MLflow and
  full-stack Compose verification.
- `ops/ubuntu-host.md` — VPS operations and runbooks.

## Known limits / next steps

- December 2026 trip archive is not published yet (expected mid-January 2027); final 15-month `v4`
  candidate and untouched December risk gate await it.
- `v6` and `v7` were rejected by the forecast gate; production keeps the `v5` flow recipe inside `v8`.
- v8 failure models were trained on the available local raw window (10 Nov morning) and validated on
  14 held-out VPS days (12–25 Nov); scheduled failure-bundle retraining over a wider snapshot window is
  a follow-up. Serving horizons are 30/60 min; archived warning lead-time evaluation still covers 120 min.
- Quick tunnel URL is ephemeral; raw GBFS archive off-host backup awaits object-storage credentials.
- Local-only detailed reports: `full_report_sp123.md`, `full_project_report.md`, `security.md`.
