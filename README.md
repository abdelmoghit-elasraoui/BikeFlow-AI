# BikeFlow AI

Predictive bike-share rebalancing platform for the EHTP semester innovation project.
The submitted roadmap is in [PLAN.md](PLAN.md). This first implementation session
builds the data foundation only: live station archiving, a full monthly trip audit,
station identifier matching, and a diagnostic station-time table.

See `reports/first-session/REPORT.md` (local-only, not pushed to GitHub) for measured results:
1,219,444 trips scanned across both February 2026 CSV parts, 2,130 verified active
station matches, and three successful local live polls.

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```sh
uv sync --locked --extra dev
uv run pytest -q
uv run ruff check src tests
uv run ruff format --check src tests
```

Python 3.12 and dependencies are selected by `.python-version` and `uv.lock`.
No API key is needed. `.env.example` documents optional environment overrides;
the CLI reads exported environment variables, not `.env` files automatically.

## Run and check data on your local PC

```sh
# Short validation run: one poll, prints stations/eligible/stale/raw_path.
uv run bikeflow collect --count 1 --interval 60
# Three polls, ~1 minute apart (respects feed TTL):
uv run bikeflow collect --count 3 --interval 60

# Continuous collection (stop with Ctrl-C):
uv run bikeflow collect --count 0 --interval 60
```

Check what was saved:

```sh
# Coverage summary (polls, gaps, stale/invalid counts, errors):
uv run bikeflow coverage

# Newest raw snapshot + one station row:
ls -t data/raw/gbfs/*/*/*/*.json.gz | head -1
python3 -c "import gzip,json,glob; p=sorted(glob.glob('data/raw/gbfs/*/*/*/*.json.gz'))[-1]; b=json.load(gzip.open(p,'rt')); print(p); print(list(b.keys())); print(b['station_status']['payload']['data']['stations'][0])"

# Timestamps: your fetch time vs feed time vs station time:
python3 -c "import gzip,json,glob,datetime; p=sorted(glob.glob('data/raw/gbfs/*/*/*/*.json.gz'))[-1]; b=json.load(gzip.open(p,'rt')); st=b['station_status']; print('retrieved_at:', st['retrieved_at']); print('feed last_updated:', st['payload']['last_updated']); r=st['payload']['data']['stations'][0]; print('station:', r['station_id'], 'last_reported:', r['last_reported'])"

# SQLite index (eligible=1 usable, eligible=0 closed/stale — keep but don't use):
python3 -c "import sqlite3; db=sqlite3.connect('data/observations.sqlite'); print(db.execute('SELECT id,station_count,eligible_count FROM polls ORDER BY retrieved_at DESC LIMIT 3').fetchall())"

# Tests + lint:
uv run pytest -q
uv run ruff check src tests
uv run ruff format --check src tests
```

Each successful poll stores the original discovery, metadata, and
status JSON in `data/raw/gbfs/YYYY/MM/DD/*.json.gz`. Each feed has its retrieval
time, original feed timestamp/version/TTL, and original station reporting times.
SQLite records retrievals, failure records, and predictions in
`data/observations.sqlite`; station state itself stays only in the raw
snapshots, so the database does not duplicate every station payload.
Repeated source responses are identified, not treated
as newly reported states. Errors are recorded separately; no missing observation
is fabricated. Counts, duplicate IDs, operational flags, and freshness are checked.
Closed/stale/invalid stations remain in the raw data but are not eligible for decisions.

SQLite is an initial local collection store, not the final PostgreSQL service.
Raw snapshots can be reprocessed later. Raw data, the database, environments,
and credentials are excluded from Git.

## Audit historical trips

```sh
mkdir -p data/raw/trips
curl --fail --location --retry 3 --output data/raw/trips/202602-citibike-tripdata.zip https://s3.amazonaws.com/tripdata/202602-citibike-tripdata.zip
# Substitute a collected raw snapshot path:
uv run bikeflow audit-trips data/raw/trips/202602-citibike-tripdata.zip \
  --snapshot data/raw/gbfs/YYYY/MM/DD/POLL.json.gz \
  --report-dir reports/first-session
```

The audit streams every data CSV in the ZIP in bounded chunks. It reports schemas,
row totals, timestamp range/problems, missing station IDs, coordinate problems,
and an archive SHA-256. Trip times are interpreted in `America/New_York` and
converted to UTC. Ambiguous/nonexistent DST timestamps are explicitly excluded.

Station matching tests GBFS `short_name` and `station_id`, then checks names and
coordinates within 150 metres. Ambiguous identifiers, distant coordinates,
changed names, inactive stations, and unmatched identifiers are reported for
review. Coordinates alone do not silently authorize a match.

## Session 2: multi-month targets and baseline

```sh
# Download three months (Dec 2025-Feb 2026, ~1 GB total):
for m in 202512 202601 202602; do
  curl --fail --location --retry 3 --output data/raw/trips/$m-citibike-tripdata.zip \
    https://s3.amazonaws.com/tripdata/$m-citibike-tripdata.zip
done
# Build 30/60-min Parquet targets + historical-average baseline v0:
uv run bikeflow session2 --months 202512 202601 202602
```

This reuses the verified mapping (only `matched` IDs are kept), assumes each
station operates between its first and last observed trip day, and holds out
the final 14 days for scoring. Outputs (local-only) land in
`data/processed/session2/`: partitioned Parquet `targets_30min/` and
`targets_60min/` (`year=/month=/`), `station_spans.csv`, `manifest.json`,
and `baseline_v0.json` with MAE per horizon and flow.

## Sprint 1: LightGBM models and local API

```sh
# Train 4 pooled models (30/60min x arrivals/departures) and compare to baseline v0:
uv run bikeflow train --version v1

# Serve forecasts, the ranked queue, and persisted predictions:
uv run bikeflow serve --version v1 --port 8000
```

`train` writes `data/models/v1/`: one booster per horizon/flow, `metadata.json`
(dataset hash, station codes, feature list, params) and `metrics.json` with
model vs baseline MAE on the untouched final 14 days, including the 50 busiest
stations. Features are calendar-only (station, NYC weekday/hour/slot, weekend,
day-of-year) so train and serving see the same inputs; lag features wait for
sufficient live snapshot history.

The API reads the newest collected snapshot and writes every forecast to
`predictions` in `data/observations.sqlite` before its target window, with the
model version and snapshot poll id. Endpoints: `/health`, `/freshness`,
`/stations`, `/forecasts/{station_id}?horizon=30|60`, `/queue`, `/predictions`.
Stale snapshots are flagged rather than silently served.

`trip_audit.json` and `station_mapping.csv` in your local `reports/first-session/`
contain evidence (local-only, not pushed to GitHub).
`data/processed/station_time_diagnostic.csv` contains observed 30-minute arrival
and departure bins for twenty busiest verified stations. It is a diagnostic,
not a complete training dataset: absent bins are not automatically zero-filled,
historical station operating history is unknown, and ride IDs are not deduplicated.

## Sprint 2: 13-month retrain (`v2`)

```sh
# Build 13 months of targets (Oct 2025-Oct 2026) into a separate directory:
uv run bikeflow session2 --months 202510 202511 202512 202601 202602 202603 202604 202605 202606 202607 202608 202609 202610

# Train into the same targets, new version directory:
uv run bikeflow train --version v2 --targets data/processed/v2 --months 202510 202511 202512 202601 202602 202603 202604 202605 202606 202607 202608 202609 202610
```

`v1` and `data/processed/session2/` are left untouched, so the Sprint 1
artifacts stay reproducible. `v2` adds three things the longer history made
necessary and possible:

- **L1 objective.** MAE is minimised by the conditional median, so the model
  is trained with `regression_l1` instead of LightGBM's default L2. Training
  with L2 while scoring with L1 capped v2 at the per-key mean baseline.
- **Additive per-key offset.** Each target is centred on the train-only
  (station, weekday, slot) mean, so 31-leaf trees learn corrections rather
  than re-deriving a 715k-key lookup table. The table ships as
  `{horizon}min_{flow}_base.npy` and the API adds it back.
- **Explicit unknown station code.** `station_codes` also carries live-ID
  bridges, so its length is not the trained category count. `metadata.json`
  now records `unknown_station_code` and the offset table covers it.

The split is chronological: train before 2026-10-06, validation 6-19 October,
untouched test 20 October-2 November.

## Sprint 2: hourly weather (`v3`)

```sh
# Cache 13 months of archived hourly forecasts (Open-Meteo, no key):
uv run bikeflow weather-fetch --start 2025-10-01 --end 2026-11-03

# Train with the weather columns joined before the split:
uv run bikeflow train --version v3 --targets data/processed/v2 --months 202510 202511 202512 202601 202602 202603 202604 202605 202606 202607 202608 202609 202610 --weather

# Archive the live forecast for serving (run by a systemd timer every 30 min):
uv run bikeflow weather-collect
```

Training reads the **historical forecast** API, so it sees what a forecaster
knew at issue time rather than the weather that was later observed. Serving
reads `data/weather/live_forecast.parquet`, written by the timer; the API makes
no external call on the request path, and missing hours stay empty (LightGBM
handles missing values). `metadata.json` records the weather source, variables,
cache path and a digest of the weather frame.

## Sprint 2: feature groups (`v4`)

```sh
# Groups: calendar, weather, holiday, station. Median offset, calibrated on validation.
uv run bikeflow train --version v4 --targets data/processed/v2 --months 202510 202511 202512 202601 202602 202603 202604 202605 202606 202607 202608 202609 202610 --feature-groups calendar weather holiday station --weather-cache data/raw/weather_ext --offset median
```

The group list is stored in `metadata.json` and the API rebuilds the same matrix
at serving, so a model can never be fed a different feature set than it was
trained on. `--trees`, `--offset mean|median` and `--no-calibration` control the
rest.

## Sprint 2: live-state features and the correction model

```sh
# Build live-state features from archived snapshots (one row per station/window):
uv run bikeflow live-features --version v2 --start 2026-11-12 --end 2026-12-01 --horizon 30 --out data/processed/live_30min.parquet

# Fit the additive correction on the overlap with the trip archive:
uv run bikeflow train-live --version v2 --live data/processed/live_30min.parquet --horizon 30 --flow departures
```

The correction is additive on top of the calendar forecast and sees the
station's current bikes, docks, capacity, ratios and renting flag. It is only
loaded by the API when `live_metrics.json` marks it `enabled`, which happens
only if the blend beats the calendar forecast on a chronological holdout inside
the overlap.

The migrated snapshots on the host's second disk (`/data/gbfs`) overlap the trip
archive on 16-24 October, which is enough to train and test the correction. On
that holdout it improves every flow by 7.8-12.6%, but it is deployed
**disabled**: an ablation and a snapshot-flow proxy show the gain is a seasonal
level recalibration that would push November forecasts further above an already
high calendar forecast. The November trip archive is what makes it transferable.



## Sprint 2: PostgreSQL, retention and the dashboard

```sh
# Storage backend is chosen by one environment variable. Unset -> SQLite in data/.
export BIKEFLOW_DATABASE_URL="postgresql://bikeflow:<password>@127.0.0.1:5432/bikeflow"
export BIKEFLOW_PREDICTIONS_RETENTION_DAYS=30

# Copy polls, errors and predictions from a SQLite file into any store URL:
uv run bikeflow migrate-store --sqlite data/observations.sqlite --to "$BIKEFLOW_DATABASE_URL"

# Delete predictions past the retention period (raw snapshots are never pruned):
uv run bikeflow prune-predictions --days 30
```

Predictions are deduplicated on (snapshot, target window, horizon, station,
model). The bulk endpoints (`/map`, `/queue`) log the first call per target
window and serve later calls in the same window without logging again, so a
60-second dashboard poll cannot grow the table without bound.

### Dashboard

React + Vite + Leaflet, served by the API at `/dashboard/` when built:

```sh
cd dashboard && npm install && npm run dev    # dev server, proxies the API to 127.0.0.1:8000
cd dashboard && npm run build                 # production bundle in dashboard/dist
uv run bikeflow serve --version v5 --port 8000  # serves the built bundle at /dashboard/
```

Risk scoring is stochastic and capacity-aware: forecast departures and arrivals
are Poisson counts, the net change is Skellam, `risk_score` is the expected
number of blocked departures plus blocked arrivals in the window, and the
suggested move is `round(service-level target) − current bikes`, where the
target is the centre of the 95% Poisson service range (a station with active
slots below half its capacity is `degraded` / `inspect`). Priority is
`risk_score + |move| / active slots`. The dashboard shows the
station map coloured normal / warning / critical / degraded / unavailable, the ranked queue with recommendation and suggested quantity,
station detail with both horizons (departures, arrivals, expected state, model
version, issued and target timestamps, assumptions), 60-minute availability
sparkline, loading / stale / unavailable / fallback-model states, and a recorded
replay mode with an explicit REPLAY banner. New API endpoints:
`/map`, `/stations/{id}`, `/stations/{id}/history`, `/replay`, and
`/replay/{poll_id}`.

## Sprint 3: evaluation, live state, decision models and new features

### Rolling-origin and warning evaluation

```sh
# Six chronological folds; variants JSON controls feature groups/shrinkage/Poisson/ablation:
uv run bikeflow rolling-eval --targets data/processed/v3 \
  --variants reports/session-8/rolling_variants.json --folds 6 \
  --weather-cache data/raw/weather_ext --area data/static/station_area_features.csv \
  --events data/events/nyc_events.csv --out reports/session-8/rolling_eval.json

# Score warning precision/recall/top-K/lift/calibration against archived snapshots:
uv run bikeflow warning-eval --models data/models --version v5 --data-dir data \
  --start 2026-11-04 --end 2026-12-01 --horizon 30 --sample-minutes 10 \
  --weather-cache data/raw/weather_ext --out reports/session-8/warning_eval_30min.json
uv run bikeflow warning-lead-eval --models data/models --version v5 --data-dir data \
  --start 2026-11-10 --end 2026-11-12 --horizon 30 --lead-times 30 60 120

# Withheld-station (brand-new station) evaluation:
uv run bikeflow cold-start-eval --targets data/processed/v3 --holdout-fraction 0.15 \
  --weather-cache data/raw/weather_ext --area data/static/station_area_features.csv \
  --events data/events/nyc_events.csv --out reports/session-8/cold_start.json
```

Warning evaluation reads archived GBFS snapshots directly: each target window's
issue state is the last snapshot before the window, and `went_empty`/`went_full`
are observed from sampled snapshots inside the window. It reports flag
precision/recall/F1, probability calibration (`mean_p_empty`, `mean_p_full` vs
event rates), per-window top-K precision/recall/lift for priority, P(empty),
P(full), and a naive current-imbalance baseline.

### November overlap and live-state retrain

```sh
# Add 202611 to the existing 13-month targets without rescanning old months:
uv run bikeflow extend-targets --previous data/processed/v2 \
  --archive data/raw/trips/202611-citibike-tripdata.zip --month 202611 --out data/processed/v3

# Build live features from archived snapshots (on the VPS where raw snapshots live):
uv run bikeflow live-features --version v5 --start 2026-11-04 --end 2026-12-01 \
  --horizon 30 --out data/processed/live_nov_30min.parquet
uv run bikeflow live-features --version v5 --start 2026-11-04 --end 2026-12-01 \
  --horizon 60 --out data/processed/live_nov_60min.parquet
# Concatenate October 16-24 and November live files, then retrain and gate:
uv run bikeflow train-live --version v5_nov_live --targets data/processed/v3 \
  --live data/processed/live_2026_10-11_30min.parquet --horizon 30 --flow departures \
  --weather-cache data/raw/weather_ext
```

The live feature set now includes `is_empty` and `is_full` at issue time in
addition to bikes, docks, capacity, ratios and renting flag. November gives
3.58M labelled 30-minute live rows (up from 0.87M); the November holdout gate
result is in `reports/session-8/REPORT.md`.

### Poisson decision models, shrinkage bins and new feature groups

```sh
# Calendar/weather groups as before, plus Poisson mean models for scoring,
# per-hour or per-busy-quantile validation shrinkage, and tuning knobs:
uv run bikeflow train --version v6 --targets data/processed/v3 \
  --months 202510 202511 202512 202601 202602 202603 202604 202605 202606 202607 202608 202609 202610 202611 \
  --feature-groups calendar weather holiday station area daylight school events \
  --weather-cache data/raw/weather_ext --offset median --shrinkage hour --poisson \
  --area data/static/station_area_features.csv --events data/events/nyc_events.csv \
  --trees 1200 --num-leaves 31 --min-child-samples 40 --colsample 0.9 --learning-rate 0.05

# Static neighbourhood features from free, keyless sources (PLUTO, Census ACS,
# LEHD LODES, TIGER gazetteer, OpenStreetMap via Overpass):
uv run bikeflow static-features --out data/static/station_area_features.csv

# Major-venue sports schedule (ESPN public JSON; concerts are not in this feed):
uv run bikeflow events-fetch --out data/events/nyc_events.csv
```

When `--poisson` is used, `metadata.json` records `decision_model`; the API
serves the Poisson mean boosters to the scoring layer (risk, probabilities,
targets) while the L1 boosters remain the MAE reporting models. Legacy model
directories without `decision_model` keep serving L1 unchanged. New feature
groups are optional (`daylight` 4, `school` 2, `area` 10, `events` 3) and old
`v5` metadata still rebuilds the same 27-column matrix.

### Sprint 3 security and robustness

```sh
# Generate a signing secret and password hashes (never store plaintext passwords):
uv run bikeflow generate-secret
uv run bikeflow hash-password

# Configure the API host environment (mode 600, never commit):
# BIKEFLOW_AUTH_REQUIRED=1
# BIKEFLOW_JWT_SECRET=<48+ chars>
# BIKEFLOW_USERS_FILE=/etc/bikeflow-users.json
# BIKEFLOW_RATE_LIMIT_PER_MINUTE=120
# BIKEFLOW_AUTH_RATE_LIMIT_PER_MINUTE=10

# Login and call a protected route:
TOKEN=$(curl -s -X POST localhost:8000/auth/token -H 'Content-Type: application/json'   -d '{"username":"operator","password":"<password>"}' | python3 -c 'import sys,json; print(json.load(sys.stdin)["access_token"])')
curl -s -H "Authorization: Bearer $TOKEN" 'localhost:8000/queue?horizon=30&limit=5'
```

- Roles: `operator`/`admin` protect `/stations*`, `/forecasts/*`, `/queue`,
  `/map`, `/replay*`, `/auth/me`; `admin` additionally protects `/predictions`
  and `/admin/summary`. `/health`, `/freshness`, `/auth/token`, `/docs` and the
  dashboard login page are public. The React dashboard has a sign-in screen and
  sends the bearer token on every API call.
- Password hashing is PBKDF2-HMAC-SHA256 (>= 100,000 iterations); users files
  must be mode 600 and plaintext password fields are rejected. Tokens are HS256
  JWTs (stdlib implementation, no extra dependency); the API fails closed if
  auth is required and the secret/users configuration is missing or insecure.
- Input validation: typed/pattern/length/bounds checks on every path/query/body
  parameter; malformed requests return 422; missing snapshots return 503 with
  explicit unavailable state.
- Rate limits: per-client sliding window (default 120/min; `/auth/token` 10/min
  separate bucket) with `Retry-After` and `X-RateLimit-*` headers.
- Inference failure fallback: if any booster/decision/live correction raises or
  returns non-finite values, the API serves the historical per-key baseline
  table, sets `model_fallback: true`, and keeps `/health` honest; missing or
  corrupt snapshots return 503 rather than fabricated observations.
- Local development/tests only: `BIKEFLOW_AUTH_REQUIRED=0` disables auth; the
  default is enabled and production must configure the secret and users file.
- Feed/weather validation: station information coordinates/capacity/schema,
  status counts/flags/timestamps, stale-feed/station flags, weather payload
  shape/timestamps/ranges; retries on transient HTTP failures.
- Robustness tests cover missing/corrupt snapshots, inference failures, closed
  and new/removed stations, capacity changes, duplicate ingestion, stale feeds,
  DST/window boundaries, leakage checks and quantity bounds.

Store an evaluation summary in the configured backend for audit:
`uv run bikeflow record-evaluation --name warning_eval_30min --file reports/sprint3/warning_eval_30min.json`.

Sprint 3 completion report and the Sprint 1–3 plan compliance matrix:
`reports/sprint3/REPORT.md`; commands: `reports/sprint3/VERIFICATION.txt`.

## Sprint 4: deployment, CI/CD, Docker and MLOps

```sh
# Production image + stack (required env: POSTGRES_PASSWORD, BIKEFLOW_JWT_SECRET, BIKEFLOW_USERS_JSON)
cp .env.docker.example .env.docker
docker compose --env-file .env.docker config --quiet
docker compose --env-file .env.docker up -d --build
# Optional jobs and orchestration profiles:
docker compose --env-file .env.docker --profile jobs run --rm trainer
docker compose --env-file .env.docker --profile mlops up -d mlflow airflow

# Backups (database + models + reports + checksums; raw snapshots opt-in):
BIKEFLOW_BACKUP_RAW=0 ops/backup.sh
# Drift check, experiment record, promotion gate:
uv run bikeflow drift-check --out data/drift_latest.json
uv run bikeflow log-experiment --version v5
uv run bikeflow promotion-gate --candidate v5 --active v4 --targets data/processed/v3 \
  --start 2026-11-18 --end 2026-12-02 --out reports/sprint4/promotion.json
```

- **CI/CD:** `.github/workflows/checks.yml` runs Python tests/lint, dashboard
  build, Compose validation and Docker image build/smoke; `.github/workflows/
  deploy.yml` builds the dashboard, syncs the VPS to `origin/main`, copies
  `dashboard/dist`, restarts services and verifies `/health` and `/dashboard/`
  using GitHub repository secrets (no secrets in Git).
- **Public access:** the VPS is behind provider NAT that does not forward
  80/443, so a Cloudflare quick tunnel (`ops/bikeflow-public.service`) provides
  HTTPS public access to the authenticated API/dashboard; for a permanent
  domain use a named tunnel or provider port-forward/reverse proxy with TLS.
- **Active model & rollback:** `ops/bikeflow-api.service` reads
  `/srv/bikeflow/data/active_model` (default `v5`); `ops/activate-model.sh
  <version>` validates artifacts, switches atomically and restarts; previous
  version is stored in `data/previous_model`.
- **MLOps:** `reports/experiments/<version>.json` records params, dataset hash,
  metrics and artifact hashes (optional MLflow logging when
  `BIKEFLOW_MLFLOW_TRACKING_URI` is set); promotion gate compares candidate vs
  active on identical recent chronological rows (overall improvement, slice and
  busy50 regression caps, finite/valid outputs) and writes a versioned report +
  evaluation record; drift checks cover freshness, station drops, stale/invalid
  rates and weather archive age.
- **Backups:** `ops/backup.sh` + `ops/bikeflow-backup.timer`; verified restore
  into a temporary PostgreSQL database; raw archive backup is opt-in because
  of size and needs an object-storage remote (`BIKEFLOW_BACKUP_REMOTE`).
- Full detail: `reports/sprint4/REPORT.md`; commands: `reports/sprint4/VERIFICATION.txt`.

## Data sources and interpretation

- [Citi Bike trip data and data-use policy](https://citibikenyc.com/system-data)
- [Monthly trip archive](https://s3.amazonaws.com/tripdata/index.html)
- [Citi Bike GBFS discovery](https://gbfs.citibikenyc.com/gbfs/gbfs.json)

Trip records provide arrivals/departures; availability snapshots provide station
state. Net inventory changes do not identify separate trip flows. Staff servicing
trips are excluded from the public trip data. Evaluate flow forecasts against trip
records and station warnings against archived states. Current metadata is not proof
of a station's historical capacity or activity.
