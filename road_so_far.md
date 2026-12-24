# BikeFlow AI — the road so far

_State as of 16 December 2026, after Sprint 2 was merged into `main`._

A complete record of what was built, measured, deployed and learned from the
first session to the current `v5` deployment. It is a narrative companion to the
per-sprint reports in `reports/` and the reference guide in
`docs/PROJECT_GUIDE.md`. **Part 0 below is the standing reference description**
(project, tools, architecture, production readiness); Parts 1–14 are the dated
record of how it got here.

---

# Part 0 — Project reference

_Added 16 December 2026. This is the standing description of the project: what
it is, what it does, how, what it runs on, every tool and why, the full
architecture, and production readiness. Parts 1–14 below are the dated record of
how it got here._

## 0.1 What BikeFlow AI is

BikeFlow AI is a local, CPU-only forecasting and decision-support system for
Citi Bike NYC. It predicts how many bikes will leave and arrive at each station
in the next 30 and 60 minutes, combines those flows with live station state,
and turns them into a ranked rebalancing queue: which stations need bikes added,
which need bikes removed, which are full, empty or disabled, and by how many
bikes.

It is built for dispatchers who decide where to send rebalancing vans, and for a
semester project with hard constraints: no paid or black-box AI services, models
trained locally on an ordinary laptop (8 GB RAM), evaluated on held-out data,
and exported as standalone artifacts.

| Question | Answer |
| --- | --- |
| Domain | Citi Bike NYC station rebalancing |
| Predictions | departures and arrivals, 30 and 60 minutes ahead, per station |
| Output | ranked queue with risk, suggested bike move, target, recommendation |
| Users | dispatchers / operators (dashboard + JSON API) |
| Data | 13 months of trips (50,472,470 rows), live GBFS every 60 s, hourly weather |
| Models | four pooled LightGBM models (`v5`), 27 features each |
| Decision layer | Poisson/Skellam expected blocked trips + capacity-based target |
| Storage | PostgreSQL 18 in production, SQLite fallback; raw snapshots as gzip files |
| Interface | FastAPI JSON API + React/Leaflet dashboard by the same host |
| Tests | 62 automated tests, plus 11 PostgreSQL store tests with a test server |

## 0.2 What it does

1. **Forecasts flow.** For every eligible station it predicts departures and
   arrivals for the next full 30-minute and 60-minute UTC window (four models:
   30/60 × departures/arrivals).
2. **Scores risk.** Using the forecast flows as Poisson rates and the current
   bikes/docks, it computes the expected number of blocked trips in the window
   (departures with no bike, arrivals with no dock), plus the probability of
   being empty or full.
3. **Suggests a move.** It computes a capacity-based target for the station: the
   centre of the 95% Poisson service range for the window. The suggestion is
   `round(target) − current bikes`, a signed number of bikes to add (+) or remove
   (−). Examples from the live queue: −8, −19, −37, +6, +7, −24, +12, −51.
4. **Ranks the queue.** Priority = expected blocked trips + off-balance fraction
   (`|move| / active slots`). States are normal, warning, critical, degraded
   (inspect) and unavailable. The queue is ordered by priority.
5. **Serves a dashboard.** A React Single Page App shows a station map coloured
   by state, the ranked queue, station detail for both horizons (risk,
   probabilities, target, timestamps, assumptions, 60-minute availability
   history) and a recorded-replay mode built from archived snapshots and
   prediction logs.
6. **Collects and logs.** A collector polls GBFS `station_information` and
   `station_status` every 60 seconds and stores raw gzip snapshots indexed in
   the database. Every issued prediction is logged before its target window so
   it can be evaluated later.

## 0.3 How it works end to end

```text
OFFLINE (training, on the Mac)

trip ZIPs ──► trips.audit ──► session2 ──► Parquet targets (30/60 min)
                                              │   manifest, station_spans, baseline_v0
station mapping ─────────────────────────────►┤
weather API ──► weather cache (monthly) ──────┤
                                              ▼
                                     features.build(groups)
                                              │
                              chronological split:
                    train < 2026-10-06 ≤ val < 2026-10-20 ≤ test
                                              │
                      ┌───────────────────────┴───────────────────────┐
                      ▼                                               ▼
               per-key offset table                          LightGBM booster
            (median per station×weekday×slot)             (L1 objective, residual)
                      └───────────────────────┬───────────────────────┘
                                              ▼
                              validation shrinkage λ
                         prediction = offset + λ × booster
                                              │
                                              ▼
                         data/models/v5/ artifacts (booster, offset, metadata, metrics)
```

```text
ONLINE (serving, on the Sydney VPS)

GBFS feed ──► collector (60 s) ──► raw gzip snapshot ──► polls table (PostgreSQL 18)
                     │
                     └──► errors table on failure (never a fake observation)

Open-Meteo live forecast ──► weather timer (30 min) ──► live_forecast.parquet

request /map, /queue, /stations/{id}, /forecasts/{id}
  │
  ├─ latest poll + raw snapshot (30 s cache)
  ├─ build feature frame: calendar + weather + holidays + station context
  │    from the group list stored in the model's metadata.json
  ├─ model: offset[station, weekday, slot] + λ × booster.predict()
  │    missing booster → offset only, model_fallback = true
  ├─ scoring.py:
  │    risk = E[blocked departures] + E[blocked arrivals]  (Poisson/Skellam)
  │    target = centre of 95% Poisson service range; suggested = round(target) − bikes
  │    priority = risk + imbalance; state classification
  ├─ log predictions (dedup; one set per target window; 30-day retention)
  └─ JSON response ──► React dashboard (map, queue, detail, replay)
```

**Leakage rules.** Chronological split only. The offset table uses rows strictly
before the validation boundary. Station encoding is fitted on training rows
only. Weather uses archived forecast runs (what a forecaster knew at issue
time), not reanalysis. `station_spans` excludes windows outside a station's
observed trip lifespan rather than filling zeros. No lag features are used
because the snapshot archive is only five weeks old and a lag would be
train-only.

**Prediction logging rules.** Unique key (snapshot, target window, horizon,
station, model): repeated calls for one snapshot update the row. `/map` and
`/queue` log once per target window and horizon, so a 60-second dashboard poll
cannot grow the table without bound. Rows older than 30 days are deleted at API
startup and by the daily timer; raw snapshots and poll metadata are kept.

## 0.4 Infrastructure

### Machines and roles

| Where | What it is | Role |
| --- | --- | --- |
| Mac (development) | macOS, arm64, 8 cores, 8 GB RAM; Python 3.12, uv, Node 22, Docker 29.9 (test only) | Trip downloads, target building, model training, tests, lint, dashboard build |
| Sydney VPS | Ubuntu 26.04, 2 vCPU, 3 GB RAM, 19 GB root disk (`/`), 100 GB data disk (`/data`) | 24/7 collection, API, dashboard, PostgreSQL, timers |
| GitHub | `abdelmoghit-elasraoui/BikeFlow-AI` | Code, issues, PRs, project board |
| Citi Bike | GBFS live feeds + monthly trip ZIPs on S3 | Public source data |
| Open-Meteo | Historical forecast API + live forecast API | Hourly weather, no key |

### VPS services (systemd)

| Unit | Command / schedule | Purpose |
| --- | --- | --- |
| `bikeflow-collector.service` | `bikeflow collect --count 0 --interval 60` | Poll GBFS every 60 s; write raw gzip snapshot; insert poll row in PostgreSQL; log one JSON line |
| `bikeflow-api.service` | `bikeflow serve --version v5 --host 127.0.0.1 --port 8000` | FastAPI + built dashboard at `/dashboard/` |
| `bikeflow-weather.timer` | every 30 min (and 2 min after boot) | `bikeflow weather-collect` → `data/weather/live_forecast.parquet` |
| `bikeflow-prune.timer` | daily 04:15 UTC | `bikeflow prune-predictions` → delete predictions older than 30 days |
| `postgresql.service` | always on | PostgreSQL 18, database `bikeflow`, role `bikeflow` |

All BikeFlow units load `EnvironmentFile=-/etc/bikeflow.env` (root, mode 600):
`BIKEFLOW_DATABASE_URL=postgresql://bikeflow:<secret>@127.0.0.1:5432/bikeflow`,
`BIKEFLOW_PREDICTIONS_RETENTION_DAYS=30`. Secrets are not in Git.

### Paths and disks

```text
/srv/bikeflow/                     git checkout, .venv, dashboard/dist
/srv/bikeflow/data/raw/gbfs  ->    /data/bikeflow_raw/gbfs   (68,282 files, 14 GB)
/data/gbfs/                        pre-merge archive, 16 Oct–12 Nov (3.8 GB, kept)
/srv/bikeflow/data/models/         v1 … v5 artifacts
/srv/bikeflow/data/weather/        live_forecast.parquet
/srv/bikeflow/data/observations.sqlite   SQLite fallback (not used when Postgres is set)
/srv/bikeflow/dashboard/dist/      built React bundle
Mac: data/                         local-only: trips ZIPs 8.1 GB, processed targets 68 MB, models 105 MB, weather caches
```

The live raw archive was moved from `/srv` to `/data/bikeflow_raw/gbfs` on
16 December 2026 (verified by file count, bytes and checksum) after the root disk
reached 93%; `/srv/bikeflow/data/raw/gbfs` is a symlink. Verification at that
time: root 3.9 GB used of 19 GB (22%), `/data` 27 GB used of 98 GB (29%).

### Access and network

- SSH is key-only (alias `bikeflow`, port 3137). No password login.
- The API binds to `127.0.0.1:8000` and is not publicly reachable. It is used
  from the Mac through `ssh -f -N -L 8000:127.0.0.1:8000 bikeflow`, then
  `http://localhost:8000/dashboard/` (or `/health`, `/queue`, …).
- Alternative hostnames: `bikeflow-old`, `bikeflow-windows` are retired.
- Data transfer: artifacts and the dashboard bundle are `scp`/`rsync` from the
  Mac; code arrives via Git (`git pull`, restart service). There is no CI/CD yet.

### Current live state (16 December 2026 checks)

- Collector active, one poll per minute; 68,195 polls, 68,282 raw files (14 GB),
  2,520 live stations; snapshot age typically under 60 s.
- API active, model `v5`, `storage: postgres`, `model_fallback: false`.
- PostgreSQL: 46,486 predictions after retention and the target-window guard,
  128 errors; 20 replay moments.
- Live scoring at 09:21 UTC: 2,458 eligible stations, 198 critical, 1,242
  warning, 1,011 normal, 7 degraded; 2,358 stations with a move, 74 distinct
  quantities from −51 to +38.
- Timers: weather archive updated every 30 min; prune scheduled daily 04:15 UTC.

## 0.5 Tools: full name, definition, why used, and why not another

### Data and language

| Tool (full name) | Definition | Used for | Why this and not another |
| --- | --- | --- | --- |
| Python 3.12 | General-purpose programming language | Everything: ingestion, data, training, API, scoring | Mature data/ML stack (pandas, LightGBM) and web stack (FastAPI) in one language; local-AI constraint. Not Node/R for ML, not Java for research speed |
| uv | Python package/project manager by Astral | Locked dependencies, Python 3.12, virtualenv | Fast, lockfile (`uv.lock`), reproducible installs; simpler than pip+venv; not conda (heavy), not plain pip (no lock) |
| pandas | Python Data Analysis Library | Loading Parquet, timezone handling, groupby joins | Mature timezone/DST and grouped operations; fast enough for 40M rows. Not Polars (another API, not needed), not Spark (laptop constraint) |
| NumPy | Numerical Python array library | Key-index tables, `bincount`, PMF arrays in scoring | Vectorized numeric work and memory control at 40M rows; core dependency |
| Apache Arrow / PyArrow | Columnar in-memory format and Python bindings | Reading/writing partitioned Parquet | Fast columnar reads, column pruning, compression; standard Parquet implementation |
| Apache Parquet | Columnar file format | 30/60-min targets partitioned `year=/month=/` | Compact and column-selective; not CSV (large/slow), not SQLite (row store, 40M rows), not HDF5 (less standard tooling) |
| LightGBM | Light Gradient Boosting Machine (Microsoft) | Four pooled regression models | Strong on tabular count data, CPU-only, native categorical `station_code`, L1 objective, early stopping, 3–4 MB artifacts. Not XGBoost/CatBoost (comparable; LightGBM chosen for speed/leaf-wise + categorical), not deep learning (laptop CPU, tabular), not ARIMA per station (2,130 models, sparse series, no cold start) |
| scikit-learn | Machine-learning library for Python | `LGBMRegressor` wrapper, train/validation API | Required for the sklearn interface of LightGBM; no extra model family used |
| SciPy | Scientific Python library | `scipy.stats.poisson` for exact Poisson PMFs in `scoring.py` | Exact probabilities; a hand-rolled recurrence/normal approximation is riskier |
| Hatchling | Python build backend | Package metadata/build for `bikeflow-ai` | Standard for `pyproject.toml`, simple; no extra build system |
| gzip / JSON | Python standard library compression and JSON | Raw GBFS snapshot format | Compressed raw payload preserved exactly; ~200–300 MB/day instead of ~2 GB. Not zstd (stdlib gzip is enough), not Parquet (raw payload must stay verbatim) |
| Git | Distributed version control | History, branches, rollback | Required for collaboration and PR workflow |
| GitHub | Code hosting and collaboration | Repository, issues #1–#21, PRs #22–#28, project board | Course and review workflow. GitHub Actions deliberately absent until Sprint 4 |

### Serving, storage, operations

| Tool (full name) | Definition | Used for | Why this and not another |
| --- | --- | --- | --- |
| FastAPI | Python web framework for APIs | `/health`, `/freshness`, `/stations`, `/map`, `/queue`, `/forecasts`, `/replay`, `/predictions`, static dashboard | Typed query/response validation via Pydantic, automatic OpenAPI docs, async server; lighter than Django, built-in where Flask needs add-ons |
| Uvicorn | ASGI server for Python | Runs the FastAPI app on `127.0.0.1:8000` | Standard FastAPI server, single process is enough for 2,520 stations at ~0.5 s per map call |
| Pydantic | Data validation library | Query parameter validation (`ge`, `le`, optional `poll_id`) through FastAPI | Comes with FastAPI; explicit validation without hand-written parsers |
| SQLite 3 | Embedded file database (Python `sqlite3`) | Local default and test database; fallback when no database URL is set | Zero setup, one file, perfect for tests/laptop. Not production: single writer, no concurrent network clients |
| PostgreSQL 18 | Relational database | Production store: `polls`, `errors`, `predictions` | Concurrent collector + API, proper indexes, retention; backend switch is one env var. Not MySQL (PostgreSQL chosen; features sufficient), not SQLite in production (single writer), not NoSQL (joins/aggregates needed) |
| psycopg 3 (`psycopg[binary]`) | PostgreSQL driver for Python | All PostgreSQL queries through `Store` | Direct SQL, modern driver, binary wheels; not psycopg2 (older driver), not SQLAlchemy ORM (unneeded abstraction; `Store` is the abstraction) |
| systemd | Linux init and service manager | Services, restart-on-failure, boot start, timers | Built into Ubuntu; supervision + timers + journald in one; not cron (no restart/logging), not supervisord (extra dependency), not Windows Task Scheduler (host is Linux) |
| journald / journalctl | systemd logging system | Service logs (`journalctl -u bikeflow-*`); collector prints JSON lines | Built-in with systemd, no extra stack; not ELK/Prometheus (too heavy for 2 vCPU) |
| OpenSSH | Secure shell, key-based auth and port forwarding | Admin, key login, `ssh -L 8000:127.0.0.1:8000` tunnel | Keeps the unauthenticated prototype private without a VPN or public TLS yet; not exposing HTTP (no auth/TLS yet) |
| rsync / scp | File copy over SSH | Model artifacts and dashboard bundle to the VPS | Simple, resumable; deployment is manual until CI/CD (Sprint 4) |
| Docker 29.9 | Container runtime | Local PostgreSQL 16 test server for `tests/test_store.py` | Reproducible DB for tests without installing Postgres on the Mac; not used in production yet (Sprint 4) |
| pytest | Python test runner | 62 tests: data, features, models, API, storage, scoring | Fixtures and simple asserts; standard |
| Ruff | Linter and formatter (Rust) | `ruff check`, `ruff format` | One fast tool instead of flake8 + black + isort |
| Headless Google Chrome | Browser without window | Manual screenshot checks of the rendered dashboard (live, detail, replay) | Confirms actual UI rendering, not just HTTP 200 |

### Data sources, UI, weather

| Tool (full name) | Definition | Used for | Why this and not another |
| --- | --- | --- | --- |
| GBFS (General Bikeshare Feed Specification) | Open standard for bike-share live feeds from Citi Bike | `station_information`, `station_status` every 60 s | Official, documented, no scraping; the collector resolves feed URLs from discovery rather than hardcoding them |
| Citi Bike monthly trip data | Official CSV-in-ZIP archives on S3 | Trips Oct 2025–Oct 2026 | Official historical source; no third-party copy |
| Open-Meteo | Free weather API (no key) | Historical forecast API (training) and live forecast API (serving) | Historical **forecast runs** match what was known at prediction time (no reanalysis leakage); free; no key. Not ERA5 (later observations), not paid APIs (constraint), not NOAA raw (more parsing) |
| React 18 | JavaScript UI library | Dashboard components | Component state for map/queue/detail/replay; widely used; not Angular (heavier), not plain JS (stateful UI harder), no SSR needed |
| Vite 6 | Frontend build tool and dev server | `npm run build`, dev proxy to API | Fast build, minimal config, static output; not webpack/Create React App (slower/legacy) |
| Leaflet 1.9 | Open-source JavaScript map library | Station map, markers, tooltips, click selection | Free, no key, ~150 KB; works with OSM tiles; not Mapbox GL or Google Maps (API keys/cost), not deck.gl (heavier) |
| OpenStreetMap (OSM) standard tiles | Free map tile service | Map background | Free with attribution; if tiles fail, markers and controls still render |
| Node.js 22 / npm 11 | JavaScript runtime and package manager | Build the dashboard only (not on the VPS) | Required toolchain for React/Vite; the VPS serves the built static files |

### Deliberately not used

- **Kubernetes / Kafka / Spark / Dask / Redis** — one small VPS, 60-second polls and 40M-row batch jobs that fit in pandas/LightGBM; an in-process 30-second cache covers the API read path.
- **TensorFlow / PyTorch / LLM APIs / any paid model API** — tabular counts on CPU and the local-AI constraint.
- **ARIMA/SARIMA per station** — 2,130 sparse series would mean 2,130 models and no pooling/cold start.
- **Mapbox / Google Maps / paid weather APIs** — keys/cost with no measured benefit.
- **Docker, GitHub Actions, MLflow, Prometheus/Grafana, JWT** — planned in Sprint 3/4; the current deploy is manual and the API is unauthenticated on localhost behind SSH.

## 0.6 Architecture in detail

### Layers

| Layer | Files | Responsibility |
| --- | --- | --- |
| Ingestion | `gbfs.py`, `collector.py`, `weather.py` | Fetch and validate GBFS feeds, write raw gzip snapshots, index poll metadata, log errors; cache hourly weather forecasts |
| Data preparation | `trips.py`, `session2.py` | Audit monthly trip ZIPs, map station IDs, turn trips into 30/60-min windows with eligibility spans and baseline v0 |
| Feature layer | `features.py` | Named groups (`calendar`, `weather`, `holiday`, `station`) and one `build()` used by training and serving; group order stored in metadata |
| Model layer | `model.py` | Chronological split, station encoding, offset table (mean or median), LightGBM training (L1), shrinkage, evaluation, versioned artifacts |
| Decision layer | `scoring.py` | Expected blocked trips (Poisson/Skellam), p(empty)/p(full), capacity-based target, suggested move, priority, state |
| Serving layer | `api.py` | Snapshot read/cache, feature assembly, inference, scoring, prediction log, replay, history, static dashboard mount, fallback |
| Storage layer | `store.py` | One interface for SQLite and PostgreSQL: schema, poll/error/prediction methods, dedup, retention, migration |
| Presentation | `dashboard/` | React/Vite/Leaflet SPA: map, queue, station detail, live/replay, edge states |
| Cross-cutting | `progress.py`, `cli.py`, `ops/`, `tests/` | Timestamped progress logs, one CLI for all stages, systemd units/runbook, 62 tests |

### Data contracts

| Producer → consumer | Contract |
| --- | --- |
| `session2` → `model` | Partitioned Parquet targets (`targets_30min`, `targets_60min`), `manifest.json`, `station_spans.csv`, `baseline_v0.json` |
| `weather` → `features` | Hourly frame with `weather_hour` (UTC) and columns: temperature, apparent, precipitation, wind, humidity, cloud, snow depth, visibility, gusts, dew point, snowfall, is_precipitating, is_cold, rain_last_3h, temp_anomaly_30d |
| `features` → `model` / `api` | `feature_columns(groups)`: 6 calendar (`station_code`, weekday, hour, minute_slot, is_weekend, day_of_year), 15 weather, 3 holiday (`is_holiday`, day before, day after), 3 station (`latitude`, `longitude`, `neighbours_500m`) |
| `model` → `api` | Version directory: `{h}min_{flow}.txt` (booster), `{h}min_{flow}_base.npy` (offset table), `metadata.json` (`version`, `dataset_hash`, `feature_columns`, `feature_groups`, `station_codes`, `unknown_station_code`, `station_context`, `calibration`, `weather` digest, `params`), `metrics.json` |
| `api` → `scoring` | Current `bikes`, `docks`, `capacity` and forecast `departures`/`arrivals` arrays |
| `scoring` → `api` | `risk_score`, `p_empty`, `p_full`, `expected_bikes_shortfall`, `expected_docks_shortfall`, `target_bikes`, `suggested_bikes`, `imbalance_ratio`, `priority_score`, `recommendation`, `state` |
| `api` → client | Station record: identity, name/coordinates/capacity, flows, expected state, risk/probabilities, target, suggestion, recommendation, state, model version, issued/target times, snapshot provenance |
| `store` ↔ all | Poll index (`polls`), errors, predictions; raw payload files are referenced, never stored in the database |

### Feature groups (27 features)

| Group | Count | Columns | Source |
| --- | ---: | --- | --- |
| `calendar` | 6 | station code, weekday, hour, minute slot, weekend, day of year | window timestamp in `America/New_York` |
| `weather` | 15 | temperature, apparent, precipitation, wind, humidity, cloud, snow depth, visibility, gusts, dew point, snowfall, precipitating, cold, rain last 3 h, 30-day temperature anomaly | Open-Meteo archived forecast run, joined by containing hour |
| `holiday` | 3 | US federal holiday, day before, day after | computed locally |
| `station` | 3 | latitude, longitude, stations within 500 m | verified station mapping |

### Model layer

- Four pooled LightGBM regressors (`30min_departures`, `30min_arrivals`,
  `60min_departures`, `60min_arrivals`); `station_code` is a categorical feature,
  so one model covers all stations.
- `v5`: 1,200 trees max, learning rate 0.05, 31 leaves, early stopping 50,
  `objective=regression_l1` (L1 is the decision metric: MAE is minimised by the
  conditional median).
- Offset: per-key median per (station, weekday, slot) from rows strictly before
  the validation boundary, saved as `_base.npy`. The booster predicts the
  correction; serving adds the offset back.
- Shrinkage: λ fitted on validation so prediction = offset + λ × booster; λ = 0
  is the baseline table and cannot make the model worse than it. `v5` λ:
  1.50/1.50 at 30 min, 1.40/1.35 at 60 min.
- Split: train < 2026-10-06, validation 6–19 Oct, untouched test 20 Oct–2 Nov
  2026.
- `v5` test MAE: 30 min departures 0.8659, arrivals 0.8615 (baseline 0.8958 /
  0.8974, +3.3% / +4.0%); 60 min departures 1.3892, arrivals 1.3941 (baseline
  1.4682 / 1.4763, +5.4% / +5.6%). Versions `v1`–`v5` remain side by side;
  `v1` was 3 months (0.412/0.408 at 30 min, 0.746/0.740 at 60 min).
- Missing booster: the offset table alone serves that flow and the response says
  `model_fallback: true`.
- Live-state correction (`live.py`): a residual model over the deployed forecast
  with bikes/docks/capacity features; trained on the 16–24 October overlap but
  **disabled** by its gate because its gain was an October seasonal level fix
  that reversed in November.

### Decision layer (`scoring.py`)

- Forecast counts are treated as independent Poisson rates `λ_dep`, `λ_arr`;
  net change `N = arrivals − departures` is Skellam (exact convolution of the
  two Poisson pmfs).
- `risk_score = E[max(0, −(bikes + N))] + E[max(0, N − docks)]` — expected
  blocked trips (departures with no bike + arrivals with no dock) per window,
  uncapped. `p_empty = P(bikes + N < 0)`, `p_full = P(N > docks)`;
  `expected_bikes_shortfall` / `expected_docks_shortfall` are the two terms.
- `target_bikes`: centre of the 95% Poisson service range on both sides.
  `req_bikes = λd + 1.645√λd`, `req_docks = λa + 1.645√λa`. If both fit in the
  active slots `bikes + docks`, target = `(req_bikes + active − req_docks) / 2`;
  if demand exceeds capacity, slots split proportionally. With near-zero
  overnight flows the target is half the active slots.
- `suggested_bikes = round(target) − bikes`; `imbalance_ratio = |suggested| /
  active`.
- `priority_score = risk_score + imbalance_ratio`.
- States: `unavailable` (0 bikes + 0 docks), `degraded`/`inspect` (active slots
  below half reported capacity), `critical` (risk ≥ 0.5 or imbalance ≥ 0.5),
  `warning` (risk ≥ 0.05 or imbalance ≥ 0.25), else `normal`.
- Replay re-scores recorded flows against the recorded snapshot with the same
  function. The stored prediction column `warning_score` holds risk_score and
  is exposed as `risk_score`.

### Serving layer (`api.py`)

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | `status`, `model_version`, `dataset_hash`, `has_snapshot`, `model_fallback`, `storage` |
| `GET /freshness` | newest poll id, age in seconds, station count, `stale` (> 600 s) |
| `GET /stations` | eligible stations with bikes, docks, disabled, last_reported, name, coordinates, capacity |
| `GET /stations/{id}` | current state + both 30/60 forecasts + scoring |
| `GET /stations/{id}/history?minutes=60&poll_id=` | recent archived availability from raw snapshots (capped at 360 min) |
| `GET /forecasts/{station_id}?horizon=30\|60` | single-station forecast + scoring + provenance; logs one prediction |
| `GET /map?horizon=` | all eligible stations with forecast, state, coordinates, scoring (the live dashboard feed) |
| `GET /queue?horizon=&limit=` | stations ranked by priority (limit 1–100) |
| `GET /replay` | recorded moments: polls with a prediction log, per-horizon counts |
| `GET /replay/{poll_id}?horizon=` | recorded snapshot + recorded flows re-scored; same shape as `/map`, `replay: true` |
| `GET /predictions?limit=` | persisted prediction log (risk exposed as `risk_score`) |
| `GET /dashboard/` | built React SPA; `/` redirects there; index served no-store |
| `GET /openapi.json`, `/docs` | schema and interactive docs |

- Snapshot read is cached 30 s; raw station state, capacity, coordinates and name
  come from the newest raw poll; history/replay read archived raw polls with a
  small in-memory cache.
- Dashboard: `StationMap` (Leaflet canvas markers coloured by state, tooltips,
  selection, legend), `QueuePanel` (sorted by priority, signed move as the main
  number, target and risk in the subtitle, hides rows with no move/risk and no
  inspect flag), `StationDetail` (current bikes/docks/capacity; both horizons
  with departures, arrivals, expected state, risk, probabilities, target, off
  balance, priority; assumptions; 60-min availability sparkline), live/replay
  toggle with RECORDED REPLAY banner and moment picker, banners for stale,
  error/unavailable, fallback model, degraded; deep links
  `?station=&horizon=&mode=replay&poll=`.

### Storage layer (`store.py`)

- `Store(url)`; `BIKEFLOW_DATABASE_URL` selects `postgresql://…` or defaults to
  `sqlite:///<data_dir>/observations.sqlite`; both use the same schema.
- Tables:
  - `polls` (id, retrieved_at, source_updated, status_hash, repeated_source,
    raw_path, station_count, invalid_count, stale_count, ttl, eligible_count).
  - `errors` (retrieved_at, message).
  - `predictions` (id serial, issued_at, target_window_utc, horizon_min,
    station_id, model_version, snapshot_poll_id, departures, arrivals,
    warning_score, recommendation).
- Unique index on predictions: `(snapshot_poll_id, target_window_utc,
  horizon_min, station_id, model_version)` → upsert. Indexes on `issued_at`,
  `snapshot_poll_id`, `(target_window_utc, horizon_min, model_version)`.
- Retention: `prune_predictions(days=30)` deletes predictions older than
  `issued_at` cutoff; polls and raw snapshots are never pruned.
- Migration: `bikeflow migrate-store --sqlite PATH --to URL` idempotent; on
  16 Dec 2026: 68,178 polls, 128 errors, 70,839 predictions → 63,495 after
  deduplication. `init_schema` handles legacy SQLite duplicates before creating
  the unique index.

### Operational flow and failure handling

- **Collection failure:** the collector catches exceptions, writes a row to
  `errors`, prints a JSON error line; it never fabricates an observation.
- **Stale data:** API and UI compute snapshot age; `stale` flag at > 600 s;
  dashboard shows a stale banner.
- **Feed outage / demo:** replay mode uses archived snapshots and recorded
  predictions; the banner says "Recorded replay — not live data".
- **Model unavailable:** fallback to the offset table (the baseline) and
  `model_fallback: true` in `/health` and responses; UI shows a fallback banner.
- **Degraded station:** active slots below half capacity → `inspect`/`degraded`,
  no rebalancing move.
- **Prediction growth:** snapshot dedup + window guard + 30-day retention;
  one `/map` or `/queue` call logs once per target window, not every minute.
- **Raw archive:** immutable gzip files on the `/data` disk, symlinked from
  `/srv/bikeflow/data/raw/gbfs`; no retention deletion.

### Deployment and changes (current manual process)

1. Branch from `main`, commit, open PR, run tests and lint, merge on GitHub
   (PRs #22–#28 so far).
2. On the VPS: `cd /srv/bikeflow && git pull`, then `systemctl restart
   bikeflow-api` (or collector).
3. Model versions: copy `data/models/<v>` from the Mac, point `ExecStart` at
   `--version <v>`, `systemctl daemon-reload && systemctl restart bikeflow-api`.
4. Dashboard: `cd dashboard && npm run build`, rsync `dashboard/dist/` to
   `/srv/bikeflow/dashboard/dist/`.
5. Database: `su - postgres -c "psql …"` created the role/database; connection
   in `/etc/bikeflow.env`; migrations via `bikeflow migrate-store`.

## 0.7 Production readiness

### Ready now

- Service supervision: systemd `Restart=always`, boot start, timers for weather
  (30 min) and pruning (daily), key-only SSH, API bound to localhost.
- Data safety: raw snapshots immutable and separate from the database; SQLite
  fallback and PostgreSQL production backend; idempotent migration; prediction
  dedup, window-bounded logging, 30-day retention; raw data never pruned.
- Failure behaviour: explicit error rows for collector failures; stale snapshot
  flag (> 600 s); replay of archived observations/predictions; baseline fallback
  with `model_fallback` flag when a booster is missing; degraded station state.
- Reproducibility: versioned model directories `v1`–`v5`, dataset hashes,
  deterministic training, metadata with feature groups/columns, 62 tests
  (SQLite + PostgreSQL-backed store tests), ruff clean, dashboard build.
- Dashboard usability: map, queue with real varied quantities, both horizons,
  probabilities, assumptions, timestamps, availability history, replay, edge
  states; deep links.

### Not production-ready yet (and where it is planned)

| Area | Current gap | Planned |
| --- | --- | --- |
| Authentication / roles | `operator`/`admin` JWT routes implemented on Sprint 3 branch (PR #30), not yet merged/deployed; production main still tunnel-only | Sprint 4 merge/deploy with host secret/users file |
| Abuse protection | Per-client rate limits, input validation and baseline fallback implemented on Sprint 3 branch | Sprint 4 shared limiter if multi-worker |
| Evaluation | Rolling-origin/cold-start, warning precision/recall/top-K, lead time, inventory/tolerance, unevaluable outcomes implemented on Sprint 3 branch | Sprint 4 monitor scheduled retraining |
| Availability | Single VPS, no replicas; API is one process; no health probes/load balancer | Sprint 4: Docker, CI/CD, deployment target; multi-worker behind proxy if needed |
| CI/CD | Manual git pull + scp/rsync + systemctl restart; no GitHub Actions workflows in the repo | Sprint 4: GitHub Actions test/build/deploy pipeline |
| Containers | Docker only used locally for a PostgreSQL test; VPS runs a venv directly | Sprint 4: Docker for API, collector, database and jobs |
| Backups / DR | Raw archive (14 GB) on the host's `/data` disk; PostgreSQL on the same host; no off-host backup or restore drill | Sprint 4: object storage, database backups |
| Observability | journald + JSON collector log + timestamped progress logs + `/health`/`/freshness`; no metrics, alerts, dashboards, tracing | Sprint 4: metrics/alerts; drift monitoring |
| Secrets | `/etc/bikeflow.env` mode 600, not in Git; password stored there | Sprint 4: secret manager/rotation |
| Model lifecycle | Versions and hashes exist; promotion is manual except the live-state gate; no MLflow, no scheduled retraining | Sprint 4: scheduled retraining, MLflow, promotion gate with accepted/rejected candidates, rollback |
| ML data limits | Calendar/weather only; no lags/events/school breaks; median predictions used as Poisson means; live-state correction disabled; single 14-day test window | Sprint 3/4 backlog; November trip archive now published (early Dec) to re-gate the live correction |
| Public exposure | Not on the public internet; no TLS/reverse proxy | Sprint 4: public hosting with TLS, or keep internal-only with authenticated gateway |

### Sprint 3 and Sprint 4 scope (from `PLAN.md`)

- **Sprint 3 — robustness, security, evaluation (Session 9):** validate feed and
  weather payloads; handle retries, missing observations, duplicate ingestion,
  capacity changes, station additions/removals, inference failures; baseline
  fallback when the model cannot run; JWT auth with operator/admin roles; secure
  password hashing; input validation; API rate limits; evaluate station
  inventory estimates and empty/full events against later GBFS snapshots with
  matching tolerance; report warning precision, recall, lead time and top-K
  capture versus ranking by current availability; evaluate arrivals/departures
  against later trip records (not net inventory); checks for temporal leakage,
  mapping, DST/window boundaries, duplicates, stale feeds and quantity bounds;
  document rebalancing/demand caveats.
- **Sprint 4 — cloud and industrialization:** Docker for API, collector,
  database and jobs; GitHub Actions CI/CD; public deployment; object storage for
  raw snapshots; scheduled retraining with MLflow; promotion gate demonstrated
  with accepted and rejected candidates and rollback; drift checks.

## 0.8 Verification snapshot (16 December 2026)

- `.venv/bin/python -m pytest -q` → **62 passed, 5 skipped** (the 5 skipped are
  PostgreSQL-parametrized store tests; with the Docker PostgreSQL test server:
  **11 passed**).
- `ruff check src tests` and `ruff format --check src tests` → clean.
- `cd dashboard && npm run build` → builds `dashboard/dist` (~313 KB JS, 96 KB
  gzipped, 22 KB CSS).
- Live checks: `/health` → `{"status":"ok","model_version":"v5",
  "model_fallback":false,"storage":"postgres"}`; `/freshness` → age < 60 s,
  `stale:false`, 2,520 stations; `/`, 307 → `/dashboard/`; `/dashboard/` 200
  with `Cache-Control: no-store`; `/map`, `/queue`, `/stations/{id}`,
  `/stations/{id}/history`, `/replay`, `/replay/{poll_id}` all return 200.
- Services active: `postgresql`, `bikeflow-collector`, `bikeflow-api`,
  `bikeflow-weather.timer`, `bikeflow-prune.timer`; collector writes one poll
  per minute; prediction count unchanged by two same-window `/map` calls (guard
  verified live).
- Tests cover: data foundation/DST/mapping/audit; session2 targets, eligibility
  and baseline; feature groups, holidays and station context; weather cache,
  join and live archive; live correction and promotion gate; model training,
  offset/calibration, scoring distributions (brute-force match), API contract,
  dashboard map/detail/history/replay/fallback/static mount; storage backends,
  dedup, retention, replay grouping, legacy dedup and migration.

---

## Contents

0. [Part 0 — Project reference](#part-0--project-reference) — what it is, how it works, infrastructure, tools, architecture, production readiness
1. [What BikeFlow AI is](#1-what-bikeflow-ai-is)
2. [Results at a glance](#2-results-at-a-glance)
3. [Timeline](#3-timeline)
4. [Data foundation](#4-data-foundation)
5. [Models, version by version](#5-models-version-by-version)
6. [The live-state correction](#6-the-live-state-correction-built-disabled)
7. [Serving: API, queue, prediction log](#7-serving-api-queue-prediction-log)
8. [Architecture and code map](#8-architecture-and-code-map)
9. [Engineering practices and decisions](#9-engineering-practices-and-decisions)
10. [Bugs found and fixed](#10-bugs-found-and-fixed)
11. [Tests and verification](#11-tests-and-verification)
12. [Reports and artifacts](#12-reports-and-artifacts)
13. [What is next](#13-what-is-next)
14. [Reproduce from scratch](#14-reproduce-from-scratch)

---

## 1. What BikeFlow AI is

BikeFlow AI forecasts short-horizon bike availability per Citi Bike NYC station:

- **Forecasts** — departures and arrivals for the next **30 and 60 minutes**,
  four pooled LightGBM models (2 horizons × 2 flows), trained locally on 13
  months of trips plus hourly weather.
- **Station state** — combines the forecasts with the newest live GBFS snapshot
  to estimate post-window bikes and docks, a transparent warning/priority
  score, and a recommendation (`add_bikes`, `remove_bikes`, `monitor`,
  `unavailable`).
- **Ranked queue** — `/queue` orders stations by risk (expected blocked trips in the window); each row carries a capacity-aware suggested move.
- **Live collector** — archives the Citi Bike GBFS `station_information` and
  `station_status` feeds every 60 seconds, raw and unmodified.
- **Local-only AI** — no paid or black-box APIs for the core logic; every model
  is evaluated on held-out rows and exported as a standalone artifact with a
  dataset hash, parameters and scores.

Teacher constraints carried through the whole project: local AI, Docker and
GitHub Actions (Sprint 4), JWT with roles, rate limits, input validation, zero
hardcoded secrets, and setups that run on an ordinary laptop (here: 8 CPU cores,
8 GB RAM for training; a 2 vCPU / 3 GB VPS for serving).

---

## 2. Results at a glance

### Deployed model — `v5` (16 December 2026)

Held-out test window: **20 October – 2 November 2026**, untouched during
training. Baseline: per (station, weekday, time slot) historical mean fitted on
the same pre-test history.

| Horizon | Flow | Model MAE | Baseline MAE | Improvement | Busy-50 model | Busy-50 baseline |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 30 min | departures | 0.866 | 0.896 | **+3.3%** | 3.26 | 3.26 |
| 30 min | arrivals | 0.862 | 0.897 | **+4.0%** | 3.21 | 3.27 |
| 60 min | departures | 1.389 | 1.468 | **+5.4%** | 5.09 | 5.74 |
| 60 min | arrivals | 1.394 | 1.476 | **+5.6%** | 5.12 | 5.80 |

- 1,294,896 test windows per flow at 30 minutes, 647,448 at 60.
- 27 features: 6 calendar, 15 weather, 3 holiday, 3 station context.
- Shrinkage (calibration) fitted on validation: 1.50 / 1.50 at 30 minutes,
  1.40 / 1.35 at 60.
- Test windows are scored with the fitted shrinkage weight included.

### Model lineage on their own test windows

| Version | Date | Data | Features | 30 min dep / arr | 60 min dep / arr |
| --- | --- | --- | --- | ---: | ---: |
| `v1` | 21 Oct | 3 months (Dec–Feb) | 6 calendar | +13.8% / +13.4% | +8.0% / +7.5% |
| `v2` | 19 Nov | 13 months | 6 calendar, L1 objective, mean offset | +1.8% / +1.6% | −0.2% / −0.3% |
| `v3` | 19–20 Nov | 13 months | + 10 hourly weather | +2.1% / +2.4% | +2.9% / +3.0% |
| `v4` | 20 Nov | 13 months | 27 features, median offset, shrinkage | +3.3% / +3.6% | +4.8% / +5.0% |
| `v5` | 20 Nov | 13 months | `v4` + 1,200 trees | +3.3% / +4.0% | +5.4% / +5.6% |

Improvement is against each version's baseline on its own test rows. `v1` is
not comparable with the others: a three-month winter baseline is much weaker
than a thirteen-month one, and a winter test window is easier than autumn.

**One-line story:** a three-month winter prototype gave a misleading +13%; the
thirteen-month rebuild first **lost** to a stronger baseline, and diagnosing why
(L1 objective + per-key offset) produced a modest +1.6–1.8%; weather closed the
60-minute gap; declarative feature groups, holidays, station context, the median
offset and calibration moved every flow to +3.3–5.6%; more trees added a small,
credible 60-minute gain and proved the underfitting diagnosis.

---

## 3. Timeline

| Date | Milestone | What happened |
| --- | --- | --- |
| 6 Oct 2026 | Session 1 — data foundation | Collector (GBFS raw snapshots + SQLite poll index), February 2026 trip audit, station mapping, diagnostic table, 9 tests |
| 14 Oct 2026 | Session 2 — targets and baseline | Three months (Dec 2025–Feb 2026), 5.13M trips; `session2` targets; baseline v0; mandatory progress logging; 2 bugs fixed |
| 21 Oct 2026 | Sprint 1 — models and API | `v1` four LightGBM models, FastAPI (health, freshness, stations, forecasts, queue, predictions), prediction log, deployed to the Windows VPS; scope change recorded (12-month data, PostgreSQL, weather moved to Sprint 2) |
| 4 Nov 2026 | Session 4 — host migration and storage fix | Moved to Ubuntu; removed the 11.2 GB duplicated `observations` table (18 MB DB); systemd services; raw retention job removed — all raw history kept |
| Nov 2026 | Host move to Sydney | Collector, API, 29k snapshots and models moved to the Sydney VPS; London host retired; data on a separate 100 GB disk |
| 19 Nov 2026 | Session 6 — live audit + Sprint 2 | Audit card for the guest evaluator; 13-month targets; `v2` (L1 + offset); live-state correction built and gated; archive recovered; `v3` weather trained and deployed; slice analysis |
| 20 Nov 2026 | Sprint 2 — feature architecture | `v4` declarative feature groups, holidays, station context, extended weather, median offset, shrinkage; `v5` capacity check; PR #23 merged; `v5` deployed |
| 16 Dec 2026 | Sprint 2 completed | PostgreSQL behind `store.py` (SQLite fallback) with retention and prediction dedup; React dashboard served at `/dashboard/` with map, queue, station detail and replay; raw archive moved to `/data/bikeflow_raw/gbfs` after root hit 93%; all ten Sprint 2 cards Done; this document |

Git history: 70+ commits on `main`. Issue and PR workflow introduced at the
coach's request: Sprint 1 cards converted to issues #3–#20, #21 for the
13-month retrain, PR #22 (v2), PR #23 (v4 architecture).

---

## 4. Data foundation

### 4.1 Trips

Thirteen monthly Citi Bike archives, **October 2025 – October 2026**, 8.1 GB of
ZIPs, each verified byte-exact against S3 and scanned before ingestion. The
schema is identical across 2025 and 2026. No partial month was treated as
complete.

| Month | Rows | Month | Rows |
| --- | ---: | --- | ---: |
| 2025-10 | 4,731,900 | 2026-05 | 4,694,878 |
| 2025-11 | 3,417,052 | 2026-06 | 5,384,468 |
| 2025-12 | 2,091,620 | 2026-07 | 4,993,137 |
| 2026-01 | 1,816,391 | 2026-08 | 5,246,236 |
| 2026-02 | 1,219,444 | 2026-09 | 4,982,855 |
| 2026-03 | 2,945,753 | 2026-10 | 5,088,365 |
| 2026-04 | 3,860,371 | **Total** | **50,472,470** |

The first three months (Dec 2025–Feb 2026) total 5,127,455 trips and are kept
as the Sprint 1 slice (`data/processed/session2/`). The 13-month window is
`data/processed/v2/`. Timestamps are stored in UTC; calendar features are
derived in `America/New_York`. Ride IDs were checked for duplicates at month
boundaries: 0 duplicates across the Sprint 1 slice.

### 4.2 Station mapping

Trip archives use short numeric IDs; GBFS uses UUIDs/legacy IDs. The mapping was
built by matching `short_name`, name and mean coordinates within 150 m:

| Category | Stations |
| --- | ---: |
| Verified active match (`matched`) | 2,130 |
| Matching ID but currently inactive | 74 |
| Unmatched | 71 |
| Name changed, requires review (`renamed_review`) | 2 |

Only `matched` stations are used (2,130). Missing and unmatched IDs are
**excluded and counted**, never guessed. A live→trip ID bridge is stored in model
metadata so the API can score live UUIDs with models trained on trip IDs; unseen
live stations map to one reserved `unknown_station_code`.

### 4.3 Targets and baseline

`bikeflow session2` scans each monthly ZIP in 100k-row chunks, floors trip
start/end times to UTC windows, and counts departures by start station and
arrivals by end station into **30- and 60-minute** targets.

- **Eligibility** — a station is considered open between its first and last
  observed trip day. Inside that span an empty window is a genuine zero; outside
  it no row exists. Absent data is never zero-filled. Rules documented in
  `docs/eligibility.md`.
- **Partitioning** — Parquet `year=/month=/`, ~9 files per month.
- **Volume** — 40,314,384 rows at 30 minutes, 20,157,192 at 60, 2,130 stations.
- **Split** — train < 6 Oct 2026, validation 6–19 Oct, untouched test 20 Oct – 2
  Nov 2026.
- **Baseline v0** — mean per (station, weekday, slot) from all pre-test history,
  global-mean fallback (0.0% fallback on the test rows). MAE 0.8958 / 0.8974 at
  30 minutes and 1.4682 / 1.4763 at 60.

The Sprint 1 baseline on three months was 0.4780 / 0.4718 and 0.8107 / 0.8007.
The thirteen-month baseline is much stronger because each key has ~58 samples
instead of ~8 — the central reason the `v2` margin looked smaller than `v1`.

### 4.4 Live GBFS snapshots

- The collector polls the Citi Bike GBFS discovery, `station_information` and
  `station_status` every 60 seconds, writes each poll as a raw gzip JSON under
  `raw/gbfs/YYYY/MM/DD/<poll_id>.json.gz`, and indexes it in SQLite (`polls`,
  `errors`, `predictions`).
- The source payload is preserved with retrieval time, feed time, TTL and
  station reporting time. Failures go to `errors`; they are never recorded as
  observations.
- **Current archive (16 Dec 2026):** 68,282 raw files, 14 GB, 68,195 indexed
  polls from 16 October 2026, 2,520 live stations, snapshot age < 60 s.
- **Outage record:** the Windows host disk filled on 24 October 2026 and
  collection stopped until 4 November. Files from the tail of 24 October are
  truncated; the feature builder falls back to the previous intact poll.
- **Archive recovery:** on 19 November the migrated snapshots were found on the
  host's second disk (`/data/gbfs`, 19,399 files, 3.8 GB) and merged into the
  live archive — 29,412 of 29,437 indexed polls present at the time.
- **Raw data is never deleted.** A 90-day retention job was added on 4 November
  and removed the same day at the user's request; there is no deletion policy.

### 4.5 Weather

Two caches, both from Open-Meteo (free, no API key), hourly for New York:

| Cache | Contents | Used by |
| --- | --- | --- |
| `data/raw/weather/` | 8 base variables + 2 derived (precipitating, cold) | `v3` |
| `data/raw/weather_ext/` | base + gusts, dew point, snowfall, rain in the last 3 h, 30-day temperature anomaly | `v4`, `v5` |

- Coverage: 10,224 hours, October 2025 – November 2026 (14 months).
- **No leakage:** training uses the **historical forecast API** — the run that
  existed at issue time — not a reanalysis of what the weather turned out to be.
- **Serving:** `bikeflow-weather.timer` archives the live hourly forecast
  (`past_days=2, forecast_days=3`) to `data/weather/live_forecast.parquet` every
  30 minutes. The API reads that file; there is no external call on the request
  path. Missing hours stay NaN, which LightGBM handles.
- **Join:** by the hour containing the window start; 30- and 60-minute windows
  read the same hourly value.

### 4.6 Live-state overlap

Snapshots exist from 16 October 2026. The overlap with labelled trips is
**16–24 October 2026** (before the October archive ends on 31 October):
871,170 labelled rows at 30 minutes, 434,520 at 60. This overlap trained the
live-state correction (Section 6). November 2026 labels were not published in
time for the 19–20 November work; they unlock the correction.

---

## 5. Models, version by version

All versions share: pooled LightGBM (one model serves all 2,130 stations via
`station_code` as a categorical), chronological split, early stopping on
validation, test predicted once, artifacts in `data/models/<version>/`.
`v1`–`v3` used 600 trees max, learning rate 0.05, 31 leaves, 50-round early
stopping.

### `v1` — 3-month winter prototype (21 October 2026)

- 3 months, 5,127,455 trips, 6 calendar features, LightGBM default L2 objective
  while early stopping and reporting used L1.
- 30 min: 0.4119 / 0.4084 against 0.4780 / 0.4718 (+13.8% / +13.4%).
- 60 min: 0.7462 / 0.7404 against 0.8107 / 0.8007 (+8.0% / +7.5%).
- Best iteration 72–75 of 600.
- Artifacts in `data/models/v1/`. Kept for reference; still served until 19
  November 2026.

**Known limitation:** winter-only training; by November `day_of_year` is outside
the trained range.

### `v2` — 13-month retrain and the first loss (19 November 2026)

First 13-month run **lost to the baseline by 12.6–14.7%** on every flow
(30-minute departures 1.008 vs 0.896) and hit the 600-tree cap with validation
still improving.

Diagnosis, three experiments:

| Experiment | Result | Conclusion |
| --- | --- | --- |
| Force `day_of_year` inside the trained range | 1.032 — worse | Extrapolation was not the cause |
| Score an in-range September window | 1.060 vs 0.941 | Loses in range too |
| Per-key **median** instead of mean | 0.871 vs 0.896 | The wrong statistic was the cause |

**Cause:** trained with L2 (targets the mean) and scored with L1 (minimised by
the median). **Fix:** `regression_l1` objective plus an additive per-key offset
computed from rows strictly before validation, shipped as
`{horizon}min_{flow}_base.npy`; the API adds it back.

Result — 30 min: 0.8794 / 0.8831 vs 0.8958 / 0.8974 (±1.8% / 1.6%). 60 min:
1.4713 / 1.4806 vs 1.4682 / 1.4763 (−0.2% / −0.3%), reported as a loss. The
per-key median offers only 0.53% headroom at 60 minutes (2.79% at 30), which
was the measured argument that calendar features were exhausted at 60.

Also in `v2`: `unknown_station_code` recorded in metadata (the served
`station_codes` mapping also contains live-ID bridges, so its length is not the
category count); offset table sized to include the unseen code; loading pads
short tables for compatibility. Slice analysis: the gain is off-peak — +3.2% on
weekends, +2.3% on the quiet 90% of stations, +11% overnight, ~0% at 15:00–18:00.

### `v3` — hourly weather (19–20 November 2026)

- Adds 10 weather features (8 base + `is_precipitating`, `is_cold`).
- 30 min: 0.8767 / 0.8758 (+2.1% / +2.4%) — barely moves.
- 60 min: 1.4249 / 1.4325 (+2.9% / +3.0%) — **the 60-minute gap closed**; busy-50
  falls from 5.81 / 5.86 to 5.39 against a 5.74 / 5.80 baseline.
- Reading: at 30 minutes the calendar already carries the signal; 60 minutes is
  the horizon where weather matters.
- Slice finding: `v3` improves the busiest 10% of stations (+1.3% / +1.8%) and
  weekends (+3.5% / +3.7%), but is **−2.1% / −1.7% at 07:00–09:00** — commuting
  is weather-insensitive and the extra features add variance there.
- New ops piece: `bikeflow-weather.timer` (systemd) archives the live forecast
  every 30 minutes.

### `v4` — declarative feature groups, calibration and more signals (20 November 2026)

The architectural change:

- `features.py` defines **named groups** and one `build()` used by training and
  serving. The group list and column order are stored in `metadata.json`; the
  API rebuilds the same matrix from the live weather archive and the stored
  station context. A model cannot be fed a different feature set than it was
  trained on.
- **27 features:**
  - `calendar` (6): station code, weekday, hour, minute slot, weekend, day of
    year.
  - `weather` (15): temperature, apparent temperature, precipitation, wind,
    humidity, cloud cover, snow depth, visibility, gusts, dew point, snowfall,
    `is_precipitating`, `is_cold`, `rain_last_3h`, `temp_anomaly_30d`.
  - `holiday` (3): US federal holiday observed in New York, day before, day
    after (Thanksgiving, Independence Day observed, etc., computed locally).
  - `station` (3): latitude, longitude, number of stations within 500 m.
- **Median offset** — the per-key constant is the L1-optimal median instead of
  the mean (one `lexsort` over the training rows, ~20 s per flow).
- **Validation shrinkage** — a weight λ on the correction is fitted on
  validation; 0 is the offset table, 1 the raw model. Reported test metrics
  include λ.
- Result: 30 min 0.8659 / 0.8649 (+3.3% / +3.6%), 60 min 1.3976 / 1.4023
  (+4.8% / +5.0%). Against `v2`, 60-minute departures fall 5.0%.
- Caveats recorded: λ hit its 1.5 cap on all four models (underfitting); the
  30-minute busiest-50 MAE is level with the baseline (3.26 / 3.24 vs 3.26 /
  3.27) although the average improves; the groups were added together, so
  holidays and station context are not isolated by an ablation.

Also fixed here: rolling weather features computed per cached month blanked the
first week of every month (2,338 empty hours → 167); they are now computed
after concatenation.

### `v5` — capacity check (20 November 2026)

Same features, **1,200 trees** max:

| Horizon | Flow | `v4` | `v5` | Change | λ `v5` | Trees used |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 30 min | departures | 0.866 | 0.866 | 0.0% | 1.50 | 172 (early stop) |
| 30 min | arrivals | 0.865 | **0.862** | −0.4% | 1.50 | 1,171 |
| 60 min | departures | 1.398 | **1.389** | −0.6% | 1.40 | 1,199 |
| 60 min | arrivals | 1.402 | **1.394** | −0.6% | 1.35 | 1,200 |

The mechanism confirms the gain: the 60-minute weights came off the 1.5 cap
where the trees used the extra capacity. 30-minute departures had already
early-stopped at 172 trees; 30-minute arrivals used 1,171 and still wants
amplification, so it is the one model with capacity left.

**Deployed as `v5`.** Base offset tables are byte-identical to `v4`'s (the
median does not depend on trees).

### What the numbers mean — and what they do not

- MAE is the average absolute error in trips per station per window. Lower is
  better.
- Gains are measured on a **single 14-day window**; 0.4–0.6% differences are
  inside the noise. The supporting evidence is mechanism (shrinkage moving off
  the cap) and slice analysis, not the point estimate alone.
- The model is better on 58.6% of `v2` windows; its edge is largest on weekends
  and quiet stations and weakest at the morning peak and the busiest stations at
  30 minutes.
- `risk_score` is an expected number of blocked trips in the window under a
  Poisson flow model (Skellam net change), not yet validated against outcomes;
  that is the Sprint 3 warning-quality evaluation.
- No lag features: only five weeks of snapshots exist, so a lag would be a
  train-only artifact serving could not reproduce. Revisit at ~6 months.
- Capacity and station lifecycle are approximated (first/last observed trip day).

---

## 6. The live-state correction (built, disabled)

**Motivation.** The calendar/weather model cannot see that a station is empty
right now, although the label is censored by availability: an empty station
cannot record departures.

**Implementation** (`src/bikeflow/live.py`, `live-features`, `train-live`):

- One row per (station, window) from the last raw snapshot before the window:
  bikes, docks, capacity, bike ratio, dock ratio, `is_renting`.
- `train-live` fits the residual around the deployed calendar forecast, holds
  out the last 20% of windows chronologically, writes the booster either way,
  and sets `enabled` only when the blend beats the calendar forecast. The API
  loads a correction only when that flag is set.
- Trained on the recovered 16–24 October overlap (871,170 rows at 30 min).

**Holdout result:**

| Horizon | Flow | Baseline | Calendar | Blended | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| 30 min | departures | 0.892 | 0.871 | 0.804 | +7.8% |
| 30 min | arrivals | 0.894 | 0.874 | 0.799 | +8.5% |
| 60 min | departures | 1.416 | 1.407 | 1.237 | +12.1% |
| 60 min | arrivals | 1.424 | 1.415 | 1.237 | +12.6% |

**Why it is disabled.** Every validation window improved — a warning sign. Two
checks:

1. **Ablation (30 min departures).** Forecast level alone (no live state) gives
   +7.1%; live state without the level gives +4.0% on 74% of windows. The gain
   is mostly a recalibration of the calendar model, not a state effect.
2. **Direction check.** Flows were inferred from consecutive snapshots (a
   one-bike step is a trip; multi-bike jumps are rebalancing), calibrated on
   October where the proxy captures 67.9% of labelled departures, then applied to
   12–19 November: the calendar model is +16.5% **above** the estimate and the
   blend would be +31.5% above it. October sits above the annual mean and
   November below it; the correction learned October's direction and would make
   November worse.

The four artifacts are deployed but `enabled: false` in `live_metrics.json`, with
the reason written in the file. Re-gate when November labels arrive.

---

## 7. Serving: API, queue, prediction log

`bikeflow serve --version <v>` runs a FastAPI app (uvicorn) bound to
`127.0.0.1:8000`, reached from the Mac through an SSH tunnel.

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | status, `model_version`, dataset hash, has_snapshot, `model_fallback`, `storage` |
| `GET /freshness` | snapshot age, `stale` flag, station count |
| `GET /stations` | latest eligible stations with bikes/docks/disabled counts, name, coordinates, capacity |
| `GET /stations/{id}` | current state plus both 30- and 60-minute forecasts |
| `GET /stations/{id}/history?minutes=&poll_id=` | archived availability for the sparkline (default last 60 minutes) |
| `GET /forecasts/{station_id}?horizon=30\|60` | flows, current/expected state, risk score, probabilities, recommendation, suggested quantity, snapshot provenance |
| `GET /map?horizon=` | every eligible station with forecast, state, coordinates and suggestion |
| `GET /queue?horizon=&limit=` | stations ranked by risk (expected blocked trips) |
| `GET /replay`, `GET /replay/{poll_id}?horizon=` | recorded moments and recorded snapshot + predictions in the `/map` shape |
| `GET /predictions?limit=` | the persisted prediction log |
| `GET /dashboard/` | the built React dashboard (when `dashboard/dist` exists) |
| `GET /openapi.json`, `/docs` | schema and interactive docs |

Serving logic:

- **Target** — the next full window boundary (`ceil(horizon)`), not "now".
- **Features** — the same `features.build` used in training, from the newest
  snapshot plus the live weather archive and the station context in metadata.
- **Offset + shrinkage** — prediction = offset table + λ × booster output.
- **Live correction** — added only if `live_metrics.json` enables it (currently
  off).
- **Clamping and state** — negative flows clamped to zero; expected bikes =
  bikes + arrivals − departures; expected docks = docks + departures − arrivals.
- **Stochastic risk** (`scoring.py`) — forecast departures and arrivals are
  independent Poisson counts; the net change is Skellam, computed exactly by
  convolving the two pmfs. `risk_score` = expected blocked departures
  `E[max(0, -(bikes + N))]` + expected blocked arrivals `E[max(0, N - docks)]`,
  in trips per window and uncapped. `p_empty`, `p_full` and both expected
  shortfalls are returned.
- **Capacity-based target** — `target_bikes` is the centre of the 95% Poisson
  service range on both sides (`req = λ + 1.645·√λ`). If both requirements fit,
  the target is `(req_bikes + active − req_docks) / 2`; otherwise the active
  slots split proportionally. With near-zero overnight flows the target is half
  the active slots, so full and empty stations get real, capacity-sized moves:
  a 14-bike / 0-dock station targets 6 (move −8), a 73-bike / 0-dock station
  targets 36 (move −37). `suggested_bikes = round(target) − bikes` and
  `imbalance_ratio = |suggested| / active`.
- **Priority and states** — `priority_score = risk_score + imbalance_ratio`.
  Critical when risk ≥ 0.5 or imbalance ≥ 0.5; warning when risk ≥ 0.05 or
  imbalance ≥ 0.25; normal otherwise. Stations whose active slots are below half
  their reported capacity are `inspect` (state `degraded`) and get no move;
  stations with 0 bikes and 0 docks are `unavailable`.
- **Recommendation** — `add_bikes` when the suggested move is positive,
  `remove_bikes` when negative, `monitor` when zero, `inspect` or `unavailable`
  as above.
- **Prediction log** — every forecast and queue row is written to `predictions`
  before its target window with issue time, target window, horizon, station,
  model version, snapshot poll id, flows, risk score, recommendation.
  Snapshot-level dedup updates a repeated call for the same snapshot; `/map`
  and `/queue` log once per target window and horizon, so a 60-second dashboard
  poll cannot grow the table without bound. Rows older than 30 days are
  pruned by the API at startup and by `bikeflow-prune.timer`; raw snapshots are
  never pruned.
- **Fallback** — if a booster is missing, the per-key offset table (the
  historical baseline) serves that flow and every response reports
  `model_fallback: true`; `/health` exposes it too and the dashboard shows a
  banner.
- **Storage** — `Store` in `store.py` uses PostgreSQL when
  `BIKEFLOW_DATABASE_URL` is set, otherwise SQLite in the data directory. Both
  run the same schema and queries. Tables: `polls`, `errors`, `predictions`;
  evaluation records are the Sprint 3 addition.
- Snapshot cache is 30 s; per-request store connections; stale snapshots are
  flagged rather than silently served.

### Dashboard and replay (Sprint 2)

- **Open it:** `ssh -f -N -L 8000:127.0.0.1:8000 bikeflow`, then
  `http://localhost:8000/dashboard/` (`/` redirects there). The API binds to
  `127.0.0.1` on the VPS and is not publicly exposed.
- **Live view** — Leaflet map of every eligible station coloured normal (green),
  warning (amber), critical (red), degraded (brown, inspect) or unavailable
  (grey); OSM tiles; click a station on the map or in the ranked queue. The
  queue is sorted by priority (risk + imbalance), shows the signed move as the
  main number (`−8 bikes`, `+19 bikes`) with target and risk in the subtitle,
  and hides rows with no move, risk below 0.01 and no inspection flag.
  The detail panel shows current bikes/docks/capacity, both 30/60-minute
  forecasts (departures, arrivals, expected state, risk, target, P(empty),
  P(full), suggestion), model version and issued/target timestamps, assumptions,
  and a 60-minute availability sparkline read from the raw snapshots.
  Trip-derived per-station arrival/departure history is explicitly noted as
  unavailable in this deployment.
- **Replay view** — the Live/Replay toggle lists recorded moments (polls with a
  prediction log; prefers moments that cover the selected horizon). The banner
  states snapshot time, prediction issue time, target window and model, and
  reads `RECORDED REPLAY … Not live data.` Map, queue, detail and history all
  come from the archived snapshot and the recorded predictions.
- **Edge states** — loading placeholder, unavailable/error banner with Retry,
  stale-snapshot banner (age > 600 s), fallback-model banner, and `unknown`
  stations in replay for stations without a recorded prediction.
- **Deep links** — `?station=…&horizon=30|60&mode=replay&poll=…`.
- **Build** — `cd dashboard && npm install && npm run build`; FastAPI mounts
  `dashboard/dist` at `/dashboard/`. Source and lockfile are committed; the
  built bundle is deployed with rsync.

---

## 8. Architecture and code map

### Modules

| Module | Responsibility |
| --- | --- |
| `src/bikeflow/gbfs.py` | discovery, HTTPS fetch, URL resolution |
| `src/bikeflow/collector.py` | 60 s poll loop, raw snapshots, store index, coverage |
| `src/bikeflow/trips.py` | monthly ZIP schema audit, SHA-256, row counts |
| `src/bikeflow/session2.py` | station mapping use, UTC windows, 30/60-min targets, eligibility, baseline v0 |
| `src/bikeflow/features.py` | named feature groups (`calendar`, `weather`, `holiday`, `station`), one `build()` |
| `src/bikeflow/weather.py` | Open-Meteo historical + live forecast cache, hourly join, derived features |
| `src/bikeflow/model.py` | training, offsets (mean/median), shrinkage, per-key helper, evaluation, artifacts |
| `src/bikeflow/live.py` | live-state features, correction trainer, promotion gate, serving features |
| `src/bikeflow/api.py` | FastAPI app, queue, map, detail, history, replay, prediction logging, dashboard static mount |
| `src/bikeflow/scoring.py` | Poisson/Skellam expected blocked trips, probabilities, optimal move, state classification |
| `src/bikeflow/store.py` | storage abstraction: SQLite and PostgreSQL, schema, dedup, retention, migration |
| `src/bikeflow/cli.py` | `collect`, `coverage`, `audit-trips`, `session2`, `train`, `train-live`, `live-features`, `weather-fetch`, `weather-collect`, `migrate-store`, `prune-predictions`, `serve` |
| `src/bikeflow/progress.py` | timestamped progress logging shared by every stage |
| `dashboard/` | React + Vite + Leaflet app: map, queue, station detail, replay |

### Feature groups (v4/v5)

| Group | Count | Columns | Source |
| --- | ---: | --- | --- |
| `calendar` | 6 | `station_code`, weekday, hour, minute slot, weekend, day of year | window timestamps |
| `weather` | 15 | temperature, apparent, precipitation, wind, humidity, cloud, snow depth, visibility, gusts, dew point, snowfall, precipitating, cold, rain last 3 h, 30-day temperature anomaly | Open-Meteo archived forecast |
| `holiday` | 3 | holiday, day before, day after | computed locally |
| `station` | 3 | latitude, longitude, neighbours within 500 m | verified mapping |

### Artifacts

```
data/models/
  v1/  v2/  v3/  v4/  v5/
    {horizon}min_{flow}.txt        LightGBM booster (4 files)
    {horizon}min_{flow}_base.npy   per-key offset table (4 files)
    metadata.json                  dataset hash, months, features, feature groups,
                                   station codes, unknown code, station context,
                                   calibration, weather source/digest, params
    metrics.json                   model vs baseline, busy-50, test windows, iters
  v2/live_*.txt, live_metrics.json live correction (disabled)
data/processed/
  session2/     3-month targets (v1)
  v2/           13-month targets (v2–v5), manifest, baseline_v0, station_spans
  live_2026-10_{30,60}min.parquet  live-state features over the overlap
  live_30min.parquet               live-state features for November
  proxy_2026-{10,11}_30min.parquet snapshot-derived flow proxies
data/raw/
  trips/        13 monthly ZIPs (8.1 GB)
  weather/      monthly forecast cache (base)
  weather_ext/  monthly forecast cache (extended)
data/weather/live_forecast.parquet  live hourly forecast (server)
data/observations.sqlite            18 MB: polls, errors, predictions
```

### Deployment topology (as of 16 December 2026)

- **Mac (training)** — 8 cores, 8 GB. All model training and target builds run
  locally; the VPS is serve-only.
- **Sydney VPS** (SSH alias `bikeflow`, port 3137, `/srv/bikeflow`) — 2 vCPU /
  3 GB; root disk 19 GB plus a 100 GB disk at `/data` holding the migrated
  snapshot archive.
- **systemd services:** `bikeflow-collector` (poll every 60 s, restart on
  failure), `bikeflow-api` (`serve --version v5`, `127.0.0.1:8000`, restart on
  failure), `bikeflow-weather.timer` (live forecast archive every 30 min),
  `bikeflow-prune.timer` (daily prediction retention, 30 days).
- **Database:** PostgreSQL 18 on the VPS, selected by `BIKEFLOW_DATABASE_URL`
  in `/etc/bikeflow.env` (mode 600, not in Git); SQLite remains the fallback
  when the variable is unset. Migrated 16 December: 68,178 polls, 128 errors,
  70,839 predictions deduplicated to 63,495.
- **Dashboard:** `dashboard/dist` built with Vite and served by FastAPI at
  `/dashboard/`; `/` redirects there.
- **Storage move (16 December 2026):** the live raw archive (68,249 files,
  14 GB) was moved from the 19 GB root disk to `/data/bikeflow_raw/gbfs` and
  symlinked at `/srv/bikeflow/data/raw/gbfs`, after root reached 93% full.
  Counts, bytes and checksums were verified before the swap; all files
  preserved, `/data/gbfs` and everything else left untouched.
- **Access:** `ssh bikeflow`, tunnel `ssh -f -N -L 8000:127.0.0.1:8000 bikeflow`.
- **Retired:** old Windows host and London host; their raw archives were moved
  to the second disk and merged.
- **Live numbers (16 Dec 2026 check):** 68,195 polls, 68,282 raw files (14 GB),
  46,486 predictions in PostgreSQL after retention and the target-window guard,
  128 errors, 2,520 stations, snapshot age under 60 s, `stale: false`,
  `/health` → `v5`, `storage: postgres`, `model_fallback: false`.

---

## 9. Engineering practices and decisions

### Workflow

- **Branch + PR.** Each piece of work on a feature branch with descriptive
  commits, issue references, a PR body listing changes, results and verification.
  PR #22 (`v2`, merged 19 Nov) and PR #23 (`v4` architecture, merged 20 Nov).
  Issue #21 tracks the 13-month retrain follow-ups and is closed.
- **Lint and tests.** `ruff check src tests`, `ruff format --check src tests`,
  `pytest -q`. **52 tests pass** (5 PostgreSQL-parametrized cases are skipped
  unless `BIKEFLOW_TEST_DATABASE_URL` points at a test database; 16 at Session
  4, 24 at v2, 32 at v3, 41 at v5, 52 after Sprint 2).
- **Active logging.** Every long-running stage prints timestamped UTC progress
  with elapsed seconds — stage boundaries, chunked loops, per-model steps — and
  flushes each line. Rule in `AGENTS.md`; helper in `progress.py`.
- **Data safety.** Raw artifacts are local-only (gitignored). No secrets in Git;
  `.env.example` only. Raw snapshots are never deleted.

### Memory work for the 8 GB laptop

The 13-month build is 40.3M rows at 30 minutes; the original code needed ~6.8 GB
before LightGBM started. Changes made for the fit, all measured:

| Area | Before | After | Effect |
| --- | --- | --- | --- |
| Station column in monthly frames | `string` object pointers | categorical over the matched set | ~2.4 GB saved over ~60M rows |
| Month selection | `strftime` twice on the full frame | integer day-index range | removes a ~1.5 GB transient |
| Dataset fingerprint | hash of a 4-column copy | one column at a time | removes a ~1 GB copy |
| Train/val/test split | three frame copies | boolean masks, slice columns | 38M rows not copied three times |
| Station encoding | per flow (4×) | per horizon (2×) | halves map/fillna passes |
| Per-key lookups | per station chunk | per month | 9× fewer index constructions |
| Target load | full sort by station string | Parquet order | avoids a 40M-row string sort |
| Horizon loop | both frames retained | previous released | halves peak for the second horizon |
| Weather join | merge would copy the frame | position assignment of float32 columns | 1.3–2.4 GB instead of a full copy |

Peak RSS: 2.9 GB (`v2`, 6 features), 3.8 GB (`v3`, 16 features), 4.8 GB (`v4`,
27 features), 4.2 GB (`v5`, 1,200 trees). `v2` took 20 min of compute, `v3` 74 min, `v4` 25 min, `v5` 49 min.

### Decisions worth remembering

- **13 months, not 12.** October 2025 – October 2026 inclusive, because the
  archives are monthly and October 2026 was available; it contributes only its
  first five days to training (before the validation boundary).
- **Keep the matched-only mapping** (2,130 stations); 74 inactive, 71 unmatched,
  2 renamed excluded and documented.
- **Keep every version** (`v1`–`v5`) side by side; `v1` remains for reference.
- **Report losses as losses** (`v2` at 60 minutes; `v3` at 07:00–09:00; the 30-
  minute busiest-50 tie in `v4`).
- **Do not fit on inferred labels.** The snapshot-delta proxy is a diagnostic,
  not a training target; training on it would teach the model the proxy's 32%
  undercount and the validation would be circular.
- **Promotion gate in the artifact.** `live_metrics.json` carries `enabled`;
  serving reads it. A losing candidate never reaches production.
- **No retention job on raw snapshots.** Prediction rows have a 30-day retention
  rule; raw snapshots and poll metadata do not.
- **PostgreSQL behind one interface.** `BIKEFLOW_DATABASE_URL` switches backend;
  SQLite remains the local default and the fallback.
- **Second baseline not added.** A saturated per-key Poisson model has its MLE
  at the per-key mean — exactly baseline v0 — so it would not add information;
  the L1/median analysis is the informative comparison. Card resolved with this
  rationale.
- **Bulk prediction logging is window-bounded.** `/map` and `/queue` log once per
  (target window, horizon, model); later calls in the same window serve without
  logging. Without this, the 60-second dashboard poll would log ~2,460 rows per
  minute (~3.5M/day).
- **No fixed low-water threshold.** The old `LOW_WATER = 3` rule capped every
  score at 3.0 and suggested ±3 for hundreds of stations, including a 2-bike,
  0-dock, capacity-22 station told to remove 3 bikes. Replaced by two layers:
  stochastic expected blocked trips for probability and a capacity-based
  service-level target for the move quantity (priority = risk + imbalance), with
  a degraded/inspect state for stations with disabled capacity.
- **Target beats risk-minimisation alone.** Minimising expected blocked trips
  directly collapsed to 0 moves at 04:00 when predicted flows were near zero;
  the target is the centre of the 95% Poisson service range, so off-balance
  stations always get a real quantity.
- **Bike counts are Poisson means.** Model predictions are medians from the L1
  objective, treated as Poisson rates; the risk is a modelled expectation, and
  Sprint 3's warning-quality evaluation is what will test it against outcomes.

---

## 10. Bugs found and fixed

A full 29-entry register is in `docs/PROJECT_GUIDE.md` (§11.2). The most
instructive ones:

| # | Symptom | Root cause | Fix |
| ---: | --- | --- | --- |
| 6 | API reads hung while the collector wrote | one SQLite connection shared across threads | per-request connections + 30 s snapshot cache |
| 7 | Unknown station id returned fake 0/0 state | no membership check | `404` with a pointer to `/stations` |
| 8 | Every station got the same prediction | models trained on trip IDs, live feed uses UUIDs | stored the live→trip bridge in metadata |
| 9 | 30-minute forecast targeted the 60-minute window | `ceil(30min) + 30min` | target is the next boundary: `ceil(horizon)` |
| 10 | Negative predicted flows | regression can emit small negatives | clamp at zero |
| 12 | Parquet targets were all zeros | timezone dropped by `.values` grouping | localise windows to UTC at the source; regression test |
| 13 | Baseline stage took 28+ min | per-station pandas loop (2,130 × 4) | vectorised grid/groupby, seconds |
| 16 | Collection died 24 Oct–4 Nov | Windows disk full (11.2 GB DB + 1.6 GB raw on 60 GB) | migrated to Ubuntu with a large disk |
| 17 | Database 11.2 GB for 8,023 polls | `observations` repeated each station's JSON | table removed; DB keeps polls/errors/predictions (18 MB) |
| 20 | systemd `status=203/EXEC` | venv Python under `/root`, unreadable by service user | copied runtime to `/opt/uv-python`, recreated venv |
| 26 | `session2` died silently at 13-month scale | casting a tz-aware object array to `datetime64[M]` kills the interpreter | integer month codes from a UTC-naive index; end-to-end test |
| 27 | `v2` `/queue` returned HTTP 500 (`index 715835 out of bounds`) | offset table sized by `max(station_code)`, but unseen stations map to `max + 1` | table covers the unseen code, fills unseen keys with the global mean, pads short tables on load |
| 28 | Unseen stations scored as a category that does not exist | `len(station_codes)` used as the unseen code, but the mapping also carries live-ID bridges (4,260 vs 2,130) | `unknown_station_code` stored in metadata; test covers the unseen-station path |
| 29 | Archive appeared to be missing 19,312 polls | migrated snapshots were on `/data`, a separate disk skipped by `find -xdev` | merged into the live archive; 29,412 of 29,437 present; 112 truncated files fall back to the previous intact poll |

---

## 11. Tests and verification

- **61 tests** across data foundation, session 2 targets, feature groups,
  weather, the live correction, model training, storage (SQLite and PostgreSQL),
  stochastic scoring (brute-force distribution check, examples, states), the API
  contract and the dashboard APIs (map, detail, history, replay, fallback,
  static mount).
- Coverage highlights: calendar-only features and train-only station encoding;
  the weather join by containing hour, missing hours, cache hits, month
  boundaries and the live archive; holiday flags (Thanksgiving, observed 4 July);
  station neighbour counts; unknown station codes; the no-labelled-overlap
  refusal; the promotion gate; a full `run_session2` end-to-end run; API
  forecasts, queue, prediction log, unseen station and weather model paths;
  `issued < target` for every persisted prediction.
- Verification sheets: `reports/sprint1/VERIFICATION.txt`,
  `reports/sprint2/VERIFICATION.txt` — single-line, copy-pasteable commands for
  the Mac and the VPS.
- Audit card: `reports/session-6/AUDIT_CARD.md` — opening script, demo sequence,
  numbers to know cold, Q&A, weakness script, do-nots, kept for the live audit
  with Pr. Hatim LECHGAR (19 November 2026).

---

## 12. Reports and artifacts

| Path | Content |
| --- | --- |
| `reports/first-session/REPORT.md` | Session 1: repository, collection check, February trip audit, mapping, diagnostic table |
| `reports/session-4/REPORT.md` | Host migration, 11.2 GB → 18 MB storage fix, systemd, retention decision |
| `reports/session-7/REPORT.md` | Sprint 2: PostgreSQL behind the storage abstraction, retention/dedup, dashboard, replay, verification |
| `reports/sprint1/REPORT.md` | `v1` models vs baseline, API, duplicate ride check, limitations |
| `reports/sprint2/REPORT.md` | 13-month retrain, the L2/L1 diagnosis, weather, feature groups, calibration, capacity, live correction, slices, bugs, data recovery |
| `reports/sprint1/model_vs_baseline.json` | `v1` metrics |
| `reports/sprint2/model_vs_baseline.json` | `v2` metrics |
| `reports/sprint2/model_vs_baseline_v3.json` | `v3` metrics |
| `reports/sprint2/model_vs_baseline_v4.json` | `v4` metrics |
| `reports/sprint2/error_slices_30min.json`, `error_slices_v3_30min.json` | slice analysis by hour, weekend, station busyness |
| `reports/session-6/AUDIT_CARD.md` | live audit script |
| `docs/PROJECT_GUIDE.md` | architecture, data rules, feature groups, results, issue register, timeline, status |
| `docs/eligibility.md` | eligibility rules for snapshots, targets and the queue |
| `ops/ubuntu-host.md` | Ubuntu host runbook: systemd units, PostgreSQL, retention, dashboard, tunnel, weather timer |
| `PLAN.md` | session/sprint plan with recorded scope changes |
| `README.md` | install, commands, endpoints, data notes |
| `data/models/v1..v5/` | model artifacts and metrics (local) |
| `data/processed/` | targets, manifests, live features, proxies (local) |

---

## 13. What is next

### Immediate — unlocked by the November archive

The **November 2026 trip archive is published on S3** (`202611-citibike-tripdata.zip`
returned HTTP 200 on 16 December). That creates labelled snapshots from 4
November onward and unlocks:

1. Download and audit `202611`, rebuild targets, and run `live-features` /
   `train-live` for the November overlap. The promotion gate decides `enabled`.
2. Re-check the calendar/weather model on November labels: the level bias that
   motivated the live correction can be measured directly instead of through
   the proxy.

### Sprint 2 — completed 16 December 2026

- PostgreSQL behind `store.py` with the same schema and queries as SQLite;
  `BIKEFLOW_DATABASE_URL` switches backends; migration and dedup verified.
- Prediction growth control: snapshot-key dedup, a target-window guard for
  `/map` and `/queue` (first call per window logs, later calls serve), and a
  30-day retention rule run at startup and by `bikeflow-prune.timer`.
- React dashboard served at `/dashboard/`: map with states, ranked queue with
  suggestions, station detail with both horizons/assumptions/sparkline, live and
  recorded replay modes, loading/stale/unavailable/fallback states.
- Detail and current state in `reports/session-7/REPORT.md`.

### Sprint 3 — robustness, security, evaluation

- JWT auth with operator/admin roles, rate limits, input validation, baseline
  fallback.
- Warning-quality evaluation against later snapshots: precision, recall, lead
  time, top-K capture.

### Sprint 4 — industrialization

- Docker for API, worker, database, training/prediction jobs.
- GitHub Actions CI/CD, object storage for raw snapshots (a second copy — the
  archive currently lives on one host), scheduled retraining with MLflow, drift
  checks, a promotion gate demonstrated with accepted and rejected candidates.

### Modelling backlog, in expected-value order

1. **Segment calibration** — per-hour or per-busyness shrinkage weights; peaks
   could fall back to the offset table. Fixes the 07:00–09:00 regression.
2. **Feature-group ablation** — did holidays and station context pay? They were
   added together; four 25-minute runs separate them.
3. **Rolling-origin evaluation** — 8 windows across 13 months with paired
   bootstrap; the current 14-day window cannot resolve 0.5%.
4. **Live state and censoring** — re-gate the correction with real labels; try
   availability-at-issue-time features.
5. **Two-part / Tweedie model** — 46% of 60-minute windows are zero.
6. **Quantile forecasts** (P10/P50/P90) — improve the decision even where MAE
   does not move.
7. **Lags and events** — once snapshot history is long enough; arenas/stadiums
   are hard to source but large at a few stations.

---

## 14. Reproduce from scratch

```sh
# Environment
uv sync --locked --extra dev
uv run pytest -q
uv run ruff check src tests

# Trip data — 13 monthly archives (Oct 2025 – Oct 2026)
for m in 202510 202511 202512 202601 202602 202603 202604 202605 202606 202607 202608 202609 202610; do
  curl --fail --location --retry 3 --output data/raw/trips/$m-citibike-tripdata.zip \
    https://s3.amazonaws.com/tripdata/$m-citibike-tripdata.zip
done

# Targets and baseline v0 (13 months)
uv run bikeflow session2 --months 202510 202511 202512 202601 202602 202603 202604 202605 202606 202607 202608 202609 202610 --out data/processed/v2

# Weather caches (historical forecast API)
uv run bikeflow weather-fetch --start 2025-10-01 --end 2026-11-03 --cache data/raw/weather
uv run bikeflow weather-fetch --start 2025-10-01 --end 2026-11-03 --cache data/raw/weather_ext

# v2: 13 months, L1 objective, mean offset
uv run bikeflow train --version v2 --targets data/processed/v2 --months 202510 202511 202512 202601 202602 202603 202604 202605 202606 202607 202608 202609 202610

# v3: + 10 hourly weather features
uv run bikeflow train --version v3 --targets data/processed/v2 --months 202510 202511 202512 202601 202602 202603 202604 202605 202606 202607 202608 202609 202610 --weather

# v4: feature groups, median offset, calibration
uv run bikeflow train --version v4 --targets data/processed/v2 --months 202510 202511 202512 202601 202602 202603 202604 202605 202606 202607 202608 202609 202610 --feature-groups calendar weather holiday station --weather-cache data/raw/weather_ext --offset median

# v5: same features, 1,200 trees (deployed)
uv run bikeflow train --version v5 --targets data/processed/v2 --months 202510 202511 202512 202601 202602 202603 202604 202605 202606 202607 202608 202609 202610 --feature-groups calendar weather holiday station --weather-cache data/raw/weather_ext --offset median --trees 1200

# Serving
uv run bikeflow weather-collect                      # archive the live forecast
uv run bikeflow serve --version v5 --port 8000

# Live-state correction over the October overlap
uv run bikeflow live-features --version v2 --start 2026-10-16 --end 2026-10-25 --horizon 30 --out data/processed/live_2026-10_30min.parquet
uv run bikeflow train-live --version v2 --live data/processed/live_2026-10_30min.parquet --horizon 30 --flow departures
```

On the VPS: `ops/ubuntu-host.md` documents the systemd units
(`bikeflow-collector`, `bikeflow-api`, `bikeflow-weather.timer`), the SSH tunnel
and the data layout.

---

## 15. Session 8 — Sprint 3 modelling improvements (16 December 2026, branch `feat/model-improvements`)

Implemented on a new branch (not merged to `main`, not deployed; production
continues serving `v5`). Full report: `reports/session-8/REPORT.md`.

### 15.1 What was added

| Capability | Code / command | Notes |
| --- | --- | --- |
| Rolling-origin evaluation | `src/bikeflow/evaluate.py`, `rolling-eval` | 6 chronological folds, 14-day validation/test windows, shared fold feature builds/offsets, per-variant MAE/bias/busy50/quiet25 slices, feature-group ablation configs |
| Withheld-station evaluation | `cold_start_eval`, `cold-start-eval` | Holds 15% of stations out of train/validation entirely, maps them to the unknown station code, keeps static context for area features, compares variants |
| Warning-quality evaluation | `src/bikeflow/warning_eval.py`, `warning-eval` | Archived GBFS snapshots for issue state and observed empty/full events in the target window; precision/recall/F1, calibration, per-window top-K precision/recall/lift, baseline imbalance, existing-vs-new failure split |
| November targets | `src/bikeflow/incremental.py`, `extend-targets` | Added `202611` archive (232.8MB, 3.73M raw rows) to `data/processed/v3`: 43,335,120 30-min rows, 21,667,560 60-min rows through 1 Dec 2026; old spillover rows summed correctly |
| Live-state retrain | `live.py` | Added `is_empty`/`is_full`; fixed live training to rebuild deployed model's full feature groups from metadata; combined Oct+Nov overlap (3.58M 30-min rows, 1.79M 60-min rows); retrained staged `v5_nov_live` |
| Poisson decision models | `model.py`, `api.py`, `train --poisson` | LightGBM Poisson objective with per-key offset `init_score`; `decision_model` in metadata; API uses Poisson mean boosters for scoring while L1 stays MAE reference; legacy `v5` unaffected |
| Shrinkage bins | `model.py`, `train --shrinkage hour\|busy` | Validation-only global/hour/busy-quartile weights; `calibration_weight` in serving |
| New feature groups | `features.py`, `school_calendar.py`, `static_data.py`, `events_data.py` | `daylight` (4), `school` (2 official NYC DOE closures/breaks), `area` (10), `events` (3); `static-features` built 2,130×10 table from PLUTO/ACS/LODES/TIGER/OSM; `events-fetch` cached 577 ESPN sports events for 4 venues (no concerts) |
| Tuning knobs | `cli.py` | `--num-leaves`, `--min-child-samples`, `--colsample`, `--learning-rate` |

### 15.2 Live-state November gate

| Horizon | Flow | Calendar MAE | Blended MAE | Improvement | Windows improved | Gate |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 30 min | departures | 0.6988 | 0.7001 | −0.19% | 47.5% | disabled |
| 30 min | arrivals | 0.6974 | 0.6947 | +0.39% | 70.0% | enabled |
| 60 min | departures | 1.2198 | 1.1967 | +1.89% | 88.2% | enabled |
| 60 min | arrivals | 1.2350 | 1.2122 | +1.85% | 84.6% | enabled |

The 7.8–12.6% October gain did not transfer; gains are real but narrow. Keep
staged, verify on December labels before production promotion.

### 15.3 Rolling-origin results (6 folds, 30-min departures, 50 trees, 20% station screen)

- `base_poisson` L1: 0.8654 MAE (+7.54% vs baseline), 6/6 folds better.
- Poisson decision model: **0.8448 MAE (+9.09%)** on the same folds/features —
  the biggest single modelling win of this batch.
- Shrinkage: hour 0.8632 (+7.82%), busy 0.8617 (+8.04%), both consistent 6/6.
- Static features `plus_static`: 0.8693 (+6.91%) and `plus_events`: 0.8698
  (+6.44%) did not beat base on this screen.
- `drop_holiday`: 0.8570 (+8.25%) was the best of the first batch.
- Follow-up: `no_holiday_base` (calendar/weather/station) L1 0.8627 (+7.80%),
  Poisson 0.8475 (+8.69%); `no_holiday_tuned` (no holiday, busy shrinkage,
  63 leaves, min child 80, colsample 0.8) **0.8410 (+10.10%)**, 6/6 folds
  better — best L1 result; light tuning paid here (Poisson base 0.8448).

### 15.4 Warning quality (v5, November snapshots)

Warning evaluation on `v5` over November snapshots (2,631,017 evaluable of
2,631,234 station-windows; 217 unevaluable; 1,269 windows; 10-minute sampling):
any-event rate 14.9% (new events 4.1%); flagged 60.1%, precision 24.6% /
recall 98.7%; critical precision 82.7% / recall 61.4%; new-any precision 6.6%
/ recall 98.0%; mean p_empty 0.0117 vs 6.9% observed, mean p_full 0.0167 vs
8.0% (under-calibrated); top-K priority lift 5.0×, p_empty 10.1×, p_full 9.7×,
new-event priority lift 2.6×; naive current-imbalance top-K precision 91.4%.
Inventory at horizon end (2-minute tolerance): 2,624,129 evaluable, 7,105
missing/out-of-tolerance; bikes MAE 0.8999, docks MAE 0.8737, bias +0.0019 /
+0.0221. Lead-time sample (10–11 Nov, 94/93/91 windows): any recall 96.5% /
93.9% / 89.1% at 30/60/120 min lead, critical recall 50.5% / 44.2% / 36.5%,
top-K priority lift 4.51/4.09/3.77.

### 15.5 Cold-start withheld stations

2 folds, 30-min departures, 25% station screen, 80 stations withheld completely
from train/validation and mapped to the unknown station code:

| Variant | Mean MAE | Constant median baseline |
| --- | ---: | ---: |
| `calendar_only` | 0.7038 | 0.7038 |
| `base_station` | 0.7087 | 0.7038 |
| `plus_static` | 0.7106 | 0.7038 |

Area/static features did not improve withheld stations on this screen; keep
them optional and report the negative result. (Production wiring for genuinely
new live station IDs to static context is also still needed.)

### 15.6 Verification

- `77 passed, 6 skipped` locally (skips need `BIKEFLOW_TEST_DATABASE_URL`);
  `ruff check src tests` passes.
- New tests cover all groups, static cached build, Poisson decision API,
  calibration bins, rolling folds/evaluation, warning metrics/outcomes,
  full-group API serving and cold-start evaluation.
- No destructive raw-data action; `202611` and static/event caches are additive;
  `main` and VPS services were not changed.


---

## 16. Sprint 3 completion and Sprint 1–3 compliance (24 December 2026, branch `feat/model-improvements`)

Sprint 3 is implemented on branch `feat/model-improvements` (PR #30, not merged
or deployed; VPS `main` continues serving `v5`). Full evidence:
`reports/sprint3/REPORT.md` and `reports/sprint3/VERIFICATION.txt`.

### 16.1 Security and robustness added

- `src/bikeflow/auth.py`: HS256 JWT (stdlib), PBKDF2-HMAC-SHA256 password
  hashing (`bikeflow hash-password`, `bikeflow generate-secret`),
  `operator`/`admin` roles, protected routes, `/auth/token`, `/auth/me`,
  `/admin/summary`, fail-closed secret/users-file config (mode 600, min 32-char
  secret, no plaintext fields), thread-safe per-IP sliding-window rate limits
  (120/min default; 10/min `/auth/token`) with 429/Retry-After/X-RateLimit
  headers, security headers, input path/query/body validation.
- React dashboard login/token/logout/session-expiry flow; detects
  `auth_enabled: false` for local dev (`BIKEFLOW_AUTH_REQUIRED=0` only for
  tests/dev).
- `api.py`: corrupt model load and inference exceptions/non-finite output fall
  back to historical offset tables with `model_fallback: true`; corrupt/missing
  snapshots return 503 explicit unavailable state; capacity/closed/new/removed
  station behavior tested.
- `gbfs.py`/`collector.py`: station-information validation (IDs, lat/lon,
  capacity) plus status disabled counts; metadata invalid counted/excluded;
  stale feed/station flags; raw payloads preserved; poll insert idempotent.
- `weather.py`: payload schema/timestamp/length/numeric/range validation.
- `store.py`: prediction log extended with `expected_bikes`, `expected_docks`,
  `state` + legacy SQLite/PostgreSQL migration (closes Sprint 1 logging
  requirement); `evaluations` table + `bikeflow record-evaluation` persist
  evaluation JSON summaries (Sprint 2 evaluation-records requirement).
- `warning_eval.py`: intermediate-snapshot empty/full labels, existing vs new
  failure split, unevaluable outcomes (`outcome_observed`), end-of-horizon
  inventory estimate matching with tolerance
  (`--snapshot-tolerance-minutes`, default 2) and inventory MAE/bias, and
  `warning-lead-eval --lead-times 30 60 120` lead-time capture. Flow MAE
  against released trip records remains separate (rolling/cold-start eval).

### 16.2 Compliance audit (Sprints 1–3)

Every requirement in `PLAN.md` (first/second working session, Sprint 1,
Sprint 2, Sprint 3) is mapped to code/tests/evidence in
`reports/sprint3/REPORT.md` §4. Notable fixes made during the audit:

- Added expected state fields to the persisted prediction log.
- Added weather payload validation, station-information validation and idempotent
  poll insertion.
- Added explicit inference-failure baseline fallback and corrupt/missing raw
  snapshot tests.
- Added end-of-horizon inventory evaluation with snapshot tolerance and
  unevaluable/missing outcome handling.
- Added lead-time warning evaluation and new-vs-existing failure reporting.
- Added explicit tests for DST/window boundaries, temporal leakage, duplicate
  ingestion, stale feeds, station additions/removals, capacity changes and
  quantity bounds.
- Documented staff rebalancing and censored-demand causal limitation.

Known gaps not hidden: `v6` 1200-tree production training not run (branch
candidates only), Postgres store tests require `BIKEFLOW_TEST_DATABASE_URL`
(skipped locally without Docker), warning sampling every 10 minutes, in-memory
per-process rate limits require shared storage if multiple API workers are used,
and events cover sports only.


---

## 17. Sprint 4 — cloud and industrialization (24 December 2026)

- Merged Sprint 3 PR #30 into `main`, configured VPS JWT auth (generated
  secret/users file `/etc/bikeflow-users.json` mode 600 owned by bikeflow;
  credentials in root-only `/root/bikeflow-sprint3-credentials.txt`), deployed
  login dashboard, verified protected roles/rate limits/inference fallback and
  PostgreSQL migration on production.
- Restored/tracked `.github/workflows/checks.yml`, `deploy.yml`, `collect.yml`,
  `audit.yml`; added Docker multi-stage build + Compose stack (postgres, api,
  collector, weather, prune, trainer profile, optional MLflow/Airflow profile
  and DAG). CI passed (Python/dashboard/compose/Docker image build/smoke);
  deploy workflow synced `main`, copied dashboard, restarted services and
  verified health (run 51552140827).
- Public access: provider NAT does not forward ports 80/443 (Caddy HTTP-01
  failed), so Caddy was disabled and Cloudflare quick tunnel
  (`ops/bikeflow-public.service`) provides public HTTPS with JWT login
  enforced; quick-tunnel URL is ephemeral unless a named tunnel/domain is set.
- Backups: `ops/backup.sh` and daily timer; archive with PostgreSQL dump,
  models/reports and SHA256SUMS copied off-host to `backups/` on the Mac and
  verified by checksum; restore drill into a temporary PostgreSQL database
  passed. Raw snapshot backup is opt-in (`BIKEFLOW_BACKUP_RAW=1`, rclone/S3
  remote) and remains dependent on object-storage credentials.
- Drift: `bikeflow drift-check` + daily systemd timer writes
  `data/drift_latest.json` and an `evaluations` row.
- MLOps: `bikeflow log-experiment` writes versioned experiment records (and
  optional MLflow logging), `bikeflow promotion-gate` compares candidate vs
  active on identical chronological rows. Demonstrated accepted candidate
  (`v5` vs `v1`, +21.49% mean MAE improvement, all checks pass) and rejected
  candidate (`v4` vs `v5`, only +0.04% improvement below 0.5% threshold).
- Active model/rollback: `ops/bikeflow-api.service` reads
  `data/active_model`; `ops/activate-model.sh` validates and switches
  atomically; rollback drill recorded in `reports/sprint4/REPORT.md`.
- Full 1200-tree `v6` candidate training was started locally but cancelled
  after the first flow remained in training for >10 minutes (expected
  multi-hour run); no partial artifacts were kept and production remains `v5`.
  The Compose trainer profile and Airflow DAG are the scheduled path for it.
- Remaining known limits: quick-tunnel URL is ephemeral; raw snapshots not
  off-host backed up without object-storage credentials; optional MLflow/
  Airflow profiles were config-validated but not run on the 3GB VPS.
