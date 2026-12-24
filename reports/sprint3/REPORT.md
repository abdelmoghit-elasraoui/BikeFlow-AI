# Sprint 3 — robustness, security and evaluation

Branch: `feat/model-improvements` (same PR #30; not merged/deployed) · 24 December 2026

This report closes Sprint 3: it documents the security/robustness work,
the warning-quality and inventory/lead-time evaluation, and the audit of
Sprints 1–2 against `PLAN.md`.

## 1. Security

Implemented in `src/bikeflow/auth.py` and wired into `src/bikeflow/api.py`:

- **JWT authentication (HS256)** with compact stdlib tokens containing
  `sub`, `role`, `iat`, `exp`, `jti`; signature, algorithm, expiry, active-user
  and role-change checks on every request. No extra dependency.
- **Roles**: `operator` and `admin`. `operator`/`admin` can use `/stations`,
  `/forecasts/*`, `/queue`, `/map`, `/replay*`, `/stations/*/history`,
  `/auth/me`. `admin` additionally accesses `/predictions` and
  `/admin/summary`. `/health`, `/freshness`, `/auth/token`, `/docs` and the
  static dashboard login screen are public.
- **Login**: `POST /auth/token` with JSON `{username,password}` returns a
  short-lived bearer token (`BIKEFLOW_JWT_TTL_SECONDS`, default 3600).
  `GET /auth/me` returns the authenticated username/role.
- **Password hashing**: PBKDF2-HMAC-SHA256 with per-password random salt and
  at least 100,000 iterations (default 260,000), constant-time comparison,
  CLI `bikeflow hash-password`. User records accept only `password_hash`;
  plaintext password fields are rejected.
- **Secret management**: `BIKEFLOW_JWT_SECRET` (>= 32 chars, CLI
  `generate-secret`), `BIKEFLOW_USERS_FILE` (must be mode 600) or
  `BIKEFLOW_USERS_JSON`; no secrets in Git. The API fails closed when auth is
  required and configuration is missing/insecure.
- **Input validation**: path IDs (`station_id`, `poll_id`) are length/pattern
  checked; query bounds (`minutes`, `limit`, `horizon`), boolean/enums, JSON
  body fields all return 422 on invalid input. Every endpoint has explicit
  validation.
- **Rate limits**: thread-safe in-memory sliding window per client IP;
  default 120 requests/min, separate 10/min bucket for `/auth/token`;
  `429` with `Retry-After` and `X-RateLimit-*` headers. Security headers added
  (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`,
  `Permissions-Policy`). Single uvicorn worker in systemd; documented.
- **Dashboard auth**: React login screen (`operator`/`admin`), bearer token in
  browser storage, sign-out, automatic session-expiry handling; when the API is
  explicitly configured with `BIKEFLOW_AUTH_REQUIRED=0` for local dev the UI
  detects `auth_enabled: false` and skips login.
- **Fallback/reliability**: corrupt/missing model artifacts are treated as
  baseline fallback; inference exceptions or non-finite outputs fall back to
  the historical offset table and set `model_fallback: true`; missing or
  corrupt snapshots return explicit 503 responses.

Configuration and host runbook: `ops/ubuntu-host.md` ("Sprint 3 API security").

## 2. Data validation and robustness

- **GBFS**: `validate_information` checks station ID, lat/lon bounds, capacity;
  `validate_status` checks counts/flags, disabled counts when present and
  `last_reported`; collector counts invalid metadata, stale stations/stale feed
  and excludes them from eligible count. Raw payloads are preserved before DB
  writes. Poll inserts are idempotent (`ON CONFLICT(id) DO NOTHING`); prediction
  rows still upsert on the dedup key.
- **Weather**: `validate_weather_payload` validates hourly object, non-empty
  valid timestamps, all required variables, length alignment, numeric types and
  plausible physical ranges; malformed payloads raise/retry instead of becoming
  silent NaNs. Null individual measurements remain allowed (Open-Meteo emits
  them). HTTP retries with exponential backoff exist for GBFS and weather.
- **Stale/missing states**: API `/health`, `/freshness`, `/stations`, `/map`,
  `/queue`, `/forecasts` return explicit degraded/503 responses when snapshots
  are missing or corrupt, never fabricated zeros.
- **Station changes/capacity**: closed/non-renting/zero-slot stations are
  excluded from actionable queue/map; new unseen stations map to the unknown
  station category and still receive baseline-backed forecasts; current
  snapshot capacity is read on each request; removed stations disappear from
  the live map and history.
- **Estimates in prediction log**: prediction rows now also store
  `expected_bikes`, `expected_docks`, `state` (in addition to station, issue
  time, horizon, target interval, model version, snapshot reference, flows,
  risk, recommendation), with schema migration for legacy SQLite/PostgreSQL
  tables. This closes the Sprint 1 logging requirement.
- **Evaluation records in the store**: `evaluations` table added to both
  SQLite/PostgreSQL schemas with `Store.save_evaluation`, `evaluations`,
  `count_evaluations` and CLI `bikeflow record-evaluation --name ... --file ...`;
  prediction retention never deletes evaluation records (explicit retention
  strategy: evaluations kept, predictions 30 days, raw snapshots/polls kept).
- **Causal limitation (documented)**: staff rebalancing and demand constrained
  by empty/full stations (stations with no bikes cannot record departures)
  affect both observed flows and observed failure events. Public data cannot
  identify latent demand or establish the causal benefit of dispatch
  recommendations; warning metrics measure predictive association/skill, not
  causal impact.

## 3. Warning-quality evaluation (Sprint 3)

`src/bikeflow/warning_eval.py` (`warning-eval`, `warning-lead-eval`):

- Defines empty/full events as observed anywhere in the forecast horizon from
  intermediate archived GBFS snapshots, samples outcomes every
  `--sample-minutes` (10 min used in report; documented limitation that shorter
  transients between samples are missed).
- Issue state is the last snapshot at or before the target window (or before
  `window - L` for lead-time evaluation). Distinguishes stations already empty
  or full at issue time from newly failing stations (`new_empty`, `new_full`,
  `new_any`).
- Marks outcomes with no observed intermediate snapshot as unevaluable
  (`outcome_observed`), and excludes them from precision/recall rather than
  counting them as negatives; reports `rows_total`, `unevaluable_rows`.
- **Station inventory estimate evaluation**: compares `expected_bikes_after`
  and `expected_docks_after` against the closest GBFS snapshot to the horizon
  end within `--snapshot-tolerance-minutes` (default 2 min); missing/out-of-
  tolerance end snapshots are reported as `inventory_missing_rows`, not zero
  error. Reports MAE and bias for bikes and docks.
- **Lead-time evaluation**: `warning-lead-eval --lead-times 30 60 120` moves
  the issue snapshot earlier while keeping the target window and outcome fixed;
  reports flag rate, precision/recall for any/critical/new failures and top-K
  lift at each lead.
- **Flow accuracy remains separate**: trip-archive arrival/departure MAE is
  measured in rolling/cold-start evaluation against subsequently released trip
  records; inventory/snapshot warning metrics are separate and never used as
  trip flow ground truth.

[SPRINT3_WARNING]

[SPRINT3_LEAD]

## 4. Sprint 1–3 compliance audit against `PLAN.md`

| Plan requirement | Status | Evidence |
| --- | --- | --- |
| First session: GBFS collector, retries, raw payload retention, mapping, audits, docs | Done | `gbfs.py`, `collector.py`, `trips.py`, tests/test_data_foundation.py, reports/first-session |
| Second session/Sprint 1: 12-month extension (13 months delivered), checksums, UTC + America/New_York DST, partitioned Parquet 30/60 min, eligibility, baseline v0 | Done (scope change recorded) | `data/processed/v3/manifest.json`, session2.py, tests/test_session2.py, PLAN sprint scope note |
| Sprint 1: LightGBM pooled models, chronological split, untouched test, MAE/busy/horizon metrics, versioned artifacts | Done | `model.py`, `data/models/v1..v5`, reports/sprint1 & sprint2 |
| Sprint 1: live availability/disabled assets combined transparently, capacity-aware recommendation, warning/priority score | Done | `scoring.py`, `api.assess_stations`, tests/test_scoring.py, sprint 2 report |
| Sprint 1: endpoints current stations/forecasts/queue/detail/health/freshness | Done | `api.py`, tests/test_sprint1.py |
| Sprint 1: prediction log station, issue time, horizon, target interval, model version, snapshot ref, flows, estimated state, recommendation | Done (completed Sprint 3) | `store.py` extended columns + migrations, API logging, tests/test_store.py & test_sprint1 |
| Sprint 2: weather historical forecast cache + live archive, no leakage | Done | `weather.py`, data/raw/weather_ext, tests/test_weather.py |
| Sprint 2: feature groups, holidays, station context, median offset, shrinkage, weather signals | Done | `features.py`, `model.py`, tests/test_features.py, sprint 2 report |
| Sprint 2: PostgreSQL behind storage abstraction, SQLite fallback, retention, dedup; station metadata/snapshots/predictions/evaluation records | Done (evaluation records table added in Sprint 3 audit) | `store.py`, tests/test_store.py (Postgres tests available with env), session-7 report |
| Sprint 2: React dashboard map/queue/detail/states/replay/stale/fallback | Done | `dashboard/src`, `/dashboard/`, tests static serving + dashboard build |
| Sprint 2: live-state correction + promotion gate (disabled pending labels) | Done; re-gated on November in Sprint 3 branch | `live.py`, reports/session-8 & sprint3 |
| Sprint 3: feed/weather validation, closed/unavailable exclusion | Done | `gbfs.py`, `collector.py`, `weather.py`, tests/test_sprint3.py |
| Sprint 3: retries, rate limits, missing observations, duplicate ingestion, capacity changes, station additions/removals, inference failures | Done | tests/test_security.py, tests/test_sprint3.py, `auth.py`, `api.py`, `store.py`, `collector.py` |
| Sprint 3: historical baseline fallback and explicit unavailable state | Done | `api.py`, tests/test_security.py, tests/test_sprint1.py |
| Sprint 3: JWT operator/admin, password hashing, secret management, input validation, API rate limits | Done | `auth.py`, `api.py`, dashboard login, tests/test_security.py, ops/ubuntu-host.md |
| Sprint 3: inventory estimate evaluation, matching tolerance, unevaluable missing outcomes | Done (new metrics; see §3) | `warning_eval.py`, tests/test_improvements.py |
| Sprint 3: empty/full anywhere in horizon, intermediate snapshots, sampling limitation, existing vs new failures | Done | `warning_eval.py`, metrics/output, tests/test_improvements.py |
| Sprint 3: warning precision/recall/lead time/top-K vs current availability | Done | `warning_eval.py`, `warning-lead-eval`, report §3 |
| Sprint 3: arrival/departure accuracy vs released trip records, not inventory | Done | `evaluate.py` rolling/cold-start, report §3 separation |
| Sprint 3: leakage, mapping, boundary/DST, duplicate ingestion, stale feeds, quantity bounds checks | Done | tests/test_sprint3.py, tests/test_session2.py, tests/test_features.py, tests/test_data_foundation.py, tests/test_scoring.py |
| Sprint 3: documented causal limitation of rebalancing/censored demand | Done | §2 above, docs/PROJECT_GUIDE, road_so_far |
| Sprint 3 completion evidence: tested failure handling, protected routes, report separating flow accuracy from station-risk performance | Done | test suite, §1–§3, reports/sprint3/REPORT.md |

Known honest gaps/notes:
- Full 1200-tree `v6` production training was not run locally; `v5` remains the
  deployed production model and Sprint 3 modelling candidates stay on the
  branch (PR #30).
- Local Postgres-specific store tests are skipped unless
  `BIKEFLOW_TEST_DATABASE_URL` is set (Docker Postgres was not running during
  final local test); SQLite tests pass, and the PostgreSQL schema migration
  (`expected_bikes`/`expected_docks`/`state`, `evaluations` table) was verified
  separately on a temporary PostgreSQL database on the VPS host and dropped
  afterwards.
- Warning sampling uses 10-minute snapshots; shorter events are missed.
- Rate limits are per-process (single uvicorn worker); multi-worker deployment
  would need a shared limiter.
- Events feed covers sports only; warning calibration remains low for `v5`.
