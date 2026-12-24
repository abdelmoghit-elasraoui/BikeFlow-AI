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
  corrupt live weather archives degrade to NaN features instead of HTTP 500;
  missing or corrupt snapshots return explicit 503 responses.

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

### Flow accuracy vs station-risk metrics (kept separate)

Arrival/departure accuracy is measured only against subsequently released trip
records (trip archives), never against net station inventory changes:

- Deployed `v5` on the untouched 14-day test window (20 Oct–2 Nov 2026):
  30-min MAE 0.8659 departures / 0.8615 arrivals vs baseline 0.8958/0.8974
  (+3.34%/+4.00%); 60-min MAE 1.3892/1.3941 vs 1.4682/1.4763 (+5.39%/+5.57%).
  Full tables: `reports/sprint2/REPORT.md`.
- Rolling-origin branch screen (6 chronological folds, 30-min departures):
  L1 base 0.8654 (+7.54%), Poisson decision model 0.8448 (+9.09%), tuned
  no-holiday model 0.8410 (+10.10%). Full tables: `reports/session-8/REPORT.md`.
- Warning/inventory metrics below use archived GBFS snapshots (empty/full
  events and end-of-horizon station inventory) and are reported separately;
  they answer what a dispatcher sees, not trip-flow MAE.

### Warning-quality results (v5, November snapshots, 30-minute horizon)

`warning-eval` on deployed `v5` over 4–30 November 2026 snapshots (1,269
windows, 10-minute sampling, 2-minute end-snapshot matching tolerance):

| Metric | Value |
| --- | ---: |
| Evaluable rows / total | 2,631,017 / 2,631,234 (217 unevaluable) |
| Observed windows | 1,269 |
| Event rate any / empty / full | 14.94% / 6.91% / 8.05% |
| New event rate any / empty / full | 4.06% / 1.86% / 2.21% |
| Already empty / full at issue | 5.57% / 6.42% |
| Flagged rate (warning or critical) | 60.08% |
| Critical rate | 11.09% |
| Flag any precision / recall / F1 | 0.246 / 0.987 / 0.393 |
| Critical precision / recall / F1 | 0.827 / 0.614 / 0.705 |
| New any precision / recall / F1 | 0.066 / 0.980 / 0.124 |
| Empty precision / recall / F1 | 0.114 / 0.993 / 0.205 |
| Full precision / recall / F1 | 0.131 / 0.982 / 0.232 |
| Mean p_empty vs observed empty rate | 0.0117 vs 0.0691 |
| Mean p_full vs observed full rate | 0.0167 vs 0.0805 |

Top-K per-window precision and lift (over base event rate):

- priority vs any event: P@10 0.752 (lift 5.03), P@20 0.754, P@50 0.750
- priority vs new events: P@10 0.106 (lift 2.61)
- p_empty vs empty: P@10 0.700 (lift 10.13)
- p_full vs full: P@10 0.782 (lift 9.72)
- naive current-imbalance availability baseline vs any: P@10 0.914 (lift 6.12)

Station inventory at horizon end (expected state from forecast vs closest GBFS
snapshot within 2 minutes):

- evaluable rows: 2,624,129; missing/out-of-tolerance rows marked unevaluable: 7,105 (0.27% of total)
- inventory bikes MAE 0.8999, bias +0.0019
- inventory docks MAE 0.8737, bias +0.0221

Interpretation: `v5` flags ~60% of station-windows, giving very high recall
(98.7%) for any failure but low precision (24.6%); the critical flag is more
useful (82.7% precision, 61.4% recall for any event; for newly failing stations
recall 98.0%, precision 6.6%). Probabilities are badly under-calibrated: mean
p_empty 0.0117 vs 6.9% observed, mean p_full 0.0167 vs 8.0% observed — the
median-vs-Poisson-mean bias identified in review. Ranking has real lift
(priority ~5x, p_empty ~10x, p_full ~9.7x), but the naive current-imbalance
baseline has higher top-K precision (91.4%) because persistent failures dominate
; detecting *new* failures (4.1% of rows) is harder (priority lift 2.6x).
Inventory MAE is ~0.9 bikes/docks with tiny bias, showing the flows give a
reasonable expected state on average, but this does not capture tails/probability
calibration. Sampling every 10 minutes misses shorter transients.

**Lead-time sample** (10–11 Nov 2026, 30-min horizon, 10-minute sampling, issue snapshot moved back L minutes; 91–94 windows per lag):

| Lead | Windows | Flagged rate | Any precision | Any recall | Critical precision | Critical recall | New-any recall | Top-K priority P@10 (lift) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 120 min | 91 | 59.0% | 0.248 | 0.891 | 0.605 | 0.365 | 0.818 | 0.618 (3.77×) |
| 60 min | 93 | 59.0% | 0.260 | 0.939 | 0.697 | 0.442 | 0.888 | 0.670 (4.09×) |
| 30 min | 94 | 59.1% | 0.267 | 0.965 | 0.770 | 0.505 | 0.935 | 0.738 (4.51×) |

Warning recall decays gradually with lead time (96.5% at 30 min, 93.9% at 60 min, 89.1% at 120 min; new failures 93.5% → 88.8% → 81.8%) while flag rate stays ~59%; critical precision/recall also decay with lead. This is a sampled 2-day check; the full November run is much larger and uses the same target-window definition. Sampling every 10 minutes and evaluating issue snapshots at L minutes earlier are documented limitations; missing intermediate outcomes are marked unevaluable rather than false negatives.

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


## 5. Verification and test evidence

- Local test suite: **99 passed, 7 skipped** with
  `pytest -q -W ignore::DeprecationWarning`; the seven skips are the
  Postgres-parametrized store tests when `BIKEFLOW_TEST_DATABASE_URL` is unset
  (Docker Postgres was not running during the final local run). SQLite store
  tests, including legacy-table migration, pass.
- Lint/format: `ruff check src tests` and `ruff format --check src tests` pass.
- PostgreSQL schema check: `Store.init_schema()` plus the new
  `expected_bikes`/`expected_docks`/`state` and `evaluations` paths were run
  against a temporary PostgreSQL database on the VPS host (created under the
  postgres superuser, owned by `bikeflow`, then dropped); result
  `POSTGRES_SCHEMA_OK postgres 3.0 critical`, idempotent second
  `init_schema()` included.
- Dashboard: `cd dashboard && npm run build` succeeds (Vite production bundle).
- Security tests (`tests/test_security.py`): password-hash round trip and
  plaintext rejection, JWT signature/tamper/expiry/role claims, fail-closed
  configuration and users-file permission check, login/roles/protected routes
  (401/403/200), rate limits and headers, input-validation 422s, inference
  fallback, missing/corrupt snapshot 503s, closed/new/removed station and
  capacity-change behaviour, missing live-weather archive handling.
- Robustness tests (`tests/test_sprint3.py`): station-information and status
  validation, stale feed/station exclusion, duplicate poll idempotency, weather
  payload schema/range validation, HTTP retry for weather and GBFS, DST
  calendar transitions, label-free feature build/no weather look-ahead, and
  quantity/risk bounds.
- Warning tests (`tests/test_improvements.py`): thresholds/outcomes, existing vs
  new failure metrics, unevaluable missing outcomes, 2-minute inventory
  snapshot matching tolerance and inventory MAE, lead-time evaluation.
- Exact commands: `reports/sprint3/VERIFICATION.txt`.
