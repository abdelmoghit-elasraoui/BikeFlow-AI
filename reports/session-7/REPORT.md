# Sprint 2 — integration and frontend

Completed 16 December 2026. Teacher milestone: Session 7.

This report closes Sprint 2. The sprint carried three items from Sprint 1
(13-month trips, weather join, PostgreSQL with retention) and its own work
(React dashboard, replay, prediction growth control). All ten Sprint 2 cards are
Done on the project board.

## 1. What shipped

| Area | Delivered |
| --- | --- |
| Data | 13-month trip history (Oct 2025–Oct 2026), 50,472,470 trips; models `v2`–`v5`; weather cache and live archive |
| Storage | `Store` abstraction: SQLite or PostgreSQL selected by `BIKEFLOW_DATABASE_URL`; PostgreSQL 18 running on the VPS with the full log migrated |
| Growth control | Prediction dedup on two levels and a retention rule (30 days); daily `bikeflow-prune.timer`; raw snapshots never pruned |
| API | Station coordinates/name, `/map`, `/stations/{id}`, `/stations/{id}/history`, `/replay`, `/replay/{poll_id}`, suggested quantities, four-state classification, `model_fallback` flag and baseline fallback |
| Dashboard | React + Vite + Leaflet app served at `/dashboard/`: map, ranked queue, station detail, both horizons, assumptions, timestamps, availability sparkline, live/replay modes, edge states |
| Operations | systemd units for collector, API, prune timer and weather timer; `/etc/bikeflow.env` (mode 600, not in Git); runbook updated |

## 2. Storage abstraction and PostgreSQL

### Design

`src/bikeflow/store.py` is the single data-access layer. Every operation is
written once with `?` placeholders and translated for PostgreSQL; both backends
run the same schema.

```
BIKEFLOW_DATABASE_URL=postgresql://bikeflow:<secret>@127.0.0.1:5432/bikeflow
# unset → sqlite:///<data-dir>/observations.sqlite
```

- Tables: `polls` (the snapshot index), `errors`, `predictions`.
- Raw GBFS snapshots remain gzip files on `/data`; the database is only an index
  and the prediction log.
- Connections are short-lived (SQLite WAL for the collector/API concurrency;
  PostgreSQL connections from `psycopg`).

### Prediction growth control

Two mechanisms, because the dashboard made the original growth worse:

1. **Snapshot dedup** — unique key
   `(snapshot_poll_id, target_window_utc, horizon_min, station_id, model_version)`.
   A repeated `/queue` or `/forecast` call for the same snapshot updates one
   row instead of logging again.
2. **Target-window guard** — `/map` and `/queue` are polled by the dashboard
   every minute while the target window only changes every 30 or 60 minutes.
   The first call in each `(target window, horizon, model)` logs the station
   predictions; later calls in the same window serve without logging. Without
   this, a 60-second dashboard poll would add ~2,460 rows every minute
   (~3.5M/day). Single-station forecasts keep snapshot-level dedup so repeated
   views still update the same row.

**Retention:** `prune_predictions` deletes `predictions` rows older than 30 days
(`BIKEFLOW_PREDICTIONS_RETENTION_DAYS`, default 30). It runs at API startup and
via `bikeflow-prune.timer` daily at 04:15. Raw snapshots, poll metadata and
errors are kept. The migration pruned nothing; the first API start removed
predictions from 21 October–16 November under the new rule.

### Migration and deployment

- PostgreSQL 18 installed on the VPS; role `bikeflow`, database `bikeflow`,
  password generated and stored only in `/etc/bikeflow.env` (`chmod 600`).
- `bikeflow migrate-store --sqlite data/observations.sqlite --to "$BIKEFLOW_DATABASE_URL"`:
  source 68,178 polls, 128 errors, 70,839 predictions → after dedup
  **63,495 predictions** in PostgreSQL (7,344 duplicate groups removed, latest
  kept).
- Services restarted with the env file; `/health` reports
  `"storage": "postgres"`, `model_version: v5`.
- Verified live: collector writes one poll per minute through PostgreSQL;
  predictions were logged through PostgreSQL from `/queue`; `replay_moments`
  returns 16 recorded moments.

## 3. Dashboard

### API additions

| Endpoint | Purpose |
| --- | --- |
| `GET /map?horizon=30\|60` | Every eligible station with current state, coordinates, both flows, expected state, warning score, recommendation, suggested quantity, state |
| `GET /stations/{id}` | Current state, capacity and coordinates, plus both horizon forecasts |
| `GET /stations/{id}/history?minutes=60&poll_id=` | Recent archived availability from the raw snapshots (default: last hour; capped at 360 minutes) |
| `GET /replay?limit=50` | Recorded moments: polls that have a prediction log, with per-horizon counts |
| `GET /replay/{poll_id}?horizon=` | The recorded snapshot + recorded predictions in the same shape as `/map`, with `replay: true` |
| `GET /stations` | Now also returns `name`, `latitude`, `longitude`, `capacity` |

Response additions:

- `suggested_bikes` — positive to add, negative to remove, 0 for monitor or
  unavailable (e.g. `+3` for a shortage of 3).
- `state` — `normal`, `warning`, `critical` (add/remove with warning ≥ 1.5),
  `unavailable` (no usable bikes or docks); replay rows without a recorded
  prediction are `unknown`.
- `model_fallback` — true when a missing booster made the offset table (the
  historical baseline) serve a flow. `/health` reports it too, and the UI shows
  a banner.

### Frontend (`dashboard/`)

Vite + React + Leaflet, built to `dashboard/dist` (310 KB JS, 22 KB CSS gzip
95 KB) and mounted at `/dashboard/`; `/` redirects there.

- **Map** — every eligible station as a colour-coded marker (normal green,
  warning amber, critical red, unavailable grey, no-prediction blue-grey), OSM
  tiles, tooltips with bikes/docks/recommendation, click to select, legend.
- **Ranked queue** — sorted by warning score, with recommendation, suggested
  quantity (`+3 bikes`, `−2 bikes`), current bikes → expected bikes; state
  counts.
- **Station detail** — current bikes/docks/capacity, both 30- and 60-minute
  cards with departures, arrivals, expected bikes/docks, warning score,
  recommendation, suggested quantity, model version, issued and target
  timestamps; forecast assumptions; 60-minute availability sparkline read from
  archived snapshots; explicit note that trip-derived per-station
  arrivals/departures history is not available in this deployment.
- **Replay** — Live/Replay toggle; recorded-moment picker (prefers moments with
  coverage for the selected horizon); amber `RECORDED REPLAY` badge and banner
  showing snapshot time, prediction issue time, target window and model; queue,
  map, detail and history all read from the recorded snapshot; refresh does not
  recompute.
- **Edge states** — loading placeholder, unavailable/error banner with Retry,
  stale-snapshot banner (age > 600 s), fallback-model banner, empty/no-prediction
  states, and explicit `unknown` stations in replay.
- **Deep links** — `?station=…&horizon=30|60&mode=replay&poll=…` (used for
  verification and shareable views).
- Verified headless in Chrome: live map + queue, selected-station detail with
  both horizons and sparkline, and recorded replay at 60 minutes.

Run locally:

```sh
uv run bikeflow serve --version v5 --port 8000
cd dashboard && npm install && npm run dev   # proxies /map, /stations, /replay to 127.0.0.1:8000
cd dashboard && npm run build                # production bundle in dashboard/dist
```

## 3b. Scoring v2 — stochastic, capacity-aware risk (review follow-up)

The first dashboard queue exposed a flaw in the original rule: `LOW_WATER = 3`
capped every score at 3.0 (237 stations tied at exactly 3.00 on a live check)
and suggested ±3 to hundreds of stations regardless of capacity — including a
2-bike, 0-dock, capacity-22 station told to remove 3 bikes.

Replaced by `src/bikeflow/scoring.py`:

- Forecast departures and arrivals are independent Poisson counts; the net
  change is Skellam, computed exactly by convolving the two pmfs.
- `risk_score` = expected blocked departures `E[max(0, -(bikes + N))]` +
  expected blocked arrivals `E[max(0, N - docks)]` — a continuous number of
  trips per window, uncapped. `p_empty`, `p_full` and both expected shortfalls
  are returned.
- `suggested_bikes` is the integer move in `[0, bikes + docks]` that minimises
  the same expected blocked trips (moves improving under 0.005 trips skipped).
  Examples: 14 bikes / 0 docks / 1.0 expected arrival → −4 (target 10); 72
  bikes / 0 docks / 0.07 expected arrivals → −1; 3 bikes / 24 docks / 1.0
  expected departure → +1.
- Stations with active slots below half their reported capacity are `degraded`
  and recommended `inspect`; 0 bikes + 0 docks is `unavailable`.
- States: critical at expected blocked trips ≥ 0.5, warning ≥ 0.05, normal
  otherwise. The queue is sorted by risk and hides zero-risk monitors.

API: `/map`, `/queue`, `/stations/{id}`, `/forecasts` and `/replay` (which
re-scores recorded flows against the recorded snapshot) return the new fields;
`/predictions` labels the stored column `risk_score`. Dashboard: risk column,
target bikes, P(empty)/P(full), degraded state, viewport-height map.

Live check at 09:14 UTC (04:14 NYC): 1 critical, 2 warning, 8 degraded, 2,448
normal; 5 justified moves (three remove, two add) instead of 550 tied at 3.00.
Tests: 61 passed (9 new scoring tests, including a brute-force match of the
distribution and the night-time examples).

### Follow-up (same day): capacity-based target and varied quantities

The first stochastic version minimised expected blocked trips directly. At
04:00 NYC the predicted flows were near zero, so a full station with no expected
arrivals lost nothing by staying full: the live check showed 1 critical, 2
warning, 8 degraded and 2,448 normal, with only five nonzero moves. The queue
looked empty and green.

The decision layer was separated from the probability layer:

- `risk_score` stays expected blocked trips (Poisson/Skellam, uncapped).
- `target_bikes` is the centre of the 95% Poisson service range
  (`req = λ + 1.645√λ`); with near-zero flows it is half the active slots. On
  the live snapshot that gives 2,358 nonzero moves and 74 distinct quantities
  from −51 to +38 (e.g. 14 bikes / 0 docks → target 6, move −8; 73 bikes /
  0 docks → target 36, move −37; 3 bikes / 24 docks → target 15, move +12).
- `imbalance_ratio = |move| / active`, `priority_score = risk + imbalance`;
  states critical at risk ≥ 0.5 or imbalance ≥ 0.5, warning at 0.05 / 0.25.
  Live: 198 critical, 1,242 warning, 1,011 normal, 7 degraded.
- Queue sorts by priority and shows the signed move as the main number; tests
  now cover the service target, varied quantities and the combined states
  (62 tests pass).

## 4. Second baseline decision

The "Poisson/regression second baseline" card was conditional from Sprint 1
("added only if it informs the comparison"). It is resolved without a new model:
a Poisson model with one rate per (station, weekday, slot) is saturated, and its
maximum-likelihood estimate is exactly the per-key mean — that is baseline v0.
A non-saturated Poisson (additive station/hour effects) is strictly weaker than
the pooled LightGBM model on the same features. The comparison that did inform
the design was the L1/median analysis in `v2`: the median baseline scores 0.871
against the mean's 0.896 at 30 minutes.

## 5. Verification

```sh
.venv/bin/python -m pytest -q                      # 52 passed, 5 skipped (PostgreSQL env)
BIKEFLOW_TEST_DATABASE_URL=postgresql://postgres:test@127.0.0.1:55432/bikeflow_test \
  .venv/bin/python -m pytest -q tests/test_store.py  # 11 passed with a live PostgreSQL
.venv/bin/python -m ruff check src tests
cd dashboard && npm run build
```

Live checks on the VPS (16 December 2026):

- `systemctl is-active`: `postgresql`, `bikeflow-api`, `bikeflow-collector`,
  `bikeflow-prune.timer`, `bikeflow-weather.timer` all `active`.
- `/health` → `{"status":"ok","model_version":"v5","has_snapshot":true,
  "model_fallback":false,"storage":"postgres"}`.
- `/` → 307 to `/dashboard/`; `/dashboard/` → 200 with the built bundle.
- `/map?horizon=30` → 2,461 stations with coordinates, state and suggestion.
- `/stations/{id}` → both horizons; `/stations/{id}/history?minutes=60` → 54
  points; `/replay` → 16 moments; `/replay/{poll}?horizon=60` → 2,461 recorded
  stations.
- Collector still polling once a minute; 68,188 polls, 44,012 predictions,
  128 errors in PostgreSQL (after pruning and dashboard use).

## 6. Files changed

- `src/bikeflow/store.py` — storage abstraction, schema, dedup, retention,
  migration.
- `src/bikeflow/collector.py` — uses the store for poll/error writes and
  coverage.
- `src/bikeflow/api.py` — store wiring, new dashboard/replay endpoints, fallback,
  static dashboard mount.
- `src/bikeflow/cli.py` — `migrate-store`, `prune-predictions`.
- `dashboard/` — React app (`src/App.jsx`, `components/`, `api.js`,
  `styles.css`), Vite config, `package.json`, lockfile.
- `ops/` — systemd units with `/etc/bikeflow.env`, prune timer, runbook.
- `tests/test_store.py`, `tests/test_sprint1.py` — storage, API, replay, fallback
  and static-mount coverage.

## 7. Sprint 3 preview

Remaining work is recorded in `PLAN.md`: JWT with operator/admin roles, rate
limits, input validation, warning-quality evaluation against later snapshots
(precision, recall, lead time, top-K capture), and the explicit baseline
fallback already visible in `/health`. Sprint 4 is Docker, GitHub Actions,
object storage, scheduled retraining and drift monitoring.
