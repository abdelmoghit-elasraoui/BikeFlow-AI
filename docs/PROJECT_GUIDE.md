# BikeFlow AI — project guide

This document explains the project from scratch: the problem, the moving
parts, what has been built so far, and what Sprint 1 specifically delivered.
It assumes no prior context beyond basic Python and web knowledge.

---

## 1. The problem

Bike-share systems like Citi Bike have a physical imbalance problem:

- Commuters ride **into** Midtown in the morning, so residential stations
  empty and office stations fill up.
- The reverse happens in the evening.
- If a station has **no bikes**, riders cannot start a trip.
- If a station has **no free docks**, riders cannot end a trip.

Operators pay crews and trucks to move bikes around ("rebalancing"), and they
need to decide **where to send a truck next** and **how many bikes to move**.
Today this is largely reactive: drivers visit stations that are already empty
or full.

BikeFlow AI is a decision-support prototype: forecast bike departures and
arrivals for the next 30 and 60 minutes per station, combine those forecasts
with live availability, and rank stations by how urgently they need attention.

It does **not** control trucks, does not integrate with Citi Bike operations,
and makes no causal claim that following the queue saves money. Its honest
output is measured forecast accuracy and a transparent priority list.

---

## 2. System architecture at a glance

Four environments are involved:

```
                    Citi Bike public data
                 ┌────────────┴────────────┐
                 │                         │
      GBFS live feed              Monthly trip archives
   (station status, 60s)           (CSV inside ZIP, S3)
                 │                         │
                 ▼                         ▼
    ┌─────────────────────┐      ┌─────────────────────┐
    │  VPS (Ubuntu)       │      │  Mac (development)  │
    │                     │      │                     │
    │  1. Collector       │      │  1. Trip audit      │
    │     every 60s       │      │  2. Parquet targets │
    │  2. SQLite index    │      │  3. Model training  │
    │  3. FastAPI         │      │  4. Tests / lint    │
    │  4. Prediction log  │      │                     │
    └──────────┬──────────┘      └──────────┬──────────┘
               │                            │
               │ SSH tunnel (localhost:8000)│
               ▼                            ▼
        Mac browser / curl           artifacts → VPS (scp)
               │
               ▼
       GitHub (code only, no data)
```

### Roles

| Machine | Role | Why |
| --- | --- | --- |
| **VPS** | Runs 24/7 collection and serves the API | The laptop sleeps; live history must not depend on it |
| **Mac** | Development: data processing, training, tests | Heavy CPU work happens offline; artifacts are copied to the VPS |
| **GitHub** | Source of truth for code | Data, databases, models, and secrets stay out of Git |
| **Citi Bike** | External data source | GBFS live feeds + monthly trip archives |

### What runs where

**VPS — services** (Ubuntu 26.04, Sydney):

1. `bikeflow-collector`
   ```
   /srv/bikeflow/.venv/bin/bikeflow collect --count 0 --interval 60
   ```
   Every ~60 seconds: download GBFS discovery, station information, and
   station status; write a compressed raw snapshot to `/data/bikeflow_raw/gbfs`;
   insert a row into PostgreSQL (or SQLite without `BIKEFLOW_DATABASE_URL`); log
   one JSON line to journald.

2. `bikeflow-api`
   ```
   /srv/bikeflow/.venv/bin/bikeflow serve --version v5 \
     --host 127.0.0.1 --port 8000
   ```
   Loads the four LightGBM models, reads the newest snapshot, serves JSON
   endpoints and the React dashboard at `/dashboard/`, and writes forecasts to
   the `predictions` table in PostgreSQL.

3. `bikeflow-weather.timer` — archives the live hourly forecast every 30 minutes
   to `data/weather/live_forecast.parquet`.
4. `bikeflow-prune.timer` — daily prediction retention (default 30 days). Raw
   snapshots are never pruned.

**Mac — interactive work:**

- Downloads trip archives and builds Parquet targets (`bikeflow session2`).
- Trains and evaluates models (`bikeflow train`).
- Runs the test suite and lint.
- Opens an SSH tunnel to reach the VPS API as `localhost:8000`.

**GitHub — code and documentation only.** `data/`, `.venv/`, `*.sqlite` are
ignored. Models are transferred to the VPS with `scp`, not committed.

---

## 3. Data sources

### 3.1 Form of the live GBFS data

Everything arrives as **plain JSON over HTTPS**. There is no XML, no
authentication, no API key, and no database. The data has three levels.

**Level 1 — discovery directory** (`gbfs.json`): a list of feed names and URLs.

```json
{"data": {"en": {"feeds": [
  {"name": "station_information", "url": "https://gbfs.lyft.com/gbfs/1.1/bkn/en/station_information.json"},
  {"name": "station_status",      "url": "https://gbfs.lyft.com/gbfs/1.1/bkn/en/station_status.json"}
]}}}
```

The collector reads this first and follows the URLs; hosts and versions are
never hardcoded.

**Level 2 — station information** (metadata, one object per station):

```json
{
  "station_id": "66db408f-0aca-11e7-82f6-3863bb44ef7c",
  "name": "Harrison St & Hudson St",
  "short_name": "5400.05",
  "lat": 40.71870987, "lon": -74.0090009,
  "capacity": 39,
  "region_id": "71",
  "station_type": "classic",
  "rental_methods": ["KEY", "CREDITCARD"]
}
```

**Level 3 — station status** (dynamic state, changes every ~60 seconds):

```json
{"last_updated": 1791967946, "ttl": 60, "version": "1.1",
 "data": {"stations": [{
   "station_id": "66db408f-0aca-11e7-82f6-3863bb44ef7c",
   "num_bikes_available": 33,
   "num_bikes_disabled": 3,
   "num_docks_available": 3,
   "num_docks_disabled": 0,
   "is_installed": 1, "is_renting": 1, "is_returning": 1,
   "last_reported": 1791967736,
   "legacy_id": "249",
   "num_ebikes_available": 8
 }]}}
```

Format details that matter:

- **Times are Unix epoch seconds** (integers), not ISO strings. They are
  converted to ISO UTC when stored.
- **Flags are 0/1 integers**, not booleans.
- **`ttl: 60`** declares the feed valid for 60 seconds; the collector never
  polls faster.
- **`last_reported` is per station** and can lag `last_updated`. That lag is how
  stale stations are detected.
- A status payload holds about 2,519 stations and compresses to roughly 205 KB.

### 3.2 Are the three feeds updated at the same time?

No. They are three independent HTTP requests with three independent
timestamps. In one stored bundle:

| Feed | Retrieved at | Feed `last_updated` | Meaning |
| --- | --- | --- | --- |
| discovery | 08:53:33.207 | 1791968005 | Feed directory, changes rarely |
| station_information | 08:53:34.181 | 1791967946 | Station metadata, changes rarely |
| station_status | 08:53:34.978 | 1791967946 | Live state, every ~60s |

Consequences:

- The three fetches are **not atomic**. A station could be added or removed
  between the information and status calls. The collector tolerates this: a
  status row without metadata is flagged `missing_metadata` and excluded from
  decisions, not dropped.
- Each stored envelope keeps **its own retrieval time** (`retrieved_at`) and
  **its own feed time** (`last_updated`), so the difference is auditable later.
- Discovery and station information do not need 60-second polling in principle,
  but fetching them together is cheap and guarantees the metadata matches the
  status snapshot.

### 3.3 How staleness is detected

Three separate checks, all with explicit thresholds:

1. **Feed-level**: if `now − last_updated > max(300 s, 3 × ttl)`, every station in
   that poll is flagged `stale_feed`. A 60-second TTL therefore allows 3
   minutes before the whole feed is considered stale.
2. **Station-level**: if `now − last_reported > max(300 s, 3 × ttl)`, that station
   is flagged `stale_station` and marked `eligible = 0`. It stays archived for
   analysis but cannot drive a forecast or a recommendation.
3. **Future timestamps**: a feed or station timestamp more than 60 seconds in
   the future is flagged (`future_feed_timestamp`, `future_station_timestamp`),
   which catches clock errors on either side.

The API repeats the freshness check rather than trusting the collector: every
forecast response carries `snapshot_stale`, and `/freshness` reports
`age_seconds`. A snapshot older than 10 minutes is never presented as current.
The two historical SSL failures and the 47-hour VPS gap remain visible in the
`errors` table and `coverage` output — the system records outages instead of
hiding them.

### 3.4 The historical data: where it comes from and what is in it

Source: Citi Bike publishes one ZIP per month at
`https://s3.amazonaws.com/tripdata/YYYYMM-citibike-tripdata.zip`. Each ZIP holds
one or more CSVs. The project currently uses **December 2025, January 2026, and
February 2026**, totalling **5,127,455 trips** (about 1 GB compressed).

Each row contains:

| Field | Meaning |
| --- | --- |
| `ride_id` | Unique trip identifier |
| `rideable_type` | classic bike, electric bike, scooter |
| `started_at`, `ended_at` | Local New York time, no timezone |
| `start_station_name`, `start_station_id` | Where the trip began |
| `end_station_name`, `end_station_id` | Where it ended |
| `start_lat`, `start_lng`, `end_lat`, `end_lng` | Coordinates |
| `member_casual` | Subscription type |

What is **missing or problematic**, and how the project handles it:

| Gap | Consequence | Current handling |
| --- | --- | --- |
| **No rebalancing records** | Inventory change ≠ rider demand; staff move bikes invisibly | Evaluate flows against trips (unaffected), evaluate warning quality separately against snapshots; state that causal benefit is unproven |
| **No station opening/closing dates** | Cannot know when a station truly operated | First/last observed trip day heuristic; windows outside are absent, never zero; documented in `docs/eligibility.md` |
| **No capacity history** | Current capacity is not February capacity | Use current capacity with a staleness caveat; sensitivity checks planned; archived snapshots will build real capacity history over time |
| **Missing station IDs** (1,119 start, 8,058 end in Feb) | Some trips cannot be attributed | Excluded from targets; counted and reported; never guessed from coordinates alone |
| **Unmatched IDs** (71 stations) | Historical stations absent from live feed | Excluded from training; kept in the mapping report for review |
| **Month boundary spillover** (trips dated outside the nominal month) | Double counting risk across months | Windows assigned by the trip's own timestamp; overlap dedup verified (0 duplicates in 5.1M) |
| **Censored demand** | When a station is empty, unmet demand is invisible; trips that never happen are not recorded | Acknowledge as a limitation; evaluate forecasting accuracy, not true demand; classify warnings against observed empty/full events |
| **No weather** | Rain/snow suppress demand | Planned Open-Meteo join using archived forecast runs available at prediction time |
| **No holidays** | Holidays behave like weekends | `day_of_year` partially captures it; explicit calendar flags planned |
| **Staff trips excluded** | Public data omits operator rides | No impact on rider demand targets; noted in the report |
| **Timezones not provided** | Local times are ambiguous at DST transitions | Interpreted as `America/New_York`; ambiguous/nonexistent timestamps are excluded, not guessed |

The general principle: **missing data is excluded and reported, never invented.**
That is why the collector records failures, the targets leave gaps explicit, and
the reports list every excluded category with counts.

### 3.5 How each poll is stored

1. **Raw** — the complete discovery + information + status JSON, gzipped, at
   `data/raw/gbfs/YYYY/MM/DD/<poll_id>.json.gz`. Nothing is flattened or
   discarded, so a parser bug can be fixed later without losing history.
2. **Indexed** — SQLite `observations.sqlite`: `polls` (one row per fetch,
   including station/invalid/stale/eligible counts, hash, raw path, TTL),
   `errors` (failed fetches), and `predictions`. Station state is **not**
   duplicated here; the API reads it from the newest raw snapshot.
3. **Summarised** — `bikeflow coverage` prints polls, gaps, repeated-source
   count, invalid and stale counts, and errors.

### 3.6 Resolved scale issue: observations table size

An earlier schema stored one row per station per poll, including each station's
complete JSON payload as text. At 4,147 polls × 2,519 stations (~10.4M rows,
~1KB per payload) the database reached **11.2GB**, while the raw gzip archive
holding the same information was **1.5GB** — the payload was duplicated.

Resolved on 4 November 2026: the `observations` table was removed. The collector
now records only poll metadata (including eligible/invalid/stale counts),
errors, and predictions. The API reads station state directly from the newest
raw snapshot (`polls.raw_path`). The database fell from 11.2GB to **18MB** for
the same poll history. Raw snapshots remain the single source of truth for
station state.

---

## 4. What has been built so far

### Session 1 — data foundation (6 October 2026)

Delivered:

- Python 3.12 + `uv` environment, installable `bikeflow` CLI, test suite.
- GBFS discovery + collector with raw snapshots, SQLite index, TTL-aware
  polling, stale/invalid detection, repeated-source detection, and explicit
  failure logging (a failed poll records an error, never fake data).
- Full February 2026 trip audit: 1,219,444 rows across both CSV parts,
  0 invalid timestamps, 0 negative durations, 1,119 missing start station ids,
  8,058 missing end station ids.
- Station mapping between trip ids and live GBFS ids using `short_name` or
  `station_id`, verified by name and coordinates within 150 m:
  **2,130 matched**, 74 currently inactive, 71 unmatched, 2 renamed.
- A diagnostic 30-minute arrival/departure table for the 20 busiest verified
  stations (observed bins only, not a training grid).
- Initial hosted collection (later moved to the VPS and removed from GitHub,
  then replaced by the VPS scheduled task).

Unresolved issues recorded at the time: missing station ids, month-boundary
spillover, ride-id duplication, station lifecycle, and the need for continuous
collection.

### Session 2 — targets and baseline (14 October 2026)

Delivered:

- Three months of trips downloaded with SHA-256 per archive.
- `bikeflow session2`: streaming scan of every CSV part, NYC→UTC conversion
  with DST-ambiguous timestamps dropped, matched-ID filtering, aggregation
  into 30-minute and 60-minute windows, and partitioned Parquet output
  (`year=/month=/`).
  - 9,150,816 rows at 30 minutes
  - 4,575,408 rows at 60 minutes
  - 2,130 stations
- An explicit eligibility rule: a station is assumed operating from its first
  to its last observed trip day. Windows inside that span are emitted and
  empty ones are genuine zeros. Windows outside are absent — unevaluable,
  never silently zero. Documented in `docs/eligibility.md`.
- Baseline v0: for each `(station, NYC weekday, time slot)`, the average number
  of departures/arrivals. Scored on the final 14 days:
  - 30 min MAE 0.485 departures / 0.479 arrivals
  - 60 min MAE 0.821 departures / 0.811 arrivals
- Two real bugs found by measurement: tz information dropped during grouping
  (all-zero Parquet), and a 28-minute per-station baseline loop (vectorised to
  seconds). Both fixed with regression tests.

### Sprint 1 — models and API (21 October 2026)

This is the current milestone.

---

## 5. Sprint 1 in detail

### 5.1 Goal

Turn the data foundation into a working vertical slice:

> Given the latest live station state, predict departures and arrivals for the
> next 30 and 60 minutes, compare that against a baseline, expose it through an
> API, and save every prediction before its outcome exists.

### 5.2 Training data and split

Input: the Session 2 Parquet targets. One row = one station in one window.

Chronological split, with no shuffling:

| Period | Dates | Use |
| --- | --- | --- |
| Train | before 2 Feb 2026 | Fit the model |
| Validation | 2–15 Feb 2026 | Early stopping |
| Test | 16–28 Feb 2026 | One-shot evaluation |

The test period is never used for tuning. It is the same boundary used by
baseline v0, so the comparison is on identical rows.

### 5.3 Features

The model intentionally uses **calendar-only** features:

- `station_code` — categorical id, fit on training rows only.
- `weekday`, `hour`, `minute_slot` — in `America/New_York`.
- `is_weekend`.
- `day_of_year` — captures the seasonal ramp.

Why no lag features yet? Lag features need a reliable history of past
observations. The live archive only has days, not months, so lags would be
zero-filled in training and impossible to reproduce at serving time. Shipping
a train/serve mismatch is worse than shipping fewer features. Lags return when
the live history supports them.

Why no weather or holidays yet? They are planned but belong to the next sprint
of data work. Adding them on three winter months with one holiday would not be
measurable. This is stated as a limitation, not hidden.

### 5.4 Models

Four pooled LightGBM regressors:

```
30min departures    30min arrivals
60min departures    60min arrivals
```

"Pooled" means one model serves all stations, using `station_code` as a
categorical feature — not one model per station. This shares statistical
strength across quiet stations and keeps the artifact small.

`v1` training settings: 600 trees max, learning rate 0.05, 31 leaves, early
stopping after 50 rounds without validation improvement. Best iteration was
72–75, so early stopping did the work.

`v2` (thirteen months) changes two things and keeps the rest:

- **Objective `regression_l1`.** MAE is minimised by the conditional median, so
  the model targets it directly instead of LightGBM's default L2. Training with
  L2 while scoring with L1 capped `v2` at the per-key mean baseline.
- **Additive per-key offset.** Each target is centred on the mean per (station,
  weekday, slot) computed from rows strictly before the validation boundary, so
  the trees learn corrections instead of re-deriving a 715k-key lookup. The
  table ships as `{horizon}min_{flow}_base.npy` and the API adds it back.
  `metadata.json` therefore records `unknown_station_code` separately from
  `station_codes`, which also carries live-ID bridges.

`v1` artifacts remain in `data/models/v1/`. `v2` artifacts are in
`data/models/v2/`: four boosters, four offset tables, `metadata.json`, and
`metrics.json`.

**Weather (`v3`).** Ten hourly features from Open-Meteo: temperature, apparent
temperature, precipitation, wind, humidity, cloud cover, snow depth, visibility,
plus `is_precipitating` and `is_cold`.

- **No leakage.** Training uses the historical forecast API, which serves the
  forecast that existed at issue time, not a reanalysis of what the weather
  turned out to be.
- **Hourly, not 30-minute.** A window reads the forecast for the hour containing
  its start. At 30 and 60 minutes the difference between 09:05 and 09:35 rain is
  not information the model can act on.
- **Serving reads our own archive.** `bikeflow-weather.timer` fetches the live
  forecast every 30 minutes into `data/weather/live_forecast.parquet`; the API
  joins it at request time. No external call on the request path, and a missing
  file leaves the columns empty, which LightGBM handles.
- `metadata.json` lists the feature columns and the weather source, variables,
  cache path and a digest of the weather frame.

**Feature groups (`v4`).** `features.py` defines named groups and one `build()`
used by training and serving:

| Group | Columns | Source |
| --- | --- | --- |
| `calendar` | station code, weekday, hour, minute slot, weekend, day of year | target timestamps |
| `weather` | 11 hourly variables plus 4 derived (rain in the last 3h, 30-day temperature anomaly, precipitating, cold) | Open-Meteo archived forecast |
| `holiday` | federal holiday, day before, day after | computed locally |
| `station` | latitude, longitude, stations within 500m | verified mapping |

The group list and column order are stored in metadata, and serving rebuilds the
same matrix from the live weather archive and the stored station context.

Two calibration changes ship with `v4`:

- **Median offset.** The per-key constant is the median instead of the mean,
  because MAE is minimised by the conditional median. One lexsort over the
  training rows, about 20 seconds per flow.
- **Shrinkage.** A weight on the correction is fitted on validation; zero is the
  offset table alone, one is the unmodified model. The reported test metrics
  include the fitted weight, so calibration cannot flatter the comparison.

### 5.5 Results

Measured on 1,396,464 test windows at 30 min and 698,232 at 60 min, per flow
(`v1`, three months):

| Horizon | Flow | Model MAE | Baseline MAE | Improvement | Busy-50 model | Busy-50 baseline |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 30 min | departures | 0.412 | 0.478 | +13.8% | 1.81 | 1.93 |
| 30 min | arrivals | 0.408 | 0.472 | +13.4% | 1.80 | 1.89 |
| 60 min | departures | 0.746 | 0.811 | +8.0% | 3.29 | 3.42 |
| 60 min | arrivals | 0.740 | 0.801 | +7.5% | 3.28 | 3.36 |

`v2`, on 1,294,896 and 647,448 test windows from October 2026:

| Horizon | Flow | Model MAE | Baseline MAE | Improvement | Busy-50 model | Busy-50 baseline |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 30 min | departures | 0.879 | 0.896 | **+1.8%** | 3.18 | 3.26 |
| 30 min | arrivals | 0.883 | 0.897 | **+1.6%** | 3.23 | 3.27 |
| 60 min | departures | 1.471 | 1.468 | −0.2% | 5.81 | 5.74 |
| 60 min | arrivals | 1.481 | 1.476 | −0.3% | 5.86 | 5.80 |

The two versions are not comparable head to head: different test windows, and a
baseline estimated from ~58 samples per key in `v2` against ~8 in `v1`. The
60-minute loss is reported as a loss. The measured reason is that the per-key
median — the best a calendar-only lookup can do — has 0.53% headroom at 60
minutes against 2.79% at 30, so the features, not the model, are the limit.

`v3` adds the ten weather features, same split and test rows:

| Horizon | Flow | `v2` | `v3` | Change | Baseline | `v3` vs baseline |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 30 min | departures | 0.879 | 0.877 | −0.3% | 0.896 | +2.1% |
| 30 min | arrivals | 0.883 | 0.876 | −0.8% | 0.897 | +2.4% |
| 60 min | departures | 1.471 | 1.425 | −3.2% | 1.468 | +2.9% |
| 60 min | arrivals | 1.481 | 1.432 | −3.3% | 1.476 | +3.0% |

Weather does almost nothing at 30 minutes, where the calendar already carries
the signal, and turns 60 minutes from a loss into a win. On the busiest 50
stations the 60-minute MAE falls from 5.81/5.86 to 5.39 against a 5.74/5.80
baseline.

`v4` adds holidays, station context, five more weather signals, the per-key
median offset and validation shrinkage:

| Horizon | Flow | `v3` | `v4` | Baseline | `v4` vs baseline |
| --- | --- | ---: | ---: | ---: | ---: |
| 30 min | departures | 0.877 | 0.866 | 0.896 | +3.3% |
| 30 min | arrivals | 0.876 | 0.865 | 0.897 | +3.6% |
| 60 min | departures | 1.425 | 1.398 | 1.468 | +4.8% |
| 60 min | arrivals | 1.433 | 1.402 | 1.476 | +5.0% |

Shrinkage reached its 1.5 cap on all four models, so validation wanted more
correction than the trees produced. Retraining with 1,200 trees (`v5`) improved
60 minutes to 1.389/1.394 and brought their weights off the cap (1.40/1.35);
30-minute departures was already early-stopped at 172 trees and is unchanged.

Reading the numbers: MAE is the average absolute error in trips per station per
window. Lower is better. The model beats the baseline on every horizon, every
flow, and on the 50 busiest stations — the ones that matter most operationally.

Context: the global average is 0.52 departures per station per 30 minutes, with
two thirds of windows at zero. An MAE of 0.412 is therefore a meaningful
improvement on a sparse target, not a rounding effect.

### 5.6 Live serving

FastAPI runs on the VPS and exposes:

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Status, model version, dataset hash, `model_fallback`, `storage` |
| `GET /freshness` | Snapshot age and stale flag |
| `GET /stations` | Latest eligible stations with bikes/docks/disabled, name, coordinates, capacity |
| `GET /stations/{id}` | Current state plus both 30- and 60-minute forecasts |
| `GET /stations/{id}/history?minutes=&poll_id=` | Archived availability for the sparkline |
| `GET /forecasts/{station_id}?horizon=30\|60` | Forecast, expected state, risk, probabilities, recommendation, snapshot provenance |
| `GET /map?horizon=` | Every eligible station with forecast, state, coordinates and suggestion |
| `GET /queue?horizon=&limit=` | Stations ranked by risk (expected blocked trips) |
| `GET /replay`, `GET /replay/{poll_id}?horizon=` | Recorded moments and recorded snapshot + re-scored predictions |
| `GET /predictions` | Persisted prediction log (risk labelled `risk_score`) |
| `GET /dashboard/` | The built React dashboard |

Serving logic:

1. Read the newest collector snapshot through `store` (PostgreSQL when
   `BIKEFLOW_DATABASE_URL` is set, otherwise SQLite), cached 30 s to avoid
   re-parsing 2,520 payloads per request.
2. Encode the station using the mapping stored in `metadata.json`. Live GBFS ids
   are UUIDs or legacy numeric ids; trip data uses short ids. The bridge was a
   real bug found by testing — before it, every station fell into the "unknown"
   bucket and received the same prediction.
3. Build the feature groups from metadata (calendar, weather forecast, holidays,
   station context), predict departures and arrivals for the next window with
   the offset table, shrinkage weight and booster; a missing booster falls back
   to the offset table and sets `model_fallback`.
4. Score with `scoring.py`: forecast flows are independent Poisson counts and
   the net change is Skellam (exact convolution). Risk is the expected blocked
   departures `E[max(0, -(bikes + N))]` plus expected blocked arrivals
   `E[max(0, N - docks)]` — a real number in trips per window, not a capped
   threshold. `p_empty`, `p_full` and both expected shortfalls are returned.
5. Target: the centre of the 95% Poisson service range on both sides
   (`req = λ + 1.645√λ`). When both requirements fit in the active slots the
   target is `(req_bikes + active − req_docks)/2`; otherwise slots split
   proportionally. Near-zero flows make the target half the active slots, so
   full/empty stations get capacity-sized moves (e.g. 14 bikes / 0 docks → 6;
   73 bikes / 0 docks → 36). `suggested_bikes = round(target) − bikes`;
   `imbalance_ratio = |move| / active`.
6. Priority `= risk_score + imbalance_ratio`. States: critical when risk ≥ 0.5
   or imbalance ≥ 0.5; warning when risk ≥ 0.05 or imbalance ≥ 0.25; normal
   otherwise. Degraded (`inspect`, active slots below half capacity) and
   `unavailable` (0 bikes + 0 docks) take precedence.
7. Persist the prediction before the target window with issue time, target
   window, horizon, station, model version, snapshot poll id, flows, risk and
   recommendation. `/map` and `/queue` log once per target window; snapshot
   dedup updates repeated calls; rows older than 30 days are pruned.

Stale data is surfaced, not hidden: `/freshness` reports the age, and every
forecast carries `snapshot_stale`.

### 5.7 Why the API is reached through a tunnel

The API binds to `127.0.0.1` on the VPS. It is not publicly reachable. The Mac
opens:

```
ssh -f -N -L 8000:127.0.0.1:8000 bikeflow
```

which forwards `localhost:8000` on the Mac to port 8000 on the VPS over SSH.
Sprint 3 adds JWT login with operator/admin roles, rate limits and input
validation on the API (and a dashboard login screen), so the API is protected
even behind the tunnel; public TLS deployment remains Sprint 4 work.

Always use `127.0.0.1` rather than `localhost` in the tunnel: the tunnel binds
both stacks, but the API listens on IPv4 only, so an IPv6-first `localhost`
can produce empty replies.

### 5.8 What Sprint 1 deliberately did not do

- **12-month history** — the pipeline is proven on three months; expanding is
  bandwidth and time, not new code. **Completed in Sprint 2 on 19 November
  2026**: thirteen months, 50.5M trips, `v2` retrained and deployed. Report:
  `reports/sprint2/REPORT.md`.
- **PostgreSQL** — SQLite is enough for a single-writer prototype. Postgres is
  planned for Sprint 2 behind a storage abstraction, so the swap is a
  configuration change rather than a rewrite.
- **Weather join** — planned, with a strict rule to use only forecast runs
  available at prediction time.
- **Poisson baseline** — only worth adding if it informs the comparison; the
  LightGBM already beats v0.
- **Dashboard** — Sprint 2.
- **JWT, roles, rate limits, validation** — completed in Sprint 3 (branch
  `feat/model-improvements`); Docker, CI/CD and public deployment remain
  Sprint 4.

---

## 6. How the pieces connect during a demo

1. The VPS collector fetches Citi Bike status every minute and stores it.
2. On the Mac, a tunnel exposes the VPS API locally.
3. `/freshness` confirms the snapshot is seconds old.
4. `/queue` asks the API to score every eligible station and returns the most
   urgent ones.
5. `/forecasts/{id}` returns a single station's 30- and 60-minute outlook.
6. `/predictions` proves each of those forecasts was written down before its
   target window.
7. `metrics.json` and `reports/sprint1/REPORT.md` show the measured accuracy
   against the baseline.

---

## 7. Repository map

```
src/bikeflow/
  gbfs.py        feed discovery, HTTP fetch, validation, timestamps
  collector.py   raw snapshots, index, coverage, failure logging
  trips.py       monthly ZIP audit, station mapping, diagnostics
  session2.py    Parquet targets, eligibility spans, baseline v0
  features.py    named feature groups shared by training and serving
  weather.py     Open-Meteo historical/live forecast cache and hourly join
  model.py       training, offsets, calibration, comparison, artifacts
  live.py        live-state features, correction trainer, promotion gate
  scoring.py     Poisson/Skellam risk, optimal move, state classification
  store.py       storage abstraction: SQLite and PostgreSQL, dedup, retention
  api.py         FastAPI app, scoring, queue, replay, prediction log, dashboard
  cli.py         command line entry points
  progress.py    timestamped progress logging
dashboard/       React + Vite + Leaflet app (source; build goes to dist/)
tests/
  test_data_foundation.py   collector, mapping, audit, DST
  test_session2.py          targets, eligibility, no-leakage baseline
  test_features.py          feature groups, holidays, station context
  test_weather.py           weather cache, join, live archive
  test_live.py              live correction, gate, serving path
  test_store.py             SQLite/PostgreSQL store, dedup, retention, migration
  test_sprint1.py           training, artifacts, API, dashboard API, replay
docs/
  eligibility.md            the three eligibility rules
  PROJECT_GUIDE.md          this guide
ops/
  ubuntu-host.md            VPS setup, PostgreSQL, dashboard, tunnel
  bikeflow-*.service/.timer systemd units
reports/
  first-session/            session 1 report and artifacts (local)
  session-4/                host migration and storage fix
  session-6/                audit card
  session-7/                Sprint 2 storage + dashboard report
  sprint1/, sprint2/        model reports, metrics, verification commands
road_so_far.md              full project narrative
data/                       ignored: raw snapshots, PostgreSQL/SQLite, Parquet, models
```

---

## 8. Roadmap

**Sprint 2 — integration and frontend (completed 16 December 2026).** React
dashboard with station map, normal/warning/critical states, both horizons,
ranked queue, station detail, freshness indicators and recorded replay;
weather join; PostgreSQL behind a storage abstraction with retention; prediction
dedup and growth control. The trip extension was completed on 19 November 2026
at thirteen months rather than twelve. Reports: `reports/sprint2/REPORT.md`
(models) and `reports/session-7/REPORT.md` (storage and dashboard).

**Sprint 3 — robustness, security, evaluation (completed 24 December 2026 on
branch `feat/model-improvements`).** JWT auth with operator/admin roles,
PBKDF2 password hashing, environment-only secrets, per-client rate limits,
input validation, explicit baseline fallback, feed/weather validation, warning
evaluation against later snapshots (precision/recall/lead time/top-K and
existing-vs-new failures), inventory estimate evaluation with snapshot
tolerance/unevaluable outcomes, and documentation that rebalancing/censored
demand constrains observed outcomes. Report: `reports/sprint3/REPORT.md`.

**Sprint 4 — cloud and industrialization.** Docker for API, database, and jobs;
GitHub Actions CI/CD; public deployment; object storage for snapshots and
artifacts; scheduled retraining with MLflow tracking; a promotion gate
demonstrated with both an accepted and a rejected candidate, plus rollback.

**Conditional.** A direct empty/full classifier only if archived history
contains enough failure events. Otherwise the forecast-based score remains, as
the proposal states.

---

## 9. Services and tools explained

### External services

- **Citi Bike GBFS** (General Bikeshare Feed Specification) — public JSON feed.
  Every minute it reports, per station: bikes available, docks available,
  whether the station is installed/renting/returning, and when it last
  reported. This is the only live data source.
- **Citi Bike monthly trip archives** — ZIP files of historical rides hosted on
  Amazon S3 (Simple Storage Service). Each row is a completed trip with start
  and end times, station identifiers, and coordinates. This is the only
  historical demand source.
- **GitHub** — source control and code hosting. Holds source, tests, and docs.
  It never holds raw data, databases, models, or secrets.
- **The VPS** (Virtual Private Server) — a rented Ubuntu machine in a data
  centre that stays on. Runs collection and the API.

### Python tools

- **uv** — installs Python packages and runs commands inside the project
  environment. `uv run` executes in `.venv` so versions match `uv.lock`.
- **pandas** — table processing: reads CSV (Comma-Separated Values) and Parquet,
  groups, joins, converts timestamps. Performs the actual data manipulation.
- **pyarrow** — the engine behind Parquet and pandas. Reads and writes columnar
  files efficiently.
- **numpy** — fast numeric arrays used under pandas and LightGBM.
- **LightGBM** (Light Gradient Boosting Machine) — gradient-boosted decision
  trees. Trains the four forecast models. CPU-only; seconds per model at this
  data size.
- **scikit-learn** — required by LightGBM's scikit-learn wrapper; also provides
  utilities used indirectly.
- **FastAPI** — web framework. Defines endpoints (`/queue`, `/forecasts`),
  validates query parameters, and generates interactive documentation at
  `/docs`.
- **uvicorn** — the web server that runs FastAPI and listens on port 8000.
- **pytest** — test runner. Executes the 16 automated checks.
- **ruff** — linter and formatter. Enforces style and catches unused imports.

### Storage

- **Raw `.json.gz` files** — the original GBFS payload per poll, compressed
  with gzip. Immutable evidence: if parsing changes later, data can be
  reprocessed without re-downloading.
- **SQLite** (`observations.sqlite`) — a single-file relational database with no
  server process. Tables:
  - `polls` — one row per fetch (time, counts, hash, file path, TTL);
  - `errors` — failed fetches;
  - `predictions` — every forecast served, with issue time, target time, and
    model version.
  Station state is not stored here; the API reads the newest raw snapshot. An
  earlier `observations` table duplicated every station payload and grew to
  11.2GB for 4,147 polls; it was removed in November 2026.
  Chosen because there is a single writer (the collector) and operations are
  tiny. It will be replaced by PostgreSQL when multiple services need
  concurrent access.
- **Parquet** (`data/processed/session2/`) — compressed columnar files for
  training. 9.2 million rows take about 3.3 MB because zeros compress
  extremely well. Partitioned by `year=/month=/` so one month can be read
  without loading everything.
- **Model `.txt` files** — LightGBM's native model format. Four boosters plus
  `metadata.json` (feature list, dataset hash, station mapping) and
  `metrics.json` (measured error results).

### Operating-system pieces on the VPS

- **Task Scheduler** — runs `BikeFlowCollector` and `BikeFlowAPI` at startup,
  restarts them on failure, and keeps them alive after RDP (Remote Desktop
  Protocol) disconnects.
- **OpenSSH Server** — lets the Mac open a remote shell and a port tunnel, using
  key authentication instead of a password.
- **PowerShell / cmd** — command shells used to create tasks, inspect logs, and
  run commands.

### Networking

- **SSH** (Secure Shell) **tunnel** —
  `ssh -L 8000:127.0.0.1:8000` forwards the Mac's `localhost:8000` to the VPS
  loopback port. The API is never exposed to the public internet.
- **HTTP** (Hypertext Transfer Protocol) and **JSON** (JavaScript Object
  Notation) — the protocol and payload format between the collector and Citi
  Bike, and between a browser and FastAPI.

### Not used yet

- PostgreSQL, Docker, GitHub Actions (CI/CD), MLflow, Airflow, React dashboards
  — planned for Sprints 2 to 4.
- No paid API, no GPU, no Kubernetes, no Kafka.

---

## 10. Glossary and abbreviations

- **GBFS** — General Bikeshare Feed Specification; the public JSON standard for
  bike-share station state.
- **Poll / snapshot** — one fetch of all station states at one moment.
- **Eligible (live)** — installed, renting, returning, valid counts, and fresh
  timestamps. Ineligible rows stay archived but never drive decisions.
- **Window** — a fixed 30- or 60-minute interval that predictions and targets
  refer to, aligned to UTC boundaries.
- **Target** — the observed number of departures or arrivals in a window.
- **Baseline** — the historical average by station, weekday, and slot.
- **MAE** — mean absolute error, in trips per station per window.
- **Pooled model** — one model for all stations, with station id as a feature.
- **Risk score** — expected blocked departures plus blocked arrivals in the
  forecast window under a Poisson/Skellam flow model, in trips per window.
- **Imbalance ratio** — suggested move divided by active slots; combined with
  risk to rank the queue.
- **Artifact** — a trained model file plus its metadata, versioned so a
  prediction can always be traced to the exact model and dataset.

### Abbreviations

- **API** — Application Programming Interface; here, the HTTP endpoints that
  return JSON.
- **CI/CD** — Continuous Integration / Continuous Deployment; automated testing
  and release pipelines.
- **CSV** — Comma-Separated Values, a plain-text table format.
- **DST** — Daylight Saving Time; clocks shift by one hour twice a year, which
  creates ambiguous or nonexistent local timestamps.
- **GBFS** — General Bikeshare Feed Specification, the public JSON standard for
  bike-share station state.
- **HTTP/HTTPS** — Hypertext Transfer Protocol (Secure), the web protocol.
- **JSON** — JavaScript Object Notation, a text format for structured data.
- **JWT** — JSON Web Token, a signed token used for authentication.
- **MAE** — Mean Absolute Error, the average absolute difference between
  predictions and observations, in trips per station per window.
- **NYC** — New York City.
- **RDP** — Remote Desktop Protocol, used to log into the Windows VPS.
- **S3** — Amazon Simple Storage Service, object storage hosting the trip
  archives.
- **SSH** — Secure Shell, an encrypted remote login and tunnelling protocol.
- **TTL** — Time To Live, how long a feed considers its data valid.
- **UTC** — Coordinated Universal Time, the timezone used for all stored
  instants.
- **VPS** — Virtual Private Server, a rented always-on machine.
- **ZIP** — a compressed archive file format; the monthly trip archives contain
  CSV files inside a ZIP.

---

## 11. Work log and issue register

Chronological record of what was built, what broke, and how each problem was
resolved. Commit hashes refer to the `main` branch.

### 11.1 Timeline

**16 December 2026 — Sprint 2 completed**
- Storage abstraction (`store.py`): SQLite or PostgreSQL via
  `BIKEFLOW_DATABASE_URL`; PostgreSQL 18 installed on the VPS; migration copied
  68,178 polls, 128 errors and 70,839 predictions, deduplicated to 63,495.
- Prediction dedup on snapshot-level keys, a target-window guard for `/map` and
  `/queue`, and a 30-day retention rule with `bikeflow-prune.timer`.
- React dashboard (map, ranked queue, station detail, replay) and its API
  endpoints, served at `/dashboard/`.
- All ten Sprint 2 cards Done. Report: `reports/session-7/REPORT.md`.

**6 October 2026 — Session 1: data foundation**
- Python 3.12, `uv`, installable CLI, pytest and ruff.
- GBFS discovery and collector: raw gzip snapshots, SQLite poll index, feed and
  station freshness checks, repeated-source detection, explicit failure logging.
- February 2026 trip audit: 1,219,444 trips, 0 bad timestamps, 1,119 missing
  start IDs, 8,058 missing end IDs.
- Station mapping: 2,130 verified matches, 74 inactive, 71 unmatched, 2 renamed.
- Diagnostic 30-minute arrival/departure table for 20 busiest stations.
- Nine tests.

**14 October 2026 — Session 2: targets and baseline**
- Three months downloaded with SHA-256 per file (5,127,455 trips).
- `bikeflow session2`: NYC→UTC conversion, DST exclusion, matched-ID filtering,
  30/60-minute aggregation, partitioned Parquet.
- Eligibility spans: first/last observed trip day; outside-span windows absent.
- Baseline v0: 30min MAE 0.485/0.479, 60min 0.821/0.811.
- Mandatory timestamped progress logging (`AGENTS.md` rule).
- Two bugs fixed: timezone dropped during grouping (all-zero Parquet) and a
  28-minute per-station baseline loop (vectorised to seconds).

**21 October 2026 — Sprint 1: models and API**
- Four pooled LightGBM models (30/60min × departures/arrivals), calendar-only
  features, chronological split with an untouched final 14 days.
- Model vs baseline: 30min 0.412/0.408 vs 0.478/0.472 (+13.8%/+13.4%);
  60min 0.746/0.740 vs 0.811/0.801 (+8.0%/+7.5%). Better on the 50 busiest
  stations too.
- Artifacts: four boosters, dataset hash, station-code mapping, metrics.
- FastAPI: health, freshness, stations, forecasts, ranked queue, predictions.
- Prediction logging before the target window with model version and snapshot id.
- Deployed to the Windows VPS with scheduled tasks and an SSH tunnel.
- Sprint 1 closed with a recorded scope change: 12-month trips, PostgreSQL, and
  weather moved to Sprint 2. Board today: 17 Done, 11 Todo.

**4 November 2026 — Host migration and storage fix**
- Migrated to a London Ubuntu 26.04 VPS (4GB RAM, 50GB NVMe + 700GB HDD).
- Raw snapshots moved day by day (8,135 files); small tables exported/imported.
- systemd services with automatic restart; key-only SSH; tunnel from the Mac.
- Removed the duplicated `observations` table: database 11.2GB → 18MB; API reads
  station state from the newest raw snapshot.
- Removed the retention cap: all raw history is kept (~200MB/day).

**19 November 2026 — Sprint 2: 13-month retrain (`v2`)**
- Thirteen monthly archives, October 2025-October 2026: 50,472,470 trips, each
  SHA-256 verified against S3; schema identical across 2025 and 2026.
- Targets rebuilt in `data/processed/v2`: 40,314,384 rows at 30 minutes,
  20,157,192 at 60; 2,130 stations; untouched test 20 October-2 November 2026.
- The first `v2` run lost to the baseline by 12.6-14.7% on every flow. Diagnosis:
  the model was trained with L2 (the mean) and scored with L1 (the median); the
  per-key median scores 0.871 against the mean's 0.896 on the same rows.
  Extrapolation and capacity were tested and ruled out first.
- Fix: `regression_l1` objective plus a train-only per-key mean offset shipped
  as `{horizon}min_{flow}_base.npy`, so the trees learn corrections.
- Results: 30min 0.879/0.883 vs 0.896/0.897 (+1.8%/+1.6%, wins on the busiest
  50 too); 60min 1.471/1.481 vs 1.468/1.476 (-0.2%/-0.3%, reported as a loss,
  with 0.53% measured headroom explaining it).
- Three serving/scale bugs fixed: silent `datetime64[M]` crash, offset table
  sized below the unseen station code (live HTTP 500), and `unknown_station_code`
  confused with the bridge-table length.
- Live-state correction trained on the recovered October overlap (871k labelled
  rows): +7.8%/+8.5% at 30 minutes and +12.1%/+12.6% at 60 on its chronological
  holdout. Deployed **disabled**: the gain is a seasonal level fix that reverses
  in November, shown by an ablation and a snapshot-flow proxy (+16.5% calendar
  bias in November, +31.5% blended). Re-gated when November labels exist.
- Migrated snapshots found on `/data` (separate disk) and merged into the live
  archive: 29,412 of 29,437 indexed polls present, 5.8GB. 112 truncated files
  from the 24 October outage fall back to the previous intact poll.
- Weather (`v3`): ten hourly features from archived forecast runs, cached
  monthly for training and archived live every 30 minutes for serving. 60
  minutes moves from −0.2% to +2.9% against the baseline; 30 minutes barely
  moves. Deployed as `v3`.
- 32 tests. Report: `reports/sprint2/REPORT.md`.

### 11.2 Issue register

| # | Symptom | Root cause | Fix |
| ---: | --- | --- | --- |
| 1 | `uv sync` picked the wrong Python | System Python outside `>=3.12,<3.14` | `uv` pinned 3.12; `.python-version` and `uv.lock` |
| 2 | TLS `CERTIFICATE_VERIFY_FAILED` on the Windows VPS | System clock was wrong; time service stopped | `Start-Service w32time`, `w32tm /resync`; verification kept on |
| 3 | `Stop-ScheduledTask` not recognized | SSH landed in cmd, not PowerShell | Used `schtasks` or `powershell -Command` |
| 4 | LightGBM `lib_lightgbm.dll` missing on Windows | Visual C++ runtime absent | Installed VC++ redistributable |
| 5 | `libgomp.so.1` missing on Ubuntu | Minimal image lacks OpenMP | `apt install libgomp1` |
| 6 | API reads hung while the collector wrote | One SQLite connection shared across FastAPI threads | Per-request connections + 30s snapshot cache |
| 7 | Unknown station id returned fake 0/0 state | No membership check | `404` with a pointer to `/stations` |
| 8 | Every station got the same prediction | Models keyed by trip IDs, live feed uses UUID/legacy IDs | Built and stored a 2,130-entry live→trip bridge from `station_mapping.csv` |
| 9 | 30-minute forecast targeted the 60-minute window | `ceil(30min) + 30min` | Target is the next boundary: `ceil(horizon)` |
| 10 | Negative predicted arrivals | Regression can emit small negatives | Clamp flows at zero |
| 11 | Queue topped by unusable 0-bike/0-dock stalls | Filter checked only operational flags | Exclude stations with no usable bikes or docks; recommendations respect physical possibility |
| 12 | Parquet targets were all zeros | Grouping on `.values` dropped timezone; keys never matched | Re-localise windows to UTC at the source; regression test that compares Parquet sums with event totals |
| 13 | Baseline stage took 28+ minutes | Per-station pandas loop (2,130 iterations × 4 configs) | Vectorised grid and groupby; seconds |
| 14 | GitHub Actions workflows removed too early | Local-only simplification | Recorded as a scope change; workflow restoration is a Sprint 4 requirement |
| 15 | Board cards duplicated or lost statuses | `gh project item-create` prints nothing without `--format json` | Parse JSON ids; deduplicate by title |
| 16 | Windows disk filled; collection died 24 Oct–4 Nov | 11.2GB DB + 1.6GB raw on a 60GB disk | Migrated to Ubuntu with a 700GB disk; outage recorded in `errors` and `coverage` |
| 17 | Database 11.2GB for 8,023 polls | `observations` repeated every station's JSON payload per poll | Removed the table; DB keeps polls/errors/predictions (18MB); API reads raw snapshots |
| 18 | SSH password login denied on Ubuntu | Cloud image disables password auth for root | Used key relay through the Mac; password auth not enabled |
| 19 | Windows key auth stopped working | `administrators_authorized_keys` missing/changed after restart | Reinstalled key, fixed ACLs, restarted sshd |
| 20 | systemd `status=203/EXEC` | venv Python lived under `/root`, unreadable by the service user | Copied Python to `/opt/uv-python`, recreated the venv, `chown` to `bikeflow` |
| 21 | `git pull` refused: dubious ownership | Repo owned by `bikeflow`, pulled as root | `git config --global --add safe.directory /srv/bikeflow` |
| 22 | API task failed with “unrecognized arguments” | `--data-dir` is a global flag placed after `serve` | Put it before the subcommand |
| 23 | SSH tunnel returned empty replies | Windows resolved `localhost` to IPv6 while uvicorn bound IPv4 | Tunnel to `127.0.0.1` explicitly |
| 24 | GitHub push returned HTTP 500 | Transient GitHub error | Retried; push succeeded |
| 25 | Relay archive truncated | SSH connection dropped mid-stream | Transferred per day; verified file counts |
| 26 | `session2` died silently mid-build at 13-month scale | Casting a tz-aware object array to `datetime64[M]` is undefined; the process exited without a traceback | Integer month codes from a UTC-naive index; end-to-end regression test |
| 27 | `v2` `/queue` returned HTTP 500: `index 715835 is out of bounds` | Offset table sized by `max(station_code)`, but unseen stations map to `max + 1` | Size at the unseen code inclusive, fill unseen keys with the global mean, pad short tables on load |
| 28 | Unseen stations scored as a category that does not exist | `len(station_codes)` used as the unknown code, but the mapping also carries live-ID bridges (4,260 vs 2,130) | `unknown_station_code` stored in metadata; test covers the unseen-station path |
| 29 | Archive appeared to be missing 19,312 polls | The migrated snapshots sit on `/data`, a separate 100GB disk that the first audit skipped (`find -xdev`); the live collector writes to `/srv/bikeflow/data/raw` | Merged into one archive: 29,412 of 29,437 indexed polls present, 5.8GB. 112 files truncated by the 24 October outage; the live feature builder falls back to the previous intact poll |

### 11.3 Features delivered

- GBFS discovery with runtime URL resolution (no hardcoded hosts).
- Raw snapshot archive with retrieval time, feed time, TTL, and station reporting
  time preserved.
- Poll index with repeated-source detection and explicit error records.
- Trip audit: schema, timestamps, DST handling, missing IDs, coordinates,
  SHA-256.
- Station mapping with name/coordinate verification and review categories.
- 30/60-minute Parquet targets with explicit eligibility spans.
- Historical-average baseline with held-out MAE.
- Four pooled LightGBM models with chronological evaluation and artifact export.
- FastAPI endpoints: `/health`, `/freshness`, `/stations`,
  `/forecasts/{id}?horizon=30|60`, `/queue`, `/predictions`.
- Stochastic station risk (expected blocked trips, probabilities, capacity-aware move) and physically valid recommendations.
- Prediction log written before the target interval.
- 24/7 collection on a Linux host with systemd restart, key-only SSH, and an SSH
  tunnel for API access.
- Thirteen months of trips (50.5M) with `v2` models: L1 objective, per-key
  offset tables, explicit unknown station code, deployed and scored against the
  same baseline.
- PostgreSQL storage behind one `Store` interface (SQLite fallback), with
  prediction dedup, a target-window logging guard and a 30-day retention rule.
- React dashboard (map, queue, station detail, replay, edge states) served at
  `/dashboard/`, plus `/map`, `/stations/{id}`, `/stations/{id}/history`,
  `/replay` and `/replay/{poll_id}`.
- 52 automated tests and lint/format checks.
- Documentation: project guide, eligibility rules, verification pack, host
  runbooks, Sprint 2 report.

### 11.4 Current status (16 December 2026)

- Collector: active on the Sydney host, one poll per minute, 68,188 raw
  snapshots (14GB, on `/data/bikeflow_raw/gbfs` via symlink) from 16 October,
  2,520 live stations.
- API: active, snapshot age under 60s, model `v5`, storage `postgres`,
  `model_fallback: false`; dashboard served at `/dashboard/`.
- Database: PostgreSQL 18 on the VPS (`polls`, `errors`, `predictions`),
  migrated from SQLite; predictions retained 30 days by `bikeflow-prune.timer`
  and startup pruning (44,012 rows at this check).
- Raw archive: 14GB, no deletion policy.
- Models: `v1` (3 months), `v2` (13 months, calendar, L1 + offset), `v3`
  (+ weather), `v4` (feature groups, median offset, calibration), `v5`
  (1,200 trees, deployed and serving). The live-state correction is trained and
  deployed but disabled by its gate.
- Sprint 1: complete. Sprint 2: complete (all ten cards Done); see
  `reports/session-7/REPORT.md`.
- Next: Sprint 3 (JWT/roles, rate limits, validation, warning-quality
  evaluation); Sprint 4 (Docker, CI/CD, object storage, MLflow, drift).

### 11.5 Sprint 3 modelling branch (`feat/model-improvements`, 16 December 2026)

On a separate branch (not deployed; `main` stays on `v5`) the modelling,
evaluation and feature work proposed in the review was implemented:

- **Rolling-origin evaluation**: `bikeflow rolling-eval` trains variants on six
  chronological folds with 14-day validation/test windows, shared fold feature
  builds and offsets, and reports per-fold/aggregate MAE, bias, busy50 and
  quiet25 slices. `bikeflow cold-start-eval` scores variants on stations
  withheld entirely from training to test area-feature transfer.
- **Warning-quality evaluation**: `bikeflow warning-eval` uses archived GBFS
  snapshots for issue state and observed empty/full events within the horizon,
  distinguishes stations already failed at issue from newly failing stations,
  and reports precision/recall/F1, calibration, per-window top-K precision,
  recall and lift, and a naive current-imbalance baseline.
- **November overlap**: downloaded `202611-citibike-tripdata.zip`; extended
  targets incrementally to `data/processed/v3` (43.3M 30-min rows through 1
  December 2026); built October + November live features (3.58M 30-min rows)
  and retrained the live-state correction with `is_empty`/`is_full` features.
  The November holdout gate enabled 3 of 4 flows but with small gains
  (30-min departures −0.19%; 30-min arrivals +0.39%; 60-min +1.9%/+1.85%).
- **Decision-layer models**: optional LightGBM Poisson boosters trained with
  the per-key offset as `init_score`; `metadata.json` records `decision_model`
  and the API uses Poisson means for scoring while L1 models stay the MAE
  report. Legacy artifacts without `decision_model` serve unchanged.
- **Shrinkage bins**: validation-fitted global, per-hour and per-busy-quartile
  shrinkage weights with sparse-bin fallback (`--shrinkage hour|busy`).
- **New optional feature groups**: `daylight` (4 features), `school` (2, NYC
  DOE calendar), `area` (10 static features from PLUTO, Census Reporter ACS,
  LEHD LODES, TIGER gazetteer and OpenStreetMap via Overpass) and `events`
  (3, ESPN sports schedules for four major venues; concerts not included).
  `station` stays the original 3 columns so old metadata rebuilds identically.
- **Tuning knobs**: `--num-leaves`, `--min-child-samples`, `--colsample`,
  `--learning-rate`.

Full numbers and limitations: `reports/session-8/REPORT.md`. Tests: 77 passed,
6 skipped; `ruff check src tests` passes.


### 11.6 Sprint 3 completion (24 December 2026, branch `feat/model-improvements`)

- **Security**: `src/bikeflow/auth.py` implements HS256 JWTs (stdlib), PBKDF2-
  HMAC-SHA256 password hashing (`bikeflow hash-password`,
  `bikeflow generate-secret`), `operator`/`admin` roles, `/auth/token`,
  `/auth/me`, `/admin/summary`, protected operational routes, three default
  rate-limit buckets (global/login) with 429/Retry-After/headers, security
  headers, and fail-closed configuration (`BIKEFLOW_JWT_SECRET` >= 32 chars,
  `BIKEFLOW_USERS_FILE` mode 600 or `BIKEFLOW_USERS_JSON`, no plaintext).
  Dashboard has a login screen/token/logout/session-expiry flow.
- **Validation & robustness**: station-information validation, disabled-asset
  count validation, weather payload schema/range/timestamp validation,
  idempotent poll ingestion, corrupt/missing snapshot 503 behavior, inference
  fallback to baseline tables with `model_fallback: true`, station
  addition/removal/capacity-change handling.
- **Evaluation**: warning outcomes mark non-observed outcomes unevaluable
  (`outcome_observed`), distinguish already-failed from newly failing stations,
  match end-of-horizon snapshots within `--snapshot-tolerance-minutes`
  (default 2) for inventory MAE/bias, and support `warning-lead-eval
  --lead-times 30 60 120` lead-time capture. Trip-based flow MAE remains
  separate (rolling/cold-start eval).
- **Prediction log**: now also stores `expected_bikes`, `expected_docks` and
  `state`, with legacy SQLite/PostgreSQL migration.
- **Compliance audit**: every Sprint 1–3 `PLAN.md` requirement is mapped to
  code/tests in `reports/sprint3/REPORT.md` §4.
- **Causal limitation**: staff rebalancing and demand constrained by empty/full
  stations (departures cannot occur from an empty station) affect observed
  flows and failure events. Public data cannot identify latent demand or prove
  a causal benefit of dispatch recommendations; warning metrics measure
  predictive skill/association only.


### 11.7 Sprint 4 completion (24 December 2026)

- Docker: multi-stage `Dockerfile` (Node frontend + Python/LightGBM runtime),
  `docker-compose.yml` with postgres, api, collector, weather loop, prune,
  trainer profile and optional MLflow/Airflow (`docker/airflow.Dockerfile`,
  `dags/bikeflow_daily.py`). CI builds and smoke-tests the production image.
- CI/CD: `.github/workflows/checks.yml` (Python, dashboard, compose, Docker) and
  `.github/workflows/deploy.yml` (push to main builds dashboard, syncs VPS,
  restarts services, verifies health/dashboard) restored and tracked; GitHub
  secrets hold VPS deploy key, no secrets in Git.
- Public HTTPS: provider NAT blocks 80/443, so Caddy was disabled and a
  Cloudflare quick tunnel (`ops/bikeflow-public.service`) exposes the
  authenticated API/dashboard at a public `trycloudflare.com` URL; permanent
  custom domain requires a named tunnel or provider port forwarding + TLS.
- Operations: `ops/backup.sh` + backup timer (PostgreSQL dump, models/reports,
  SHA256SUMS, optional rclone/S3 upload, opt-in raw snapshots), verified restore
  drill; drift-check timer; active-model file + `ops/activate-model.sh` for
  activation/rollback.
- MLOps: `src/bikeflow/monitoring.py` (`drift-check`, `log-experiment`,
  `promotion-gate`) with versioned experiment records/optional MLflow logging
  and promotion gate comparisons on identical chronological rows; accepted and
  rejected candidates demonstrated in `reports/sprint4/`.

### 11.8 MLOps loop, MLflow and full-stack Compose verification (30 December 2026)

- **Scheduled label/outcome evaluation:** `bikeflow mlops-cycle --evaluate-only`
  checks S3 for the next monthly trip archive, downloads/extends targets
  automatically when it appears, evaluates the active model on the new labels,
  matches stored prediction rows to the new trip outcomes, reads
  `drift_latest.json`, and writes `data/mlops/state.json` with
  `fresh_labels`, `drift_status`, `monitoring_warrants_retrain` and
  `retrain_required`. Production VPS runs this lightweight task daily at 05:30
  UTC via `ops/bikeflow-mlops.service/.timer`.
- **Triggered retraining and promotion gate:** `bikeflow mlops-cycle
  --skip-evaluate` (Compose `trainer` profile and the `bikeflow_mlops` Airflow
  DAG) conditionally trains the next candidate with the selected
  `no_holiday_tuned` recipe + calibrated Poisson, writes an experiment record,
  runs the identical-row forecast promotion gate (and risk gate when report
  files are supplied), and never bypasses the gate on drift alone. Activation
  requires explicit `--activate-if-accepted`.
- **MLflow and accepted lightweight registry:** versioned JSON experiment
  records (`reports/experiments/<v>.json`) plus PostgreSQL/SQLite
  `evaluations` rows are the accepted lightweight production implementation for
  the 3 GB VPS. The optional Compose `mlflow` profile is real MLflow tracking:
  `bikeflow log-experiment --version v5 --mlflow-uri http://127.0.0.1:5000`
  (or `http://mlflow:5000` in Compose) logs params, metrics, tags and artifact
  SHA-256 tags through MLflow's REST API without needing the MLflow Python
  client.
- **Production orchestration choice:** production remains systemd because the
  VPS has 2 vCPU / 3 GB RAM; full training, Airflow and MLflow run through the
  packaged Compose profiles on a larger host. `ops/verify-compose.sh` validates
  the full stack locally (postgres, api, collector, weather, prune, trainer,
  MLflow, Airflow) and executes the MLOps Airflow tasks.
- **Evidence:** `reports/mlops/REPORT.md` and
  `reports/mlops/COMPOSE_VERIFICATION.txt`.
