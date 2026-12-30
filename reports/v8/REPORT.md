# v8 failure-risk evaluation and deployment

Branch: `feat/v8-failure-risk` · 30 December 2026

## 1. Summary

v8 keeps the deployed `v5` flow model unchanged and adds a separate,
calibrated failure-risk bundle for working stations (`bikes > 0` and
`docks > 0`):

- six LightGBM classifiers: `new_empty`, `new_full`, `new_any` at 30 and 60
  minutes;
- one L1 outage-severity model for failed minutes in the next 4 hours;
- validation-only Platt calibration for each classifier;
- live-state, e-bike, disabled-slot, history, neighbour, city, calendar/holiday
  and weather features (85 total);
- a queue split between working stations `about_to_fail` and a separate
  `already_failed` bucket;
- a multi-week promotion gate requiring at least 14 evaluation day slices.

The final decision and measured metrics are in sections 4 and 5. Only real
archived GBFS snapshots were used for training and evaluation; no synthetic
numbers are reported.

## 2. What changed

| Area | Change |
| --- | --- |
| `src/bikeflow/failure.py` | Raw snapshot matrix parser, 85-feature builder, working-station labels, calibrated training, duration severity model, bundle loader/predictor, serving frame, range evaluation (full or chunked) and gate. |
| `src/bikeflow/live.py` | `list_polls` now enforces the documented half-open `[start, end)` timestamp interval across midnight instead of only filtering by date. |
| `src/bikeflow/api.py` | Loads the failure bundle; adds `p_new_empty`, `p_new_full`, `p_new_any`, `failure_priority`, `expected_outage_minutes_4h`; separates `queue` from `already_failed`; reuses the live weather archive; reports `failure_model_loaded` in health/admin/map/queue; falls back to boundary closeness if the bundle or inference is unavailable. |
| `src/bikeflow/store.py` | Adds the five failure prediction columns to SQLite/PostgreSQL schemas, migrations and UPSERTs. |
| `src/bikeflow/cli.py` | Adds `failure-train`, `failure-eval` (including `--chunk-days`) and `failure-gate` (default 14-day minimum). |
| `src/bikeflow/warning_eval.py` | Reports working-station new-failure metrics, already-failed/working counts, closest-to-boundary and imbalance baselines, and top-20 composition. |
| `dashboard/src/components/QueuePanel.jsx` | Splits the queue into working stations about to fail and already empty/full stations, showing failure probability and estimated outage. |
| `dashboard/src/components/StationDetail.jsx` | Shows `P(new failure)`, empty/full components, 4-hour outage estimate and updated priority note. |
| `ops/activate-model.sh` | Validates failure metadata, all six classifier artifacts and the duration artifact before activating a failure-package version. |
| `tests/test_failure.py` | Adds tests for raw dataset construction, training/bundle loading, gate acceptance/rejection and day-count rules, cross-midnight weather serving, chunked evaluation and API queue splitting. |

## 3. Data and modelling

### Training

Training used real raw GBFS snapshots from the local complete archive for
10 November 2026:

```bash
bikeflow --data-dir data failure-train --models data/models --version v8 \
  --base-flow-version v5 --start "2026-11-10 00:00" --end "2026-11-10 15:45" \
  --issue-step 15 --train-fraction 0.85 --val-fraction 0.14 \
  --trees 150 --num-leaves 15 --min-child-samples 100 \
  --dataset-out data/failure_train_nov10_am.parquet \
  --weather-cache data/raw/weather_ext
```

- 945 one-minute polls, 46 issue times every 15 minutes, 97,980 rows
  (85,915 working rows).
- Labels: `new_empty` / `new_full` / `new_any` if a station that is working at
  issue time is observed empty/full at any future snapshot within 30 or 60
  minutes; rows without a valid future observation are excluded. Stations
  already empty or full are not training positives and are excluded by the
  `is_working` mask.
- 85 features: 19 current-state (including e-bikes, disabled bikes/docks,
  availability flags and ratios), 34 history (`5/15/30/60/120` min means,
  minima, empty/full fractions and 15/60 min deltas), 9 neighbour/city context
  (500 m and 1000 m), 8 calendar/holiday and 15 weather features.
- Chronological split by issue time: train through `2026-11-10 09:51:17 UTC`,
  validation through `2026-11-10 11:23:15 UTC`, remaining issue times held out
  inside the training build. Platt calibration is fitted on validation rows
  only.
- `scale_pos_weight` is capped at 100; final parameters: 150 trees, 15 leaves,
  minimum 100 child samples, learning rate 0.05, subsample 0.9, feature
  fraction 0.8, seed 42.
- The duration model is an L1 regressor for failed minutes in the next 4 hours.
  Model metadata and SHA-256 hashes are in `reports/v8/model_manifest.json`.

### Evaluation protocol

- **Local held-out sample:** 10 November 12:00 → 12 November 00:00 UTC (135
  issue times, two date slices, 248,010 working observed rows per horizon) on
  the local complete raw snapshots. This sample starts after the training cut
  and is not used for calibration.
- **Primary multi-week evaluation:** 12 November → 26 November 2026 at 00:00
  UTC (14 date slices) on the VPS raw archive, evaluated one calendar day at a
  time with a 125-minute history warmup to keep memory bounded on the 3 GB VPS.
  The VPS evaluation code is the same branch code copied to `/tmp`; weather
  came from the archived forecast cache (`data/raw/weather_ext`).
- Baselines on the same working, observed rows: closest-to-boundary
  (`1 - min(bike_ratio, dock_ratio)`) and current imbalance
  (`|bikes - docks| / (bikes + docks)`).
- Gate checks (default): both 30 and 60 minute horizons present; top-20
  `new_any` precision ≥ 0.40; improvement over closest-to-boundary ≥ 5
  percentage points; absolute calibration bias ≤ 0.03; at least 14 evaluation
  day slices. All checks must pass.

## 4. Results

### 4.1 Primary multi-week evaluation (VPS raw archive, 2026-11-12 → 2026-11-26)

Completed over 14 daily chunks: **1,273 issue times, 2,310,447 working observed
rows per horizon, 14 date slices** (log elapsed 14 days × ~70 s/day on the
2 vCPU VPS, with timestamped progress lines).

| Horizon | Rows | Model P@20 | Boundary P@20 | Imbalance P@20 | Improvement pp | Event rate | Mean pred | Calibration bias | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 min | 2,310,447 | 0.5280 | 0.4447 | 0.4461 | +8.33 | 0.0553 | 0.0564 | +0.0011 | 0.0401 | 0.0037 |
| 60 min | 2,310,447 | 0.6327 | 0.5328 | 0.5342 | +9.99 | 0.0886 | 0.0874 | -0.0013 | 0.0599 | 0.0160 |

`new_any` is the gate score; the model beats both closest-to-boundary and
imbalance baselines by ~8–10 points and is calibrated to within 0.13
percentage points of the observed event rate at both horizons.

Per-outcome quality (working, observed rows):

| Horizon | Outcome | Event rate | P@10 | P@20 | P@50 | Brier | ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 min | `new_empty` | 0.0266 | 0.4319 | 0.3922 | 0.3255 | 0.0207 | 0.0080 |
| 30 min | `new_full` | 0.0288 | 0.5382 | 0.5033 | 0.4293 | 0.0197 | 0.0037 |
| 30 min | `new_any` | 0.0553 | 0.5642 | 0.5280 | 0.4552 | 0.0401 | 0.0037 |
| 60 min | `new_empty` | 0.0439 | 0.5430 | 0.5019 | 0.4357 | 0.0308 | 0.0031 |
| 60 min | `new_full` | 0.0449 | 0.6449 | 0.6108 | 0.5299 | 0.0298 | 0.0100 |
| 60 min | `new_any` | 0.0886 | 0.6643 | 0.6327 | 0.5643 | 0.0599 | 0.0160 |

All 14 daily slices beat the closest-to-boundary baseline at both horizons
(per-day improvement ranged from +4.61 to +11.37 pp at 30 min and +4.44 to
+13.68 pp at 60 min; the gate evaluates the pooled 14-day improvement):

| Date | 30m model | 30m boundary | 30m Δpp | 60m model | 60m boundary | 60m Δpp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026-11-12 | 0.4911 | 0.4028 | +8.83 | 0.5894 | 0.4867 | +10.28 |
| 2026-11-13 | 0.3872 | 0.3200 | +6.72 | 0.5056 | 0.4317 | +7.39 |
| 2026-11-14 | 0.5011 | 0.4550 | +4.61 | 0.6106 | 0.5661 | +4.44 |
| 2026-11-15 | 0.5005 | 0.4092 | +9.13 | 0.6174 | 0.5000 | +11.74 |
| 2026-11-16 | 0.5348 | 0.4424 | +9.24 | 0.6272 | 0.5255 | +10.16 |
| 2026-11-17 | 0.5433 | 0.4594 | +8.39 | 0.6322 | 0.5256 | +10.67 |
| 2026-11-18 | 0.5739 | 0.4878 | +8.61 | 0.6739 | 0.5556 | +11.83 |
| 2026-11-19 | 0.6022 | 0.4885 | +11.37 | 0.6846 | 0.5725 | +11.21 |
| 2026-11-20 | 0.5685 | 0.5092 | +5.92 | 0.6908 | 0.6027 | +8.80 |
| 2026-11-21 | 0.6103 | 0.5130 | +9.73 | 0.7016 | 0.6103 | +9.13 |
| 2026-11-22 | 0.5400 | 0.4606 | +7.94 | 0.6650 | 0.5678 | +9.72 |
| 2026-11-23 | 0.5372 | 0.4467 | +9.06 | 0.6350 | 0.5206 | +11.44 |
| 2026-11-24 | 0.5220 | 0.4203 | +10.16 | 0.6324 | 0.4956 | +13.68 |
| 2026-11-25 | 0.4785 | 0.4102 | +6.83 | 0.5903 | 0.4968 | +9.35 |

### 4.2 Local held-out sample (2026-11-10 12:00 → 2026-11-12 00:00)

135 issue times, 2 date slices, 248,010 working observed rows per horizon:

| Horizon | Rows | Model P@20 | Boundary P@20 | Imbalance P@20 | Improvement pp | Event rate | Mean pred | Calibration bias | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 min | 248,010 | 0.6400 | 0.5478 | 0.5459 | +9.22 | 0.0720 | 0.0711 | -0.0009 | 0.0483 | 0.0070 |
| 60 min | 248,010 | 0.7230 | 0.6300 | 0.6267 | +9.30 | 0.1136 | 0.0979 | -0.0156 | 0.0726 | 0.0164 |

Per-outcome P@20 at 30 min: `new_empty` 0.5296, `new_full` 0.5981,
`new_any` 0.6400; at 60 min: `new_empty` 0.6256, `new_full` 0.6833,
`new_any` 0.7230. The two local slices both beat boundary (30 min: 0.7372 vs
0.6404 on 10 Nov, 0.5881 vs 0.4983 on 11 Nov; 60 min: 0.8128 vs 0.7191 and
0.6750 vs 0.5824). The local report alone has only two day slices, which is
below the multi-week gate; the VPS 14-day report is the primary evidence.

### 4.3 Outage severity (4-hour failed minutes)

On the local held-out sample (`observed_duration` working rows, 248,010 rows):
mean actual outage minutes 2.35, mean predicted 2.58, MAE 3.29 minutes, bias
+0.23 minutes. Among the top-20 `new_any` risk stations per issue time, the
mean predicted 4-hour outage is 40.34 minutes versus 17.03 actual minutes
(MAE 26.26), so the severity estimate is flagged as an estimate rather than a
guaranteed duration. The model-build metadata test metrics on its small
chronological test fold are retained in `failure_metadata.json`.

### 4.4 Gate result

**ACCEPTED** by `failure-gate` with default criteria (`min_top20_precision=0.40`,
`min_improvement_pp=5.0`, `max_calibration_bias=0.03`, `min_eval_days=14`,
both horizons required). Evidence: `reports/v8/failure_gate.json`
(generated `2026-12-30T10:33:04Z`).

| Horizon | Model P@20 | Boundary P@20 | Δpp | Calibration bias | Days | Beats boundary | Precision bar | Calibration | Enough days |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| 30 min | 0.5280 | 0.4447 | +8.33 | +0.0011 | 14 | ✓ | ✓ | ✓ | ✓ |
| 60 min | 0.6327 | 0.5328 | +9.99 | -0.0013 | 14 | ✓ | ✓ | ✓ | ✓ |

**Decision: deploy v8.** The flow model remains the `v5` recipe; only the
failure-risk bundle and serving/queue additions are activated.

## 5. Serving, verification and deployment

### Local verification

- `ruff check src tests` and `ruff format --check src tests`: pass.
- `pytest -q`: **120 passed, 7 skipped** (PostgreSQL-env tests skipped).
- Dashboard production build (`npm run build`): pass.
- API smoke with the v8 bundle and a temporary raw snapshot directory and
  weather archive: `/queue?horizon=30` returned 200 with
  `failure_model_loaded=true`, five working rows and five already-failed rows;
  the top working row returned `p_new_any=0.6809`, `p_new_empty=0.0021`,
  `p_new_full=0.5593`, `expected_outage_minutes_4h=58.0` and
  `failure_model_fallback=false`; `/map?horizon=60` returned 200 with 2,451
  scored stations; prediction columns were persisted through the extended
  schema.
- Mid-snapshot weather serving test (`test_recent_serving_frame_joins_weather_across_midnight`)
  verifies both the cross-midnight poll fix and the live weather join.

### Production deployment

- Gate accepted on the 14-day VPS evaluation; PR #34 (checks all green:
  python, dashboard, compose) merged to `main` as `3d64ad3`.
- The first deploy run (`52732174398`) showed the existing `sleep 3` readiness
  check racing uvicorn startup (API was healthy immediately afterwards); deploy
  workflow `b71b31a` now polls `/health` for up to 30 seconds. Re-run
  `52732322639` passed both deploy and verify jobs.
- `v8` bundle staged at `/srv/bikeflow/data/models/v8` (the identical `v5`
  flow artifacts plus the failure metadata, six classifiers, duration model and
  updated metadata version/base-flow fields); failure artifact SHA-256 values
  matched `reports/v8/model_manifest.json`.
- Activated through `sudo /srv/bikeflow/ops/activate-model.sh v8`, which
  validated the failure package (85 features) and flow artifacts before
  switching `/srv/bikeflow/data/active_model`.
- Post-activation `/health` (authenticated production API, PostgreSQL, auth
  enabled): `status=ok`, `model_version=v8`,
  `dataset_hash=d45c57612a510863...`, `model_fallback=false`,
  `failure_model_loaded=true`, `storage=postgres`, `auth_enabled=true`.
  `bikeflow-api` and `bikeflow-collector` are active; `active_model` is `v8`
  and `previous_model` is `v5`.
- Authenticated serving smoke on the live snapshot: `/queue?horizon=30`
  returned `model_version=v8`, `failure_model_loaded=true`, 5 working and 5
  already-failed rows; the top working station had `queue_bucket=about_to_fail`,
  `p_new_any=0.3979`, `p_new_empty=0.3515`, `p_new_full=0.0005`,
  `expected_outage_minutes_4h=22.4`, `failure_model_fallback=false`; the first
  horizon-60 call returned `p_new_any=0.4302` from cache in 0.71 s (first
  horizon-30 inference took 6.77 s while loading 125 raw polls on the 2 vCPU
  VPS). Rollback command: `sudo /srv/bikeflow/ops/activate-model.sh v5`.

## 6. Limitations and follow-up

- The local training data available for this branch covers one morning
  (10 November 2026); the multi-week evidence is a held-out evaluation on the
  VPS raw archive. Retraining on a broader multi-day snapshot window is the
  first improvement step once compute/data movement is scheduled.
- Serving horizons are 30 and 60 minutes, matching the existing API and
  dashboard. The archived warning evaluation still covers 30/60/120-minute lead
  time separately.
- The failure models are a separate bundle; they do not retrain the `v5` flow
  model. The MLOps timer still monitors the flow evaluation loop; scheduled
  failure-bundle retraining/gating is a follow-up.
- Already empty/full stations are deliberately kept in a separate queue bucket
  and are never counted as new failures. Closed/unavailable stations are not
  labelled as operational failures.
- Weather features in serving use the live forecast archive (`data/weather`);
  if it is missing or lacks the current hour, LightGBM handles NaN inputs and
  the API labels failure fallback only when inference itself is unavailable.
