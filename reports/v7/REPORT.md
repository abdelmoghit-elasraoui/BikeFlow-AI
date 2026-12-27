# Candidate v7 evaluation and forecast/risk separation

Branch: `feat/forecast-risk-separation` · 27 December 2026

## 1. Code changes implemented

- **Separate point forecast and risk layers.**
  - API serves L1 median forecasts as `forecast_departures` / `forecast_arrivals`.
  - Calibrated Poisson means are only used for risk/scoring (`p_empty`, `p_full`, `risk_score`, capacity targets) and exposed as `decision_departures` / `decision_arrivals`.
  - Live-state corrections modify the L1 point forecast only; calibrated Poisson risk rates remain on their validation-calibrated scale.
  - `monitoring.evaluate_version_window` always computes forecast MAE from L1 and reports Poisson decision metrics separately (`decision` block).
  - `warning_eval` uses calibrated Poisson for risk assessment and L1 (with live correction when enabled) for expected inventory/forecast fields.
- **Validation-only Poisson calibration.**
  - `fit_poisson_scale` fits a mean-ratio scale on validation rows only, stored under `metadata.decision_model...calibration`.
  - Applied in API, monitoring, warning evaluation, and rolling evaluation; absent calibration in older metadata defaults to `1.0`.
- **Separate gates.**
  - `promotion-gate` is a forecast gate using L1 metrics; optional `--candidate-risk-file/--active-risk-file` also requires the risk gate.
  - Added `risk-gate` CLI and `risk_gate()` comparing warning precision/recall, calibration, and inventory MAE.
- **Rolling evaluation.**
  - Added memory-conscious per-fold target loading for full-station rolling runs.
  - Added variant `params`/`early_stopping` reporting and progress callbacks.
  - Rolling now records raw and calibrated Poisson metrics and calibration scale.
- **Training options.**
  - Added `--val-days`, `--test-days`, `--early-stopping` to `train`.
  - Stricter live-correction gate: requires ≥0.5% MAE improvement and ≥50% validation windows improved.
- **Tests:** `107 passed, 7 skipped`; `ruff check` and `ruff format --check` pass.

## 2. Fair `v6` vs `v5` forecast gate (same rows, 18 Nov–2 Dec 2026)

`v6` was previously rejected because Poisson outputs were compared with MAE.
With the separation, `v6` L1 still fails the forecast gate:

- Mean improvement **−0.35%**, worst slice **−0.92%**, worst busy **−2.85%**.
- `v6` forecast metrics: 30m dep `0.7335` vs `v5 0.7326`; 30m arr `0.7299` vs `0.7302`; 60m dep `1.2521` vs `1.2407`; 60m arr `1.2562` vs `1.2515`.
- Evidence: `reports/v7/promotion_v6_vs_v5_l1_gate.json`.

## 3. Rolling evaluation (all flows, both horizons, 3 chronological folds, all stations)

Variants: `base_global`, `base_busy`, `no_holiday_tuned` (groups calendar/weather/station, busy shrinkage, `num_leaves=63`, `min_child_samples=80`, `colsample=0.8`, Poisson; 50 trees screening cap). Folds: Feb, Jun–Jul, Oct–Nov 2026.

Mean MAE across folds:

| Variant | 30m dep | 30m arr | 60m dep | 60m arr |
|---|---:|---:|---:|---:|
| `base_global` | 0.7842 | 0.7938 | 1.3081 | 1.2923 |
| `base_busy` | 0.7813 | 0.7904 | 1.2993 | 1.2806 |
| `no_holiday_tuned` L1 | **0.7659** | **0.7635** | **1.2555** | **1.2856** |
| `no_holiday_tuned` calibrated Poisson | **0.7492** | **0.7467** | **1.1792** | **1.1825** |
| `no_holiday_tuned` raw Poisson | 0.7712 | 0.7690 | 1.2414 | 1.2430 |

Calibrated Poisson improved dramatically over raw Poisson (scale ~0.989–0.990) and had small biases (+0.014 to +0.031). Full evidence: `reports/v7/rolling_eval.json`.

## 4. `v7` candidate trained on `v3` (14 months, 23:24 UTC)

Config: `no_holiday_tuned`, 2,000-tree cap, busy shrinkage, median offset, calibrated Poisson, 14 months (`202510`–`202611`), test window 18 Nov–1 Dec 2026.

| Horizon | Flow | L1 MAE | Baseline | Improvement | L1 busy50 | Poisson calibrated MAE | Scale |
|---|---:|---:|---:|---:|---:|---:|---:|
| 30 min | departures | 0.7195 | 0.8386 | +14.20% | 2.948 | 0.7564 | 0.9893 |
| 30 min | arrivals | 0.7227 | 0.8341 | +13.36% | 3.039 | 0.7633 | 1.0012 |
| 60 min | departures | 1.2526 | 1.4030 | +10.72% | 5.342 | 1.2501 | 0.9911 |
| 60 min | arrivals | 1.2564 | 1.3972 | +10.08% | 5.432 | 1.2594 | 0.9961 |

### Forecast gate vs `v5` (same 18 Nov–2 Dec rows)

- Overall mean improvement **+0.56%** (`overall_improvement: true`).
- Slices: 30m dep **+1.86%**, 30m arr **+1.19%**, 60m dep **−0.71%**, 60m arr **−0.09%**.
- Worst slice **−0.71%** fails the 0.5% no-regression cap; busy-50 passes (worst **−1.43%**, cap 2%).
- **Decision: `v7` REJECTED by forecast gate; `v5` remains production.** Evidence: `reports/v7/promotion_v7_vs_v5_forecast.json`.

## 5. Risk gate on archived November VPS snapshot sample

Run on 10 Nov 2026 snapshots (98,517 evaluable 30m station-windows; 48,213 60m) with `v7` live correction enabled for point forecasts and calibrated Poisson risk rates:

- **30m risk gate ACCEPTED:** precision `0.2526` vs `0.2525`; recall `0.9852` vs `0.9842`; critical recall `0.6235` vs `0.6061`; new-failure recall `0.9809` vs `0.9782`; inventory bikes MAE `0.9431` vs `0.9658`; docks `0.9230` vs `0.9442`; `p_empty` error `0.0462` vs `0.0557`; `p_full` error `0.0590` vs `0.0657`.
- **60m risk gate ACCEPTED:** precision `0.3031` vs `0.3027`; recall `0.9818` vs `0.9788`; critical recall `0.6304` vs `0.6019`; new-failure recall `0.9725` vs `0.9651`; inventory bikes `1.3496` vs `1.3949`; docks `1.3217` vs `1.3758`; calibration errors improved.
- Evidence: `reports/v7/risk_gate_nov10_30min.json`, `reports/v7/risk_gate_nov10_60min.json`, `reports/v7/warning_v*_nov10_*.json`.
- Note: this is a one-day VPS snapshot sample; full November/December evaluation awaits the final candidate after December labels.

## 6. VPS data use and blocked December final holdout

- Checked VPS: 84,409 raw GBFS snapshots through 27 Dec (17 GB) plus old duplicate archive; no new trip archive. S3 `202612-citibike-tripdata.zip` still 404.
- Generated December live-state features on the VPS from archived snapshots (station codes identical to v5/v6/v7):
  - 30m: 2,750,473 rows, 2,127 stations, 1,295 windows (1 Dec–27 Dec).
  - 60m: 1,374,174 rows, 2,127 stations, 647 windows.
  - Combined Oct–Dec local files: `data/processed/live_2026_10-12_{30,60}min.parquet`.
- Downloaded 10–11 Nov VPS snapshots (575 MB, 2,880 files) for the risk sample.
- December labels are still unavailable, so the untouched December final validation/promotion cannot be completed yet; expected mid-January 2027.

## 7. Live-state correction against `v7`

Trained on Oct–Nov labelled overlap plus December VPS snapshot features (unlabelled December rows join only where trip labels exist). Chronological validation starts 24 Nov 18:00 UTC; strict gate requires ≥0.5% MAE gain and ≥50% windows improved.

| Horizon | Flow | Calendar MAE | Blended MAE | Improvement | Windows improved | Enabled |
|---|---:|---:|---:|---:|---:|---|
| 30 min | departures | 0.7199 | 0.7112 | +1.21% | 67.7% | yes |
| 30 min | arrivals | 0.7215 | 0.7052 | +2.25% | 70.3% | yes |
| 60 min | departures | 1.3470 | 1.3189 | +2.09% | 74.0% | yes |
| 60 min | arrivals | 1.3402 | 1.2999 | +3.01% | 87.3% | yes |

All four live corrections passed the stricter gate and are stored in `data/models/v7/live_*`; `live_metrics.json` records validation evidence. API smoke test confirmed 4 L1 + 4 calibrated Poisson + 4 live-correction models load for `v7`.

## 8. Decision

- Keep `v5` in production.
- `v6` and `v7` are documented rejected candidates; `v7` is close (positive overall, improved 30-minute flows) but fails the 60-minute departure slice cap.
- Next action when December archive arrives: extend to `v4`, retrain selected recipe on 15 months, run forecast + risk gates on untouched December rows, and retrain live correction on the December overlap.
