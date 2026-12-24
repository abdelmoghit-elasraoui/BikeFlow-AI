# Session 8 — Sprint 3 modelling improvements

Branch: `feat/model-improvements` · 16 December 2026

This branch implements the modelling and evaluation improvements proposed in
the Sprint 2 review: rolling-origin measurement, warning-quality evaluation,
the November live-state retrain, Poisson decision models, hour/busy shrinkage,
new deterministic/static feature groups, feature ablation, light tuning knobs
and withheld-station (cold-start) evaluation. Nothing here was deployed to the
VPS; `main` remains on model `v5`.

## 1. What was added

| Area | Files / commands | What it does |
| --- | --- | --- |
| Rolling-origin evaluation | `src/bikeflow/evaluate.py`, `bikeflow rolling-eval`, `bikeflow cold-start-eval` | Retrains each variant on 6 chronological folds with 14-day validation/test windows; reports per-fold and aggregate MAE/bias, busy50 and quiet25 slices; supports feature-group ablation, shrinkage modes, Poisson variants, and withheld-station cold-start scoring. |
| Warning-quality evaluation | `src/bikeflow/warning_eval.py`, `bikeflow warning-eval` | Reads archived GBFS snapshots for issue state and observed empty/full events inside the forecast horizon; reports precision/recall/F1, calibration (`mean_p_empty`/`mean_p_full` vs event rates), per-window top-K precision/recall/lift for priority/p_empty/p_full and a naive current-imbalance baseline, plus new-vs-existing failure splits. |
| November targets | `src/bikeflow/incremental.py`, `bikeflow extend-targets` | Adds `202611` (4 parts, 3.73M raw rows) to the 13-month build without rescanning old months; preserves old spillover rows and sums by station/window. New `data/processed/v3`: 43,335,120 rows @30min, 21,667,560 @60min, through 1 Dec 2026. |
| Live-state retrain | `live.py` + `live-features`/`train-live` | Added explicit `is_empty` and `is_full` to the live feature definition and serving path (backward-compatible derivation for old live files); fixed live training to rebuild the deployed model's full feature groups (calendar/weather/holiday/station) from metadata; retrained on Oct + Nov overlap. |
| Poisson decision models | `model.py`, `api.py`, `--poisson` | Trains a second LightGBM booster per horizon/flow with the Poisson objective and per-key offset as `init_score`; stores `decision_model` in metadata; API serves Poisson means to scoring while keeping L1 boosters for MAE reporting. |
| Shrinkage bins | `model.py`, `--shrinkage global\|hour\|busy` | Fits validation-only shrinkage weights globally, by local hour, or by baseline-flow quartile with sparse-bin fallback; API resolves per row via `calibration_weight`. |
| New feature groups | `features.py`, `school_calendar.py`, `daylight`, `school`, `area`, `events` | Daylight (4), NYC public school calendar (2), static area features (10), major-venue sports events (3). Existing `v5` metadata still builds its original 27-column matrix. |
| Static area data | `static_data.py`, `bikeflow static-features` | Offline download/join of PLUTO lots, Census Reporter ACS tract population, LEHD LODES jobs, 2023 tract gazetteer centroids and OpenStreetMap POIs/water over the 2,130 matched stations; 10 neighbourhood features, zero missing rows. |
| Event schedule | `events_data.py`, `bikeflow events-fetch` | ESPN public schedule JSON for Yankees, Mets, Knicks, Rangers and Nets at the four arenas/stadiums → 577 sports events (2025–2027). Concerts/other events are not covered; documented limitation. |
| Tuning knobs | `cli.py`, `model.py` | `--num-leaves`, `--min-child-samples`, `--colsample`, `--learning-rate`; rolling variants can carry per-variant params. |

Tests: **77 passed, 6 skipped** locally (the six skips are Postgres-env store
tests); `ruff check src tests` passes. New tests cover all feature groups,
static data build from cached sources, Poisson decision serving, calibration
bin lookup, rolling folds/evaluation, warning outcomes/metrics, full feature/API
serving and cold-start evaluation.

Static area table built on 2,130 matched stations with no missing values from
858,312 PLUTO lots (office floor area), 2,327 ACS tracts (population), LODES
workplace jobs, 2023 TIGER tract centroids, 2,075 OSM subway entrances, 2,933
parks, 192 universities and 129,298 water/coastline vertices. Events file has
577 ESPN sports events across the four venues (no concerts). Static sources are
cached under `data/static/sources`; targets/features/live files under `data/`
are gitignored as before.

## 2. Live-state retrain with the November overlap

Downloaded `202611-citibike-tripdata.zip` (232.8 MB, S3; available 7 Dec 2026)
and extended targets to `data/processed/v3`. Built November live features on
the VPS from the raw snapshot archive (`2026-11-04` → `2026-12-01`) and combined
them with the October overlap:

- 30-min live rows: **3,583,858** (3,534,647 labelled overlap; 1,275 Nov
  windows); 60-min: **1,789,800** (1,765,209 labelled; 637 Nov windows).
- Validation is the last 20% of chronological overlap windows
  (from 23 Nov 23:30 UTC), not a random split.

| Horizon | Flow | Validation MAE calendar | Blended | Improvement | Windows improved | Gate |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 30 min | departures | 0.6988 | 0.7001 | −0.19% | 47.5% | disabled |
| 30 min | arrivals | 0.6974 | 0.6947 | +0.39% | 70.0% | enabled |
| 60 min | departures | 1.2198 | 1.1967 | +1.89% | 88.2% | enabled |
| 60 min | arrivals | 1.2350 | 1.2122 | +1.85% | 84.6% | enabled |

The October-only correction's 7.8–12.6% gain did not survive real November
labels: 30-minute departures got slightly worse, and the real gains are small
and mostly at 60 minutes. This is consistent with the review's warning that
the October gain was a seasonal level fix. Staged artifacts are in
`data/models/v5_nov_live/` (local only; not deployed).

## 3. Rolling-origin and ablation results

`data/processed/v3` (14 months incl. Nov), 30-minute departures, 50 trees,
6 chronological folds, deterministic 20% station screening sample (`--station-fraction 0.2`)
to fit the laptop budget; variants in `reports/session-8/rolling_variants.json`.

| Variant | Mean MAE ± std | Baseline | Mean improvement | Wins | Mean bias | Busy50 MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_poisson` | 0.8654 ± 0.1985 | 0.9260 | +7.54% | 6/6 | -0.4670 | 2.4225 (base 2.6576) |
| `hour_shrinkage` | 0.8632 ± 0.2002 | 0.9260 | +7.82% | 6/6 | -0.4769 | 2.4153 (base 2.6576) |
| `busy_shrinkage` | 0.8617 ± 0.2027 | 0.9260 | +8.04% | 6/6 | -0.4829 | 2.4117 (base 2.6576) |
| `plus_static` | 0.8693 ± 0.1896 | 0.9260 | +6.91% | 6/6 | -0.4462 | 2.4644 (base 2.6576) |
| `plus_events` | 0.8698 ± 0.1698 | 0.9260 | +6.44% | 6/6 | -0.4129 | 2.4656 (base 2.6576) |
| `drop_holiday` | 0.8570 ± 0.1876 | 0.9260 | +8.25% | 6/6 | -0.4252 | 2.4034 (base 2.6576) |
| `drop_station` | 0.8642 ± 0.1886 | 0.9260 | +7.46% | 6/6 | -0.4407 | 2.4208 (base 2.6576) |

The six test windows: 2026-02-11–2026-02-25, 2026-03-25–2026-04-08, 2026-05-06–2026-05-20, 2026-06-17–2026-07-01, 2026-07-29–2026-08-12, 2026-09-09–2026-09-23.

On the same folds and features, the Poisson decision booster's mean MAE was 0.8448 ± 0.1651 against baseline 0.9260 (+9.09%), compared with L1 0.8654 (+7.54%).

Per-fold MAE (departures):
| Variant | F1 Feb | F2 Mar | F3 May | F4 Jun | F5 Jul | F6 Sep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_poisson` | 0.5058 | 0.7035 | 0.9204 | 0.9998 | 0.9833 | 1.0797 |
| `hour_shrinkage` | 0.4999 | 0.7014 | 0.9176 | 0.9986 | 0.9813 | 1.0804 |
| `busy_shrinkage` | 0.4902 | 0.7023 | 0.9201 | 0.9998 | 0.9805 | 1.0773 |
| `plus_static` | 0.5339 | 0.7016 | 0.9188 | 1.0045 | 0.9868 | 1.0705 |
| `plus_events` | 0.5790 | 0.7055 | 0.9258 | 1.0154 | 0.9465 | 1.0464 |
| `drop_holiday` | 0.5134 | 0.7055 | 0.9209 | 1.0072 | 0.9527 | 1.0422 |
| `drop_station` | 0.5245 | 0.7094 | 0.9171 | 1.0188 | 0.9524 | 1.0629 |

Follow-up variants isolating the holiday group and tuning on the same 6 folds:

| Variant | Mean MAE ± std | Improvement | Wins | Mean bias | Busy50 MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| `no_holiday_base` | 0.8627 ± 0.1973 | +7.80% | 6/6 | -0.4307 | 2.4190 |
| `no_holiday_tuned` | 0.8410 ± 0.1905 | +10.10% | 6/6 | -0.4076 | 2.3299 |

`no_holiday_base` Poisson decision MAE was 0.8475 ± 0.1609 (+8.69%).

`no_holiday_tuned` (no holiday group, busy-quantile shrinkage, 63 leaves, min child 80, colsample 0.8) was the best L1 configuration on this screen at **0.8410 (+10.10%)**, beating the untuned base and even the base Poisson model; all 6 folds improved. The global Poisson base remains the best untuned decision model (0.8448, +9.09%).

## 4. Warning-quality results (v5, November snapshots)

`warning-eval` on the deployed `v5` model over November snapshots
(4 Nov 10:30 → 30 Nov 23:30 UTC, 1,269 windows, 10-minute outcome sampling;
**2,631,234 station-windows**):

| Metric | Value |
| --- | ---: |
| Event rate any / empty / full | 14.94% / 6.91% / 8.05% |
| New event rate any / empty / full | 4.06% / 1.86% / 2.21% |
| Already empty / full at issue | 5.57% / 6.42% |
| Flagged rate (warning or critical) | 60.08% |
| Critical rate | 11.09% |
| Flag any precision / recall / F1 | 0.246 / 0.987 / 0.393 |
| Critical precision / recall / F1 | 0.827 / 0.614 / 0.705 |
| Empty precision / recall / F1 | 0.114 / 0.993 / 0.205 |
| Full precision / recall / F1 | 0.131 / 0.982 / 0.232 |
| Mean p_empty vs observed empty rate | 0.0117 vs 0.0691 |
| Mean p_full vs observed full rate | 0.0167 vs 0.0805 |
| Mean risk_score | 0.0645 |

Top-K per-window precision (lift over base event rate):
- priority score vs any event: P@10 0.752 (lift 5.03), P@50 0.750
- priority score vs **new** events: P@10 0.106 (lift 2.61)
- p_empty vs empty: P@10 0.700 (lift 10.13)
- p_full vs full: P@10 0.782 (lift 9.72)
- naive current imbalance vs any event: P@10 0.914 (lift 6.12)

Interpretation: `v5` flags 60% of station-windows, giving very high recall
(98.7%) but low precision (24.6%) for any
failure; the critical flag is much better (82.7%
precision, 61.4% recall). Probabilities are badly
calibrated low: mean p_empty 0.0117 against a 6.9%
observed empty rate, and p_full 0.0167 against
8.0% — direct evidence for the median/Poisson-mean mismatch.
Ranking has real lift (p_empty/p_full ~9–10×), but the naive current-imbalance
baseline has higher precision on persistent failures; distinguishing *new*
failures (4.1% of rows) is harder (top-K priority lift 2.6×). `sample_minutes=10`
is a documented sampling limitation (brief failures between samples are missed).

## 5. Cold-start / withheld-station results

`cold-start-eval`: 2 folds, 30-minute departures, 30 trees, 25% station screening
sample, 80 held-out stations per fold (never seen in train/validation, mapped to
the unknown station code; area context kept for held-out stations):

| Variant | Fold 1 MAE (Feb) | Fold 2 MAE (Nov) | Mean MAE | Constant-median baseline |
| --- | ---: | ---: | ---: | ---: |
| `calendar_only` | 0.3647 | 1.0429 | 0.7038 | 0.7038 |
| `base_station` | 0.3722 | 1.0453 | 0.7087 | 0.7038 |
| `plus_static` | 0.3740 | 1.0473 | 0.7106 | 0.7038 |

On this screen the static area/context features did **not** improve withheld
stations; they were slightly worse than the constant/global median baseline.
The result is honest evidence against adding them to the model now; they remain
available as optional groups for future retests with more data or better
cold-start wiring (in production, truly new live station IDs are not yet mapped
to static context).

## 6. Interpretation and next steps

- Rolling-origin replaces the single 14-day test as the decision metric for
  future changes; the new harness supports full-sample runs and configurable
  variants.
- The live-state correction is now honestly gated on November; 3 of 4 flows
  pass narrowly. Treat 30-min arrivals' +0.39% as marginal and verify against
  December snapshots/archive before enabling in production.
- Poisson decision models are wired into serving when present; the L1 models
  remain the MAE reference. `v6` should be trained with the winning feature
  group, Poisson objective and validated shrinkage once the full-sample rolling
  run is repeated on the training machine.
- Warning evaluation needs reported precision/recall vs baseline and
  calibration, not only MAE; probabilities are currently low on November
  snapshots (see results).
- New static features and events are optional groups; they did not win on the
  rolling screen and area features did not help withheld stations in the
  cold-start screen, so keep them off in the next deployed model.
- Remaining limitations: events cover sports only; area rings use tract
  centroids (documented approximation); warning event sampling uses 10-minute
  snapshots; the large full-sample rolling run and 1200-tree `v6` retrain were
  not completed locally in this session; no changes were pushed to `main` or
  deployed to the VPS.
