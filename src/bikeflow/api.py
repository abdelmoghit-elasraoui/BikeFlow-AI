"""Sprint 1 API: current stations, forecasts, ranked queue, health/freshness.

Predictions are persisted before their target interval with the model version
and the raw snapshot poll id that supplied live state. Local-only, read-only
against the collector database.

Each request opens its own SQLite connection: the collector writes every minute
and sharing one connection across FastAPI's worker threads caused read hangs.
"""

import gzip
import json
import logging
import os
import threading
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi import Path as ApiPath
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .auth import AuthManager, RateLimiter
from .failure import load_failure_bundle, predict_failure_frame, recent_serving_frame
from .features import build as build_feature_groups
from .gbfs import utc_now
from .live import CORRECTION_FEATURES, serving_features
from .model import calibration_weight, feature_columns, poisson_predict
from .scoring import classify_stations, score_stations
from .store import Store
from .tiles import TileError, TileProxy
from .weather import load_live

_state_lock = threading.Lock()
SNAPSHOT_CACHE_SECONDS = 30
LOGGER = logging.getLogger("bikeflow.api")
STATION_ID_PATTERN = r"^[A-Za-z0-9_.:-]+$"
POLL_ID_PATTERN = r"^[A-Za-z0-9_.:-]+$"


class TokenRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.@-]+$")
    password: str = Field(min_length=1, max_length=256)


def _eligible(row):
    return (
        all(row.get(k) for k in ("is_installed", "is_renting", "is_returning"))
        and (row.get("num_bikes_available", 0) + row.get("num_docks_available", 0)) > 0
    )


def assess_stations(states_list, departures, arrivals):
    """Stochastic risk and recommendations for a batch of stations.

    ``states_list`` holds the snapshot rows (bikes, docks, capacity); the
    forecast arrays are the model's expected flows for the target window.
    """
    bikes = [int(state.get("num_bikes_available", 0) or 0) for state in states_list]
    docks = [int(state.get("num_docks_available", 0) or 0) for state in states_list]
    capacities = [int(state.get("capacity", 0) or 0) for state in states_list]
    scored = score_stations(bikes, docks, capacities, departures, arrivals)
    recommendations, states = classify_stations(
        bikes,
        docks,
        capacities,
        scored["risk_score"],
        scored["suggested_bikes"],
        scored["imbalance_ratio"],
    )
    assessments = []
    for index, (recommendation, state_name) in enumerate(zip(recommendations, states)):
        state = states_list[index] if index < len(states_list) else {}
        flags_reported = any(key in state for key in ("is_installed", "is_renting", "is_returning"))
        station_eligible = (
            all(state.get(key) for key in ("is_installed", "is_renting", "is_returning"))
            and (bikes[index] + docks[index]) > 0
            if flags_reported
            else True
        )
        if not station_eligible:
            # Closed / non-renting / non-returning stations are never given an
            # actionable recommendation, even if stale counts remain non-zero.
            recommendation = "unavailable"
            state_name = "unavailable"
        suggested = int(scored["suggested_bikes"][index])
        imbalance = float(scored["imbalance_ratio"][index])
        if recommendation in ("inspect", "unavailable"):
            suggested = 0
            imbalance = 0.0
        risk = max(0.0, float(scored["risk_score"][index]))
        assessments.append(
            {
                "bikes": bikes[index],
                "docks": docks[index],
                "capacity": capacities[index],
                "risk_score": risk,
                "p_empty": float(scored["p_empty"][index]),
                "p_full": float(scored["p_full"][index]),
                "expected_bikes_shortfall": max(
                    0.0, float(scored["expected_bikes_shortfall"][index])
                ),
                "expected_docks_shortfall": max(
                    0.0, float(scored["expected_docks_shortfall"][index])
                ),
                "target_bikes": int(scored["target_bikes"][index]),
                "suggested_bikes": suggested,
                "imbalance_ratio": imbalance,
                "priority_score": risk + imbalance,
                "recommendation": recommendation,
                "state": state_name,
            }
        )
    return assessments


def _raw_path(data_dir, raw_path):
    """Raw snapshots are gzip files: relative to the data dir or absolute."""
    path = Path(str(raw_path).replace("\\", "/"))
    return path if path.is_absolute() else Path(data_dir) / path


def _read_poll(data_dir, poll):
    """Station state from one raw poll, with capacity, coordinates and name."""
    try:
        with gzip.open(_raw_path(data_dir, poll["raw_path"]), "rt", encoding="utf-8") as stream:
            bundle = json.load(stream)
    except (FileNotFoundError, OSError, EOFError, ValueError):
        return None, None
    try:
        rows = bundle["station_status"]["payload"]["data"]["stations"]
    except (KeyError, TypeError):
        return None, None
    if not isinstance(rows, list):
        return None, None
    information = {
        row["station_id"]: row
        for row in bundle.get("station_information", {})
        .get("payload", {})
        .get("data", {})
        .get("stations", [])
    }
    states = {row["station_id"]: row for row in rows}
    for station_id, state in states.items():
        info = information.get(station_id, {})
        state["capacity"] = int(info.get("capacity") or 0)
        state["latitude"] = info.get("lat")
        state["longitude"] = info.get("lon")
        state["name"] = info.get("name")
        state["station_type"] = info.get("station_type")
        state["num_ebikes_available"] = int(state.get("num_ebikes_available") or 0)
        state["num_bikes_disabled"] = int(state.get("num_bikes_disabled") or 0)
        state["num_docks_disabled"] = int(state.get("num_docks_disabled") or 0)
        state["eightd_has_available_keys"] = bool(state.get("eightd_has_available_keys"))
    return {"poll_id": poll["id"], "retrieved_at": poll["retrieved_at"]}, states


def _read_latest(store, data_dir):
    poll = store.latest_poll()
    if not poll:
        return None, None
    return _read_poll(data_dir, poll)


def latest_snapshot(store, data_dir, cache=None):
    """Read the newest snapshot, cached for a short window to skip re-parsing."""
    if cache is None:
        return _read_latest(store, data_dir)
    with _state_lock:
        if cache.get("snapshot") and time.time() - cache.get("at", 0) < SNAPSHOT_CACHE_SECONDS:
            return cache["snapshot"], cache["stations"]
    snapshot, stations = _read_latest(store, data_dir)
    if snapshot:
        with _state_lock:
            cache.update(snapshot=snapshot, stations=stations, at=time.time())
    return snapshot, stations


def load_models(models_dir):
    """Load the four boosters; a missing or corrupt file is a fallback, not a crash.

    The per-key offset table alone is the historical baseline, so serving can
    fall back to it and label the response as a fallback model.
    """
    models = {}
    for horizon in (30, 60):
        for flow in ("departures", "arrivals"):
            path = Path(models_dir) / f"{horizon}min_{flow}.txt"
            if not path.exists():
                models[(horizon, flow)] = None
                continue
            try:
                models[(horizon, flow)] = lgb.Booster(model_file=str(path))
            except Exception as error:  # corrupt/incompatible artifact -> baseline fallback
                LOGGER.warning("Could not load %s: %s", path, error)
                models[(horizon, flow)] = None
    return models


def create_app(
    models_dir,
    data_dir,
    store_url=None,
    dashboard_dir=None,
    auth=None,
    rate_limit_per_minute=None,
    auth_rate_limit_per_minute=None,
):
    models_dir = Path(models_dir)
    data_dir = Path(data_dir)
    store = Store.from_data_dir(data_dir, store_url)
    # Retention runs at startup; the daily timer is the production schedule.
    store.prune_predictions()
    auth_manager = auth if auth is not None else AuthManager.from_env()
    app = FastAPI(title="BikeFlow AI", version="0.1.0")
    api_limit = int(
        rate_limit_per_minute
        if rate_limit_per_minute is not None
        else os.getenv("BIKEFLOW_RATE_LIMIT_PER_MINUTE", "120")
    )
    login_limit = int(
        auth_rate_limit_per_minute
        if auth_rate_limit_per_minute is not None
        else os.getenv("BIKEFLOW_AUTH_RATE_LIMIT_PER_MINUTE", "10")
    )
    limiter = RateLimiter(api_limit)
    login_limiter = RateLimiter(login_limit)
    tile_limiter = RateLimiter(max(api_limit * 5, 300))
    tile_proxy = TileProxy(data_dir / "tile_cache")
    operator_dependency = auth_manager.require_operator
    admin_dependency = auth_manager.require_admin
    models = load_models(models_dir)
    metadata = json.loads((models_dir / "metadata.json").read_text())
    try:
        failure_bundle = load_failure_bundle(models_dir)
    except Exception as error:
        LOGGER.warning("Could not load failure model bundle: %s", error)
        failure_bundle = None
    station_codes = metadata.get("station_codes", {})
    model_features = metadata.get("feature_columns") or feature_columns()
    calibration = metadata.get("calibration", {})
    feature_groups = metadata.get("feature_groups") or (
        ["calendar", "weather"] if metadata.get("weather") else ["calendar"]
    )
    station_context = metadata.get("station_context")
    context_frame = None
    if station_context:
        station_columns = metadata.get("station_columns") or [
            "latitude",
            "longitude",
            "neighbours_500m",
        ]
        context_frame = pd.DataFrame(
            [(int(code), *values) for code, values in station_context.items()],
            columns=["station_code", *station_columns],
        )
        for name in station_columns:
            if name not in ("neighbours_500m",):
                context_frame[name] = pd.to_numeric(context_frame[name], errors="coerce")
    events_frame = None
    if "events" in feature_groups:
        from .features import load_events

        event_source = (metadata.get("events") or {}).get("source")
        event_path = None
        for candidate in (
            event_source,
            data_dir / "events" / "nyc_events.csv",
            data_dir / "events.csv",
        ):
            if candidate and Path(candidate).exists():
                event_path = candidate
                break
        events_frame = load_events(event_path)
    # The unknown code is the first index past the trained categories, not the
    # size of the served mapping: station_codes also carries live-id bridges.
    unknown_code = metadata.get("unknown_station_code", max(station_codes.values(), default=-1) + 1)
    base_tables = {}
    # Every unseen station maps to unknown_code, so the table has to cover at
    # least that station's block: (code + 1) * 7 weekdays * 48 slots. Tables
    # written before this bound existed were sized by max(station_code) and
    # raised IndexError on the unknown category, so pad instead of trusting it.
    needed = (int(unknown_code) + 1) * 336

    def load_table(path):
        if not path.exists():
            return None
        table = np.load(path)
        if table.size < needed:
            table = np.pad(table, (0, needed - table.size), constant_values=float(table.mean()))
        return table

    for horizon in (30, 60):
        for flow in ("departures", "arrivals"):
            table = load_table(models_dir / f"{horizon}min_{flow}_base.npy")
            if table is not None:
                base_tables[(horizon, flow)] = table
    decision_models = {}
    decision_tables = {}
    decision_calibrations = {}
    decision_meta = metadata.get("decision_model") or {}
    if decision_meta.get("objective") == "poisson":
        for horizon in (30, 60):
            for flow in ("departures", "arrivals"):
                entry = decision_meta.get("models", {}).get(f"{horizon}min", {}).get(flow)
                if not entry:
                    continue
                model_path = models_dir / entry["model_file"]
                table = load_table(models_dir / entry["base_file"])
                if model_path.exists() and table is not None:
                    try:
                        decision_models[(horizon, flow)] = lgb.Booster(model_file=str(model_path))
                        decision_tables[(horizon, flow)] = table
                        cal_entry = entry.get("calibration")
                        decision_calibrations[(horizon, flow)] = (
                            float(cal_entry.get("scale", 1.0))
                            if isinstance(cal_entry, dict)
                            else 1.0
                        )
                    except Exception as error:
                        LOGGER.warning("Could not load decision model %s: %s", model_path, error)
    # The live-state correction is additive on top of the calendar forecast and
    # is only loaded when it beat that forecast on its own held-out overlap.
    live_models = {}
    live_metrics_path = models_dir / "live_metrics.json"
    if live_metrics_path.exists():
        live_metrics = json.loads(live_metrics_path.read_text())
        for horizon in (30, 60):
            for flow in ("departures", "arrivals"):
                entry = live_metrics.get(f"{horizon}min", {}).get(flow)
                if not entry or not entry.get("validation", {}).get("enabled"):
                    continue
                path = models_dir / entry["model_file"]
                if path.exists():
                    try:
                        live_models[(horizon, flow)] = {
                            "booster": lgb.Booster(model_file=str(path)),
                            "features": entry.get("features", CORRECTION_FEATURES),
                        }
                    except Exception as error:
                        LOGGER.warning("Could not load live correction %s: %s", path, error)
    app.state.models = models
    app.state.decision_models = decision_models
    app.state.decision_tables = decision_tables
    app.state.decision_calibrations = decision_calibrations
    app.state.base_tables = base_tables
    app.state.live_models = live_models
    app.state.failure_bundle = failure_bundle
    app.state.auth = auth_manager
    app.state.tile_proxy = tile_proxy
    app.state.rate_limit_per_minute = api_limit
    cache = {}
    raw_cache = {}
    history_cache = {}
    failure_cache = {}
    failure_cache_lock = threading.Lock()

    def failure_predictions_for(snapshot, horizon, weather=None):
        if failure_bundle is None:
            return None
        key = snapshot.get("poll_id")
        with failure_cache_lock:
            if key in failure_cache:
                cached = failure_cache[key]
                return cached["by_horizon"].get(int(horizon)) if cached else None
        try:
            frame, _, _ = recent_serving_frame(
                data_dir, metadata, end_time=snapshot["retrieved_at"], weather=weather
            )
            by_horizon = {}
            codes = frame["station_code"].to_numpy()
            for candidate in failure_bundle["metadata"].get("horizons", [30, 60]):
                raw_predictions = predict_failure_frame(frame, failure_bundle, int(candidate))
                by_code = {}
                for position, code in enumerate(codes):
                    by_code[int(code)] = {
                        name: float(values[position]) for name, values in raw_predictions.items()
                    }
                by_horizon[int(candidate)] = {"by_code": by_code}
            output = {"by_horizon": by_horizon}
        except Exception as error:
            LOGGER.warning("Failure model inference failed: %s", error)
            output = None
        with failure_cache_lock:
            if len(failure_cache) > 16:
                failure_cache.pop(next(iter(failure_cache)))
            failure_cache[key] = output
        return output["by_horizon"].get(int(horizon)) if output else None

    def cached_states(poll):
        """Station state for a poll file, cached for replay and history reads."""
        entry = raw_cache.get(poll["id"])
        if entry and time.time() - entry[0] < 300:
            return entry[1]
        _, states = _read_poll(data_dir, poll)
        if len(raw_cache) > 240:
            raw_cache.pop(next(iter(raw_cache)))
        raw_cache[poll["id"]] = (time.time(), states)
        return states

    def score_batch(station_ids, horizon, snapshot, stations, log=True):
        """Batch-predict and persist. Returns one dict per station id."""
        now = pd.Timestamp.now(tz="UTC")
        # Next full window boundary: 11:02 -> 11:30 for 30 min, 12:00 for 60 min.
        target = now.ceil(f"{horizon}min")
        frame = pd.DataFrame(
            {
                "station_id": station_ids,
                "window_start_utc": [target] * len(station_ids),
            }
        )
        frame["station_code"] = [station_codes.get(s, unknown_code) for s in station_ids]
        weather = None
        if "weather" in feature_groups:
            # The archived forecast, read at request time: no external call on
            # the serving path. Missing/corrupt hours become NaN and LightGBM
            # handles them; a missing archive must not turn into an HTTP 500.
            try:
                weather = load_live(data_dir / "weather")
            except Exception as error:
                LOGGER.warning("Could not read live weather archive: %s", error)
                weather = None
            if weather is None:
                weather = pd.DataFrame(
                    {"weather_hour": pd.DatetimeIndex([], tz="UTC", name="weather_hour")}
                )
        frame = build_feature_groups(
            frame,
            feature_groups,
            weather=weather,
            context=context_frame,
            events=events_frame,
        )
        forecast_predictions = {}
        scoring_predictions = {}
        used_fallback = False
        slot = (
            frame.minute_slot.to_numpy(np.int64) // 30
            if horizon == 30
            else frame.hour.to_numpy(np.int64)
        )
        key = (
            frame.station_code.to_numpy(np.int64) * 336
            + frame.weekday.to_numpy(np.int64) * 48
            + slot
        )
        for flow in ("departures", "arrivals"):
            booster = models[(horizon, flow)]
            table = base_tables.get((horizon, flow))
            decision = decision_models.get((horizon, flow))
            # 1. Point forecast (L1 median, or baseline fallback): this is what
            #    the dashboard displays and what forecast MAE evaluates.
            try:
                if booster is None:
                    if table is None:
                        raise HTTPException(503, f"No {flow} model or baseline table available")
                    forecast_raw = table[key].astype(np.float64)
                    used_fallback = True
                else:
                    # Shrinkage is fitted on validation; 1.0 reproduces the raw model.
                    cal_entry = calibration.get(f"{horizon}min", {}).get(flow, 1.0)
                    weight = calibration_weight(
                        cal_entry,
                        hours=frame.hour.to_numpy(np.int64) if frame is not None else None,
                        base=table[key] if table is not None else None,
                    )
                    correction = booster.predict(frame[model_features])
                    if table is not None:
                        # The booster predicts the correction around the per-key
                        # offset, so the level has to be added back here.
                        forecast_raw = table[key] + weight * correction
                    else:
                        forecast_raw = weight * correction
                forecast_raw = np.asarray(forecast_raw, dtype=np.float64)
                if forecast_raw.shape != (len(station_ids),) or not np.all(
                    np.isfinite(forecast_raw)
                ):
                    raise ValueError("non-finite or mis-shaped forecast")
            except HTTPException:
                raise
            except Exception as error:
                # Inference failure must not turn the dashboard into a 500.
                # The historical offset table is the documented baseline fallback.
                if table is None:
                    raise HTTPException(
                        503, f"Forecast inference failed for {flow} and no baseline table exists"
                    ) from error
                baseline = np.asarray(table[key], dtype=np.float64)
                if not np.all(np.isfinite(baseline)):
                    raise HTTPException(503, f"Baseline table invalid for {flow}") from error
                LOGGER.warning("Forecast fallback (%s %s): %s", horizon, flow, error)
                forecast_raw = baseline
                used_fallback = True

            # 2. Calibrated Poisson mean rate for the risk/decision layer only.
            if decision is not None:
                try:
                    decision_raw = poisson_predict(
                        decision,
                        frame,
                        model_features,
                        decision_tables[(horizon, flow)][key],
                        scale=decision_calibrations.get((horizon, flow), 1.0),
                    )
                    decision_raw = np.asarray(decision_raw, dtype=np.float64)
                    if decision_raw.shape != (len(station_ids),) or not np.all(
                        np.isfinite(decision_raw)
                    ):
                        raise ValueError("non-finite or mis-shaped decision forecast")
                except Exception as error:
                    LOGGER.warning("Decision model fallback (%s %s): %s", horizon, flow, error)
                    decision_raw = forecast_raw.copy()
                    used_fallback = True
            else:
                decision_raw = forecast_raw.copy()

            correction_model = live_models.get((horizon, flow))
            if correction_model is not None:
                # The live correction was trained on L1 point-forecast residuals;
                # apply it to the displayed forecast only. The calibrated Poisson
                # decision rates stay on their own validation-calibrated scale.
                serving_features(frame, stations)
                live_features = correction_model["features"]
                frame["calendar"] = forecast_raw
                forecast_raw = forecast_raw + correction_model["booster"].predict(
                    frame[live_features]
                )
            forecast_predictions[flow] = forecast_raw
            scoring_predictions[flow] = decision_raw
        issued = utc_now()
        rows = []
        results = []
        stale = (
            pd.Timestamp.now(tz="UTC") - pd.Timestamp(snapshot["retrieved_at"])
        ).total_seconds() > 600
        # Trips cannot be negative; regression can emit small negatives.
        dep_values = [max(0.0, float(value)) for value in forecast_predictions["departures"]]
        arr_values = [max(0.0, float(value)) for value in forecast_predictions["arrivals"]]
        scoring_dep = [max(0.0, float(value)) for value in scoring_predictions["departures"]]
        scoring_arr = [max(0.0, float(value)) for value in scoring_predictions["arrivals"]]
        states_list = [stations.get(station_id, {}) for station_id in station_ids]
        assessments = assess_stations(states_list, scoring_dep, scoring_arr)
        failure_map = failure_predictions_for(snapshot, horizon, weather=weather)
        for station_id, dep, arr, scoring_d, scoring_a, state, assessment in zip(
            station_ids,
            dep_values,
            arr_values,
            scoring_dep,
            scoring_arr,
            states_list,
            assessments,
        ):
            bikes = assessment["bikes"]
            docks = assessment["docks"]
            capacity = assessment["capacity"] or (bikes + docks)
            expected_bikes = max(0.0, bikes + arr - dep)
            expected_docks = max(0.0, docks + dep - arr)
            recommendation = assessment["recommendation"]
            risk = assessment["risk_score"]
            already_empty = bikes == 0
            already_full = docks == 0
            working = bikes > 0 and docks > 0 and assessment["state"] != "unavailable"
            if not working:
                queue_bucket = "already_failed"
                p_new_empty = p_new_full = p_new_any = outage = None
                failure_priority = round(risk + assessment["imbalance_ratio"], 4)
                failure_fallback = failure_bundle is None
            else:
                queue_bucket = "about_to_fail"
                code = station_codes.get(station_id)
                entry = (
                    failure_map["by_code"].get(int(code))
                    if failure_map is not None and code is not None
                    else None
                )
                if entry is not None:
                    p_new_empty = entry.get("new_empty")
                    p_new_full = entry.get("new_full")
                    p_new_any = entry.get("new_any")
                    outage = entry.get("outage_minutes_4h")
                    failure_priority = float(p_new_any or 0.0)
                    failure_fallback = False
                else:
                    p_new_empty = p_new_full = p_new_any = outage = None
                    min_ratio = min(
                        bikes / capacity if capacity else 0.0,
                        docks / capacity if capacity else 0.0,
                    )
                    failure_priority = round(1.0 - min_ratio, 4)
                    failure_fallback = True
            rows.append(
                (
                    issued,
                    target.isoformat(),
                    horizon,
                    station_id,
                    metadata["version"],
                    snapshot["poll_id"],
                    dep,
                    arr,
                    risk,
                    recommendation,
                    expected_bikes,
                    expected_docks,
                    assessment["state"],
                    p_new_empty,
                    p_new_full,
                    p_new_any,
                    failure_priority,
                    outage,
                )
            )
            results.append(
                {
                    "station_id": station_id,
                    "horizon_min": horizon,
                    "issued_at": issued,
                    "target_window_utc": target.isoformat(),
                    "model_version": metadata["version"],
                    "snapshot_poll_id": snapshot["poll_id"],
                    "snapshot_retrieved_at": snapshot["retrieved_at"],
                    "snapshot_stale": stale,
                    "forecast_departures": dep,
                    "forecast_arrivals": arr,
                    "decision_departures": round(scoring_d, 4),
                    "decision_arrivals": round(scoring_a, 4),
                    "current_bikes": bikes,
                    "current_docks": docks,
                    "capacity": assessment["capacity"],
                    "current_ebikes": int(state.get("num_ebikes_available", 0) or 0),
                    "expected_bikes_after": round(expected_bikes, 2),
                    "expected_docks_after": round(expected_docks, 2),
                    "risk_score": round(risk, 4),
                    "p_empty": round(assessment["p_empty"], 4),
                    "p_full": round(assessment["p_full"], 4),
                    "expected_bikes_shortfall": round(assessment["expected_bikes_shortfall"], 4),
                    "expected_docks_shortfall": round(assessment["expected_docks_shortfall"], 4),
                    "target_bikes": assessment["target_bikes"],
                    "suggested_bikes": assessment["suggested_bikes"],
                    "imbalance_ratio": round(assessment["imbalance_ratio"], 4),
                    "priority_score": round(assessment["priority_score"], 4),
                    "recommendation": recommendation,
                    "state": assessment["state"],
                    "queue_bucket": queue_bucket,
                    "already_failed": queue_bucket == "already_failed",
                    "already_empty": bool(already_empty),
                    "already_full": bool(already_full),
                    "p_new_empty": round(p_new_empty, 4) if p_new_empty is not None else None,
                    "p_new_full": round(p_new_full, 4) if p_new_full is not None else None,
                    "p_new_any": round(p_new_any, 4) if p_new_any is not None else None,
                    "failure_priority": round(failure_priority, 4),
                    "expected_outage_minutes_4h": round(outage, 1) if outage is not None else None,
                    "failure_model_fallback": failure_fallback,
                    "model_fallback": used_fallback,
                    "name": state.get("name"),
                    "latitude": state.get("latitude"),
                    "longitude": state.get("longitude"),
                }
            )
        if log:
            with _state_lock:
                store.record_predictions(rows)
        return results

    def issue_forecast(station_id, horizon):
        snapshot, stations = latest_snapshot(store, data_dir, cache)
        if snapshot is None:
            raise HTTPException(503, "No collected snapshots available")
        if station_id not in stations:
            raise HTTPException(404, "Unknown station id. Get valid ids from /stations.")
        return score_batch([station_id], horizon, snapshot, stations)[0]

    @app.post("/auth/token")
    def login(request: TokenRequest):
        if not auth_manager.enabled:
            raise HTTPException(503, "Authentication is disabled in this environment")
        user = auth_manager.authenticate(request.username, request.password)
        if user is None:
            raise HTTPException(
                status_code=401,
                detail="Invalid username or password",
                headers={"WWW-Authenticate": "Bearer"},
            )
        token = auth_manager.issue_token(user)
        return {
            "access_token": token,
            "token_type": "bearer",
            "expires_in": auth_manager.ttl_seconds,
            "role": user.role,
            "username": user.username,
        }

    @app.get("/auth/me")
    def me(user: dict = Depends(operator_dependency)):
        return {"username": user["sub"], "role": user["role"]}

    @app.get("/admin/summary", dependencies=[Depends(admin_dependency)])
    def admin_summary():
        snapshot, rows = latest_snapshot(store, data_dir, cache)
        return {
            "model_version": metadata.get("version"),
            "feature_groups": list(feature_groups),
            "storage": store.backend,
            "counts": {
                "polls": store.count_polls(),
                "errors": store.count_errors(),
                "predictions": store.count_predictions(),
                "evaluations": store.count_evaluations(),
            },
            "latest_poll": snapshot["poll_id"] if snapshot else None,
            "stations_in_latest": len(rows) if rows else 0,
            "models_loaded": {
                f"{h}min_{flow}": models.get((h, flow)) is not None
                for h in (30, 60)
                for flow in ("departures", "arrivals")
            },
            "decision_models_loaded": sorted(f"{h}min_{flow}" for (h, flow) in decision_models),
            "failure_model_loaded": failure_bundle is not None,
            "live_correction_enabled": sorted(f"{h}min_{flow}" for (h, flow) in live_models),
            "auth_enabled": bool(auth_manager.enabled),
            "rate_limit_per_minute": api_limit,
            "auth_rate_limit_per_minute": login_limit,
        }

    @app.get("/tiles/{z}/{x}/{y}.png", include_in_schema=False)
    def map_tile(
        z: int = ApiPath(..., ge=0, le=19),
        x: int = ApiPath(..., ge=0),
        y: int = ApiPath(..., ge=0),
    ):
        try:
            data = tile_proxy.get(z, x, y)
        except ValueError as error:
            raise HTTPException(404, str(error)) from error
        except TileError as error:
            LOGGER.warning("Map tile upstream failed: %s", error)
            raise HTTPException(502, "Map tile upstream unavailable") from error
        return Response(
            content=data,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=86400, immutable"},
        )

    @app.get("/health")
    def health():
        snapshot, _ = latest_snapshot(store, data_dir, cache)
        return {
            "status": "ok" if snapshot else "degraded",
            "model_version": metadata["version"],
            "dataset_hash": metadata["dataset_hash"],
            "has_snapshot": snapshot is not None,
            "model_fallback": any(model is None for model in models.values()),
            "failure_model_loaded": failure_bundle is not None,
            "storage": store.backend,
            "auth_enabled": bool(auth_manager.enabled),
        }

    @app.get("/freshness")
    def freshness():
        snapshot, stations = latest_snapshot(store, data_dir, cache)
        if snapshot is None:
            raise HTTPException(503, "No snapshots")
        age = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(snapshot["retrieved_at"])).total_seconds()
        return {**snapshot, "age_seconds": age, "stations": len(stations), "stale": age > 600}

    @app.get("/stations", dependencies=[Depends(operator_dependency)])
    def stations(eligible_only: bool = True):
        snapshot, rows = latest_snapshot(store, data_dir, cache)
        if snapshot is None:
            raise HTTPException(503, "No snapshots")
        result = []
        for station_id, row in rows.items():
            if eligible_only and not (
                all(row.get(k) for k in ("is_installed", "is_renting", "is_returning"))
                and (row.get("num_bikes_available", 0) + row.get("num_docks_available", 0)) > 0
            ):
                continue
            result.append(
                {
                    "station_id": station_id,
                    "bikes": row.get("num_bikes_available"),
                    "docks": row.get("num_docks_available"),
                    "disabled": row.get("num_bikes_disabled", 0) + row.get("num_docks_disabled", 0),
                    "last_reported": row.get("last_reported"),
                    "name": row.get("name"),
                    "latitude": row.get("latitude"),
                    "longitude": row.get("longitude"),
                    "capacity": row.get("capacity"),
                }
            )
        return {"snapshot": snapshot, "count": len(result), "stations": result}

    @app.get("/forecasts/{station_id}", dependencies=[Depends(operator_dependency)])
    def forecast(
        station_id: str = ApiPath(..., min_length=1, max_length=128, pattern=STATION_ID_PATTERN),
        horizon: int = Query(30, ge=30, le=60),
    ):
        horizon = 30 if horizon < 45 else 60
        return issue_forecast(station_id, horizon)

    def eligible_ids(rows):
        return [station_id for station_id, row in rows.items() if _eligible(row)]

    def station_overview(station_id, row):
        return {
            "station_id": station_id,
            "name": row.get("name"),
            "latitude": row.get("latitude"),
            "longitude": row.get("longitude"),
            "capacity": row.get("capacity"),
            "bikes": row.get("num_bikes_available", 0),
            "docks": row.get("num_docks_available", 0),
            "disabled_bikes": row.get("num_bikes_disabled", 0),
            "disabled_docks": row.get("num_docks_disabled", 0),
            "is_renting": bool(row.get("is_renting")),
            "is_returning": bool(row.get("is_returning")),
            "last_reported": row.get("last_reported"),
        }

    @app.get("/queue", dependencies=[Depends(operator_dependency)])
    def queue(horizon: int = Query(30, ge=30, le=60), limit: int = Query(20, ge=1, le=100)):
        horizon = 30 if horizon < 45 else 60
        snapshot, rows = latest_snapshot(store, data_dir, cache)
        if snapshot is None:
            raise HTTPException(503, "No snapshots")
        candidates = eligible_ids(rows)
        if not candidates:
            raise HTTPException(503, "No eligible stations in latest snapshot")
        target = pd.Timestamp.now(tz="UTC").ceil(f"{horizon}min").isoformat()
        log = not store.window_logged(target, horizon, metadata["version"])
        scored = score_batch(candidates, horizon, snapshot, rows, log=log)
        already_failed = [item for item in scored if item["queue_bucket"] == "already_failed"]
        working = [item for item in scored if item["queue_bucket"] != "already_failed"]
        already_failed.sort(
            key=lambda item: (item["risk_score"], item["imbalance_ratio"]), reverse=True
        )
        if failure_bundle is not None:
            working.sort(
                key=lambda item: (
                    item.get("p_new_any") or 0.0,
                    item.get("expected_outage_minutes_4h") or 0.0,
                    item.get("risk_score") or 0.0,
                ),
                reverse=True,
            )
        else:
            working.sort(
                key=lambda item: (item["failure_priority"], item["risk_score"]), reverse=True
            )
        return {
            "snapshot": snapshot,
            "model_version": metadata["version"],
            "model_fallback": any(item["model_fallback"] for item in scored),
            "failure_model_loaded": failure_bundle is not None,
            "horizon_min": horizon,
            "queue": working[:limit],
            "already_failed": already_failed[:limit],
        }

    @app.get("/map", dependencies=[Depends(operator_dependency)])
    def map_view(horizon: int = Query(30, ge=30, le=60)):
        """Every eligible station with its forecast, state and queue fields."""
        horizon = 30 if horizon < 45 else 60
        snapshot, rows = latest_snapshot(store, data_dir, cache)
        if snapshot is None:
            raise HTTPException(503, "No snapshots")
        candidates = eligible_ids(rows)
        if not candidates:
            raise HTTPException(503, "No eligible stations in latest snapshot")
        target = pd.Timestamp.now(tz="UTC").ceil(f"{horizon}min").isoformat()
        log = not store.window_logged(target, horizon, metadata["version"])
        scored = score_batch(candidates, horizon, snapshot, rows, log=log)
        return {
            "snapshot": snapshot,
            "model_version": metadata["version"],
            "model_fallback": any(item["model_fallback"] for item in scored),
            "failure_model_loaded": failure_bundle is not None,
            "horizon_min": horizon,
            "stations": scored,
        }

    @app.get("/stations/{station_id}/history", dependencies=[Depends(operator_dependency)])
    def station_history(
        station_id: str = ApiPath(..., min_length=1, max_length=128, pattern=STATION_ID_PATTERN),
        minutes: int = Query(60, ge=1, le=360),
        poll_id: str | None = Query(None, min_length=1, max_length=100, pattern=POLL_ID_PATTERN),
    ):
        """Recent archived availability for one station, from the raw polls."""
        end_poll = store.poll_by_id(poll_id) if poll_id else store.latest_poll()
        if end_poll is None:
            raise HTTPException(404 if poll_id else 503, "Snapshot not available")
        cache_key = (station_id, end_poll["id"], minutes)
        entry = history_cache.get(cache_key)
        if entry and time.time() - entry[0] < 60:
            return entry[1]
        end = pd.Timestamp(end_poll["retrieved_at"])
        start_iso = (end - pd.Timedelta(minutes=minutes)).isoformat()
        points = []
        for poll in store.polls_between(start_iso, end_poll["retrieved_at"]):
            states = cached_states(poll)
            if not states or station_id not in states:
                continue
            state = states[station_id]
            points.append(
                {
                    "retrieved_at": poll["retrieved_at"],
                    "bikes": state.get("num_bikes_available"),
                    "docks": state.get("num_docks_available"),
                }
            )
        payload = {
            "station_id": station_id,
            "poll_id": end_poll["id"],
            "minutes": minutes,
            "points": points,
        }
        history_cache[cache_key] = (time.time(), payload)
        return payload

    @app.get("/stations/{station_id}", dependencies=[Depends(operator_dependency)])
    def station_detail(
        station_id: str = ApiPath(..., min_length=1, max_length=128, pattern=STATION_ID_PATTERN),
    ):
        snapshot, rows = latest_snapshot(store, data_dir, cache)
        if snapshot is None:
            raise HTTPException(503, "No snapshots")
        if station_id not in rows:
            raise HTTPException(404, "Unknown station id. Get valid ids from /stations.")
        forecasts = {
            str(horizon): score_batch([station_id], horizon, snapshot, rows)[0]
            for horizon in (30, 60)
        }
        return {
            "snapshot": snapshot,
            "model_version": metadata["version"],
            "model_fallback": any(item["model_fallback"] for item in forecasts.values()),
            "station": station_overview(station_id, rows[station_id]),
            "forecasts": forecasts,
        }

    @app.get("/replay", dependencies=[Depends(operator_dependency)])
    def replay_moments(limit: int = Query(50, ge=1, le=200)):
        """Archived moments that have a recorded prediction log."""
        return {"moments": store.replay_moments(limit)}

    @app.get("/replay/{poll_id}", dependencies=[Depends(operator_dependency)])
    def replay(
        poll_id: str = ApiPath(..., min_length=1, max_length=100, pattern=POLL_ID_PATTERN),
        horizon: int = Query(30, ge=30, le=60),
    ):
        """Recorded snapshot + recorded predictions, in the live /map shape.

        The stored flows are re-scored with the current stochastic model and
        the snapshot's station state, so replay shows the same risk fields as a
        live map.
        """
        horizon = 30 if horizon < 45 else 60
        poll = store.poll_by_id(poll_id)
        if poll is None:
            raise HTTPException(404, "Unknown poll id")
        states = cached_states(poll)
        if states is None:
            raise HTTPException(503, "Raw snapshot is not available for this poll")
        recorded = {row["station_id"]: row for row in store.predictions_for_poll(poll_id, horizon)}
        recorded_ids = [station_id for station_id in states if station_id in recorded]
        assessments = {}
        if recorded_ids:
            scored = assess_stations(
                [states[station_id] for station_id in recorded_ids],
                [float(recorded[station_id]["departures"]) for station_id in recorded_ids],
                [float(recorded[station_id]["arrivals"]) for station_id in recorded_ids],
            )
            assessments = dict(zip(recorded_ids, scored))
        stations_out = []
        for station_id, state in states.items():
            eligible = _eligible(state)
            if not eligible and station_id not in recorded:
                continue
            bikes = int(state.get("num_bikes_available", 0) or 0)
            docks = int(state.get("num_docks_available", 0) or 0)
            capacity = int(state.get("capacity", 0) or 0)
            row = {
                "station_id": station_id,
                "name": state.get("name"),
                "latitude": state.get("latitude"),
                "longitude": state.get("longitude"),
                "capacity": capacity,
                "current_bikes": bikes,
                "current_docks": docks,
                "expected_bikes_after": None,
                "expected_docks_after": None,
                "forecast_departures": None,
                "forecast_arrivals": None,
                "risk_score": None,
                "p_empty": None,
                "p_full": None,
                "expected_bikes_shortfall": None,
                "expected_docks_shortfall": None,
                "target_bikes": None,
                "imbalance_ratio": None,
                "priority_score": None,
                "recommendation": "unavailable" if not eligible else None,
                "suggested_bikes": 0,
                "state": "unavailable" if not eligible else "unknown",
            }
            prediction = recorded.get(station_id)
            assessment = assessments.get(station_id)
            if prediction and assessment:
                dep = float(prediction["departures"])
                arr = float(prediction["arrivals"])
                row.update(
                    {
                        "forecast_departures": dep,
                        "forecast_arrivals": arr,
                        "expected_bikes_after": round(max(0.0, bikes + arr - dep), 2),
                        "expected_docks_after": round(max(0.0, docks + dep - arr), 2),
                        "risk_score": round(assessment["risk_score"], 4),
                        "p_empty": round(assessment["p_empty"], 4),
                        "p_full": round(assessment["p_full"], 4),
                        "expected_bikes_shortfall": round(
                            assessment["expected_bikes_shortfall"], 4
                        ),
                        "expected_docks_shortfall": round(
                            assessment["expected_docks_shortfall"], 4
                        ),
                        "target_bikes": assessment["target_bikes"],
                        "suggested_bikes": assessment["suggested_bikes"],
                        "imbalance_ratio": round(assessment["imbalance_ratio"], 4),
                        "priority_score": round(assessment["priority_score"], 4),
                        "recommendation": assessment["recommendation"],
                        "state": assessment["state"],
                        "issued_at": prediction["issued_at"],
                        "target_window_utc": prediction["target_window_utc"],
                        "model_version": prediction["model_version"],
                        "model_fallback": False,
                    }
                )
            stations_out.append(row)
        first = recorded and next(iter(recorded.values()))
        return {
            "replay": True,
            "snapshot": {"poll_id": poll["id"], "retrieved_at": poll["retrieved_at"]},
            "model_version": first["model_version"] if first else metadata["version"],
            "model_fallback": False,
            "horizon_min": horizon,
            "issued_at": first["issued_at"] if first else None,
            "target_window_utc": first["target_window_utc"] if first else None,
            "stations": stations_out,
        }

    @app.get("/predictions", dependencies=[Depends(admin_dependency)])
    def predictions(limit: int = Query(20, ge=1, le=200)):
        rows = store.recent_predictions(limit)
        for row in rows:
            # The column predates the stochastic scorer; the value is the
            # expected blocked-trips risk.
            row["risk_score"] = row.pop("warning_score", None)
        return {"count": len(rows), "predictions": rows}

    dashboard = Path(
        dashboard_dir
        if dashboard_dir is not None
        else os.getenv("BIKEFLOW_DASHBOARD_DIR", "dashboard/dist")
    )
    if dashboard.is_dir():
        app.mount("/dashboard", StaticFiles(directory=str(dashboard), html=True), name="dashboard")

        @app.get("/", include_in_schema=False)
        def root():
            return RedirectResponse("/dashboard/")

    @app.middleware("http")
    async def dashboard_cache_headers(request, call_next):
        # index.html must never be cached: a stale copy points at an old hashed
        # bundle and the UI then shows old labels against new API fields.
        response = await call_next(request)
        if request.url.path in ("/", "/dashboard", "/dashboard/", "/dashboard/index.html"):
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
        return response

    @app.middleware("http")
    async def api_security_and_rate_limit(request, call_next):
        path = request.url.path
        is_asset = path.startswith("/dashboard") or path in (
            "/",
            "/docs",
            "/redoc",
            "/openapi.json",
            "/favicon.ico",
        )
        if path.startswith("/tiles/"):
            client = request.client.host if request.client else "unknown"
            allowed, remaining, retry_after = tile_limiter.allow(client)
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Tile rate limit exceeded. Retry later."},
                    headers={"Retry-After": str(retry_after)},
                )
        elif not is_asset:
            client = request.client.host if request.client else "unknown"
            bucket = login_limiter if path == "/auth/token" else limiter
            allowed, remaining, retry_after = bucket.allow(client)
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded. Retry later."},
                    headers={
                        "Retry-After": str(retry_after),
                        "X-RateLimit-Limit": str(bucket.limit),
                        "X-RateLimit-Remaining": "0",
                    },
                )
            request.state.rate_limit_headers = {
                "X-RateLimit-Limit": str(bucket.limit),
                "X-RateLimit-Remaining": str(remaining),
            }
        response = await call_next(request)
        headers = getattr(request.state, "rate_limit_headers", None)
        if headers:
            response.headers.update(headers)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Permissions-Policy", "geolocation=(), microphone=(), camera=()"
        )
        return response

    return app
