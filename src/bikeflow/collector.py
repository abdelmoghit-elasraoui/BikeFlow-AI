"""Raw gzip snapshots, SQLite observations, and explicit failure/coverage records."""

import gzip
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .gbfs import (
    discover,
    epoch,
    get_json,
    stations,
    utc_now,
    validate_information,
    validate_status,
)
from .store import Store


def collect_once(root, discovery_url, store=None):
    root = Path(root)
    store = store or Store.from_data_dir(root)
    directory = get_json(discovery_url)
    feeds = discover(directory)
    information = get_json(feeds["station_information"])
    status = get_json(feeds["station_status"])
    info_rows = stations(information)
    invalid_information = {row.get("station_id") for row in info_rows if validate_information(row)}
    metadata = {s["station_id"]: s for s in info_rows}
    rows = stations(status)
    payload = status["payload"]
    source_time = epoch(payload.get("last_updated"))
    now = datetime.now(timezone.utc)
    ttl = payload.get("ttl", 60)
    if isinstance(ttl, bool) or not isinstance(ttl, int) or ttl < 0:
        raise ValueError("Invalid feed TTL")
    stale_after = max(300, ttl * 3)
    fingerprint = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    poll_id = now.strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
    relpath = Path("raw/gbfs") / now.strftime("%Y/%m/%d") / f"{poll_id}.json.gz"
    target = root / relpath
    target.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "poll_id": poll_id,
        "discovery": directory,
        "station_information": information,
        "station_status": status,
    }
    # A failed database write still leaves original payloads for recovery.
    with gzip.open(target, "wt", encoding="utf-8") as stream:
        json.dump(bundle, stream, separators=(",", ":"))
    invalid = stale = 0
    eligible_count = 0
    for row in rows:
        issues = validate_status(row)
        if row["station_id"] not in metadata:
            issues.append("missing_metadata")
        elif row["station_id"] in invalid_information:
            issues.append("invalid_metadata")
        invalid += bool(issues)
        try:
            age = now.timestamp() - epoch(row.get("last_reported"))
            if age > stale_after:
                issues.append("stale_station")
                stale += 1
            elif age < -60:
                issues.append("future_station_timestamp")
        except (ValueError, TypeError):
            pass
        if now.timestamp() - source_time > stale_after:
            issues.append("stale_feed")
        elif source_time - now.timestamp() > 60:
            issues.append("future_feed_timestamp")
        active = all(row.get(k) for k in ("is_installed", "is_renting", "is_returning"))
        if active and not issues:
            eligible_count += 1
    previous = store.previous_status_hash()
    repeated = bool(previous and previous == fingerprint)
    store.insert_poll(
        {
            "id": poll_id,
            "retrieved_at": status["retrieved_at"],
            "source_updated": str(payload["last_updated"]),
            "status_hash": fingerprint,
            "repeated_source": int(repeated),
            "raw_path": str(relpath),
            "station_count": len(rows),
            "invalid_count": invalid,
            "stale_count": stale,
            "ttl": ttl,
            "eligible_count": eligible_count,
        }
    )
    return {
        "poll_id": poll_id,
        "stations": len(rows),
        "invalid": invalid,
        "stale": stale,
        "eligible": eligible_count,
        "repeated_source": repeated,
        "ttl": ttl,
        "raw_path": str(target),
    }


def collect(root, discovery_url, count=1, interval=60):
    store = Store.from_data_dir(root)
    failures = 0
    attempt = 0
    while count == 0 or attempt < count:
        started = time.monotonic()
        effective_interval = interval
        try:
            result = collect_once(root, discovery_url, store=store)
            effective_interval = max(interval, result["ttl"])
            print(json.dumps(result), flush=True)
        except Exception as exc:
            failures += 1
            message = f"{type(exc).__name__}: {exc}"
            store.insert_error(utc_now(), message)
            print(json.dumps({"error": message, "retrieved_at": utc_now()}), flush=True)
        attempt += 1
        if count == 0 or attempt < count:
            time.sleep(max(0, effective_interval - (time.monotonic() - started)))
    return failures


def coverage(root):
    store = Store.from_data_dir(root)
    polls = store.polls_for_coverage()
    errors = store.errors()
    times = [datetime.fromisoformat(p["retrieved_at"]) for p in polls]
    gaps = [(b - a).total_seconds() for a, b in zip(times, times[1:])]
    return {
        "polls": len(polls),
        "first_retrieval": polls[0]["retrieved_at"] if polls else None,
        "last_retrieval": polls[-1]["retrieved_at"] if polls else None,
        "repeated_source_polls": sum(p["repeated_source"] for p in polls),
        "max_gap_seconds": max(gaps, default=None),
        "gaps_over_10_minutes": sum(g > 600 for g in gaps),
        "invalid_observations": sum(p["invalid_count"] for p in polls),
        "stale_observations": sum(p["stale_count"] for p in polls),
        "errors": [[row["retrieved_at"], row["message"]] for row in errors],
    }


def raw_coverage(root):
    """Measure retrieval coverage across separately downloaded hosted artifacts."""
    records = {}
    for path in Path(root).rglob("*.json.gz"):
        with gzip.open(path, "rt") as stream:
            bundle = json.load(stream)
        status = bundle["station_status"]
        records[bundle["poll_id"]] = status
    ordered = sorted(records.values(), key=lambda r: r["retrieved_at"])
    times = [datetime.fromisoformat(r["retrieved_at"]) for r in ordered]
    gaps = [(b - a).total_seconds() for a, b in zip(times, times[1:])]
    fingerprints = [
        hashlib.sha256(json.dumps(r["payload"], sort_keys=True).encode()).hexdigest()
        for r in ordered
    ]
    return {
        "unique_polls": len(ordered),
        "first_retrieval": times[0].isoformat() if times else None,
        "last_retrieval": times[-1].isoformat() if times else None,
        "max_gap_seconds": max(gaps, default=None),
        "gaps_over_10_minutes": sum(g > 600 for g in gaps),
        "repeated_source_polls": sum(a == b for a, b in zip(fingerprints, fingerprints[1:])),
        "note": "Observed retrieval coverage only. Consult per-run health/logs for failures.",
    }
