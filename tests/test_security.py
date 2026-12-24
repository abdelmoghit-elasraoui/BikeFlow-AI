"""Sprint 3 security and robustness: JWT roles, rate limits, validation, fallback."""

import gzip
import json

import pandas as pd
import pytest


def _write_snapshot(data_dir, poll_id, stations, now, information=None):
    from bikeflow.store import Store

    raw_dir = data_dir / "raw" / "gbfs" / "2026" / "01" / "01"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw = raw_dir / f"{poll_id}.json.gz"
    bundle = {
        "poll_id": poll_id,
        "station_status": {"payload": {"data": {"stations": stations}}},
    }
    if information is not None:
        bundle["station_information"] = {"payload": {"data": {"stations": information}}}
    with gzip.open(raw, "wt", encoding="utf-8") as stream:
        json.dump(bundle, stream)
    eligible = sum(
        1
        for s in stations
        if s.get("is_installed") and s.get("is_renting") and s.get("is_returning")
    )
    store = Store.from_data_dir(data_dir)
    store.insert_poll(
        {
            "id": poll_id,
            "retrieved_at": now.isoformat(),
            "source_updated": str(int(now.timestamp())),
            "status_hash": "hash-" + poll_id,
            "repeated_source": 0,
            "raw_path": str(raw.relative_to(data_dir)),
            "station_count": len(stations),
            "invalid_count": 0,
            "stale_count": 0,
            "ttl": 60,
            "eligible_count": eligible,
        }
    )


def _station(station_id="a", bikes=3, docks=20, **overrides):
    row = {
        "station_id": station_id,
        "num_bikes_available": bikes,
        "num_docks_available": docks,
        "is_installed": 1,
        "is_renting": 1,
        "is_returning": 1,
        "last_reported": int(pd.Timestamp.now(tz="UTC").timestamp()),
    }
    row.update(overrides)
    return row


@pytest.fixture()
def secure_app(tiny_dataset, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from bikeflow.api import create_app
    from bikeflow.auth import hash_password
    from bikeflow.model import run_training

    run_training(tiny_dataset, tmp_path / "models", "vsec", months=("tiny",), trees=20)
    data_dir = tmp_path / "data"
    now = pd.Timestamp.now(tz="UTC")
    _write_snapshot(data_dir, "poll1", [_station()], now)
    users_file = tmp_path / "users.json"
    users_file.write_text(
        json.dumps(
            [
                {
                    "username": "ops",
                    "role": "operator",
                    "password_hash": hash_password("operator-pass", iterations=100_000),
                },
                {
                    "username": "root",
                    "role": "admin",
                    "password_hash": hash_password("admin-pass", iterations=100_000),
                },
            ]
        )
    )
    users_file.chmod(0o600)
    monkeypatch.setenv("BIKEFLOW_AUTH_REQUIRED", "1")
    monkeypatch.setenv("BIKEFLOW_JWT_SECRET", "s" * 48)
    monkeypatch.setenv("BIKEFLOW_USERS_FILE", str(users_file))
    app = create_app(tmp_path / "models" / "vsec", data_dir, rate_limit_per_minute=100)
    return TestClient(app), app, tmp_path, data_dir


def _token(client, username, password):
    response = client.post("/auth/token", json={"username": username, "password": password})
    assert response.status_code == 200, response.text
    return response.json()["access_token"]


def test_password_hash_roundtrip_and_plaintext_rejection():
    from bikeflow.auth import hash_password, parse_users, verify_password

    encoded = hash_password("correct horse", iterations=100_000)
    assert encoded.startswith("pbkdf2_sha256$100000$")
    assert verify_password("correct horse", encoded) is True
    assert verify_password("wrong", encoded) is False
    assert verify_password("x", "not-a-hash") is False
    with pytest.raises(ValueError):
        hash_password("short", iterations=100_000)
    with pytest.raises(ValueError):
        parse_users([{"username": "a", "role": "admin", "password": "plain"}])
    with pytest.raises(ValueError):
        parse_users([{"username": "a", "role": "superuser", "password_hash": encoded}])


def test_jwt_signature_expiry_and_role_claims():
    from bikeflow.auth import create_token, decode_token

    secret = "x" * 48
    token = create_token(secret, "ops", "operator", ttl_seconds=60, now=1000)
    payload = decode_token(secret, token, now=1000)
    assert payload["sub"] == "ops" and payload["role"] == "operator"
    with pytest.raises(ValueError, match="Invalid token signature"):
        decode_token("y" * 48, token, now=1000)
    tampered = token[:-1] + ("A" if token[-1] != "A" else "B")
    with pytest.raises(ValueError):
        decode_token(secret, tampered, now=1000)
    with pytest.raises(ValueError, match="expired"):
        decode_token(secret, token, now=1061)
    with pytest.raises(ValueError):
        create_token(secret, "ops", "superuser")


def test_auth_configuration_fails_closed_without_secret_or_secure_users_file(
    tiny_dataset, tmp_path, monkeypatch
):
    from bikeflow.api import create_app
    from bikeflow.auth import AuthManager, hash_password
    from bikeflow.model import run_training

    run_training(tiny_dataset, tmp_path / "models", "vcfg", months=("tiny",))
    monkeypatch.setenv("BIKEFLOW_AUTH_REQUIRED", "1")
    monkeypatch.delenv("BIKEFLOW_JWT_SECRET", raising=False)
    monkeypatch.delenv("BIKEFLOW_USERS_FILE", raising=False)
    monkeypatch.delenv("BIKEFLOW_USERS_JSON", raising=False)
    with pytest.raises(RuntimeError, match="BIKEFLOW_JWT_SECRET|No users configured"):
        AuthManager.from_env()
    users_file = tmp_path / "users.json"
    users_file.write_text(
        json.dumps(
            [
                {
                    "username": "ops",
                    "role": "operator",
                    "password_hash": hash_password("operator-pass", iterations=100_000),
                }
            ]
        )
    )
    users_file.chmod(0o644)
    monkeypatch.setenv("BIKEFLOW_JWT_SECRET", "s" * 48)
    monkeypatch.setenv("BIKEFLOW_USERS_FILE", str(users_file))
    with pytest.raises(RuntimeError, match="chmod 600"):
        create_app(tmp_path / "models" / "vcfg", tmp_path / "data")
    # Short secrets are rejected too.
    users_file.chmod(0o600)
    monkeypatch.setenv("BIKEFLOW_JWT_SECRET", "short")
    with pytest.raises(RuntimeError, match="at least 32"):
        AuthManager.from_env()


def test_token_login_roles_and_protected_routes(secure_app):
    client, _, _, _ = secure_app
    health = client.get("/health")
    assert health.status_code == 200 and health.json()["auth_enabled"] is True
    # Public health/freshness work without a token.
    assert client.get("/freshness").status_code == 200

    # Protected routes reject missing, malformed and wrong tokens.
    assert client.get("/stations").status_code == 401
    assert client.get("/map?horizon=30").status_code == 401
    assert client.get("/predictions").status_code == 401
    assert (
        client.get("/stations", headers={"Authorization": "Bearer not-a-token"}).status_code == 401
    )
    bad_login = client.post("/auth/token", json={"username": "ops", "password": "wrong"})
    assert bad_login.status_code == 401
    assert bad_login.headers.get("www-authenticate") == "Bearer"

    operator = _token(client, "ops", "operator-pass")
    admin = _token(client, "root", "admin-pass")
    op_headers = {"Authorization": f"Bearer {operator}"}
    admin_headers = {"Authorization": f"Bearer {admin}"}

    me = client.get("/auth/me", headers=op_headers)
    assert me.status_code == 200
    assert me.json() == {"username": "ops", "role": "operator"}
    assert client.get("/stations", headers=op_headers).status_code == 200
    assert client.get("/queue?horizon=30&limit=5", headers=op_headers).status_code == 200
    # Operator cannot read the prediction audit log or admin summary.
    assert client.get("/predictions", headers=op_headers).status_code == 403
    assert client.get("/admin/summary", headers=op_headers).status_code == 403
    # Admin can read everything.
    assert client.get("/predictions", headers=admin_headers).status_code == 200
    summary = client.get("/admin/summary", headers=admin_headers)
    assert summary.status_code == 200
    body = summary.json()
    assert body["auth_enabled"] is True and body["model_version"] == "vsec"
    assert body["counts"]["polls"] == 1


def test_rate_limit_and_security_headers(tiny_dataset, tmp_path):
    from fastapi.testclient import TestClient

    from bikeflow.api import create_app
    from bikeflow.model import run_training

    run_training(tiny_dataset, tmp_path / "models", "vlim", months=("tiny",))
    client = TestClient(
        create_app(
            tmp_path / "models" / "vlim",
            tmp_path / "data",
            rate_limit_per_minute=2,
            auth_rate_limit_per_minute=2,
        )
    )
    first = client.get("/health")
    second = client.get("/health")
    third = client.get("/health")
    assert first.status_code == 200 and second.status_code == 200
    assert first.headers["x-content-type-options"] == "nosniff"
    assert first.headers["x-frame-options"] == "DENY"
    assert first.headers["x-ratelimit-limit"] == "2"
    assert third.status_code == 429
    assert third.headers["retry-after"]
    assert "Rate limit" in third.json()["detail"]
    # The login endpoint has its own stricter bucket.
    login_statuses = [
        client.post("/auth/token", json={"username": "a", "password": "b"}).status_code
        for _ in range(3)
    ]
    assert all(code in (401, 503) for code in login_statuses[:2])
    assert login_statuses[2] == 429


def test_input_validation_on_endpoints(tiny_dataset, tmp_path):
    from fastapi.testclient import TestClient

    from bikeflow.api import create_app
    from bikeflow.model import run_training

    run_training(tiny_dataset, tmp_path / "models", "vval", months=("tiny",))
    data_dir = tmp_path / "data"
    _write_snapshot(data_dir, "poll1", [_station()], pd.Timestamp.now(tz="UTC"))
    client = TestClient(create_app(tmp_path / "models" / "vval", data_dir))
    assert client.get("/forecasts/bad%20id?horizon=30").status_code == 422
    assert client.get("/forecasts/a?horizon=10").status_code == 422
    assert client.get("/queue?horizon=30&limit=0").status_code == 422
    assert client.get("/map?horizon=100").status_code == 422
    assert client.get("/stations/a/history?minutes=0").status_code == 422
    assert client.get("/stations/a/history?minutes=60&poll_id=../../etc/passwd").status_code == 422
    assert client.get("/replay?limit=0").status_code == 422
    assert client.post("/auth/token", json={"username": "", "password": ""}).status_code == 422
    assert client.get("/predictions?limit=999").status_code == 422


def test_inference_failure_falls_back_to_baseline(tiny_dataset, tmp_path):
    from fastapi.testclient import TestClient

    from bikeflow.api import create_app
    from bikeflow.model import run_training

    run_training(tiny_dataset, tmp_path / "models", "vbreak", months=("tiny",))
    data_dir = tmp_path / "data"
    _write_snapshot(data_dir, "poll1", [_station()], pd.Timestamp.now(tz="UTC"))
    app = create_app(tmp_path / "models" / "vbreak", data_dir)
    client = TestClient(app)

    class BrokenModel:
        def predict(self, frame):
            raise RuntimeError("inference exploded")

    app.state.models[(30, "departures")] = BrokenModel()
    response = client.get("/forecasts/a?horizon=30")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_fallback"] is True
    assert body["forecast_departures"] >= 0
    # The baseline table value is still valid; arrivals used the normal model.
    assert app.state.models[(30, "arrivals")] is not None


def test_missing_or_corrupt_snapshot_is_explicit_not_fabricated(tiny_dataset, tmp_path):
    from fastapi.testclient import TestClient

    from bikeflow.api import create_app
    from bikeflow.model import run_training
    from bikeflow.store import Store

    run_training(tiny_dataset, tmp_path / "models", "vmiss", months=("tiny",))
    data_dir = tmp_path / "data"
    client = TestClient(create_app(tmp_path / "models" / "vmiss", data_dir))
    assert client.get("/health").json()["status"] == "degraded"
    assert client.get("/freshness").status_code == 503
    assert client.get("/stations").status_code == 503
    assert client.get("/queue?horizon=30").status_code == 503
    assert client.get("/map?horizon=30").status_code == 503
    assert client.get("/forecasts/a?horizon=30").status_code == 503

    # A corrupt raw file must produce an explicit unavailable response, not zeros.
    corrupt_dir = tmp_path / "corrupt"
    raw = corrupt_dir / "raw" / "gbfs" / "2026" / "01" / "01" / "bad.json.gz"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"not gzip")
    store = Store.from_data_dir(corrupt_dir)
    store.insert_poll(
        {
            "id": "bad",
            "retrieved_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "source_updated": "0",
            "status_hash": "bad",
            "repeated_source": 0,
            "raw_path": str(raw.relative_to(corrupt_dir)),
            "station_count": 1,
            "invalid_count": 0,
            "stale_count": 0,
            "ttl": 60,
            "eligible_count": 1,
        }
    )
    client = TestClient(create_app(tmp_path / "models" / "vmiss", corrupt_dir))
    assert client.get("/map?horizon=30").status_code == 503
    assert client.get("/freshness").status_code == 503


def test_closed_station_capacity_change_and_station_removal(tiny_dataset, tmp_path):
    from fastapi.testclient import TestClient

    from bikeflow.api import create_app
    from bikeflow.model import run_training

    run_training(tiny_dataset, tmp_path / "models", "vnew", months=("tiny",))
    data_dir = tmp_path / "data"
    now = pd.Timestamp.now(tz="UTC")
    closed = _station("closed", bikes=5, docks=5, is_renting=0)
    new = _station("brand-new", bikes=2, docks=18)
    _write_snapshot(
        data_dir,
        "poll1",
        [closed, new],
        now,
        information=[
            {"station_id": "closed", "capacity": 20, "lat": 40.7, "lon": -74.0},
            {"station_id": "brand-new", "capacity": 30, "lat": 40.71, "lon": -74.01},
        ],
    )
    client = TestClient(create_app(tmp_path / "models" / "vnew", data_dir))
    assert client.get("/stations").json()["count"] == 1
    assert client.get("/stations?eligible_only=false").json()["count"] == 2
    queue = client.get("/queue?horizon=30&limit=10").json()
    assert [row["station_id"] for row in queue["queue"]] == ["brand-new"]
    closed_forecast = client.get("/forecasts/closed?horizon=30").json()
    assert closed_forecast["recommendation"] == "unavailable"
    assert closed_forecast["state"] == "unavailable"
    assert closed_forecast["suggested_bikes"] == 0
    closed_detail = client.get("/stations/closed").json()
    assert closed_detail["forecasts"]["30"]["suggested_bikes"] == 0
    detail = client.get("/stations/brand-new").json()
    assert detail["station"]["capacity"] == 30
    # A newer snapshot with changed capacity/removed station is reflected.
    later = now + pd.Timedelta(minutes=1)
    _write_snapshot(
        data_dir,
        "poll2",
        [_station("brand-new", bikes=2, docks=18)],
        later,
        information=[{"station_id": "brand-new", "capacity": 45, "lat": 40.71, "lon": -74.01}],
    )
    client = TestClient(create_app(tmp_path / "models" / "vnew", data_dir))
    assert client.get("/stations/brand-new").json()["station"]["capacity"] == 45
    assert "closed" not in {
        row["station_id"] for row in client.get("/map?horizon=30").json()["stations"]
    }


def test_missing_live_weather_archive_does_not_500(tiny_dataset, tiny_weather, tmp_path):
    from fastapi.testclient import TestClient

    from bikeflow.api import create_app
    from bikeflow.model import run_training

    run_training(
        tiny_dataset,
        tmp_path / "models",
        "vnoweather",
        months=("tiny",),
        trees=20,
        weather=True,
        weather_cache=tiny_weather,
    )
    data_dir = tmp_path / "data"
    _write_snapshot(data_dir, "poll1", [_station()], pd.Timestamp.now(tz="UTC"))
    client = TestClient(create_app(tmp_path / "models" / "vnoweather", data_dir))
    response = client.get("/forecasts/a?horizon=30")
    assert response.status_code == 200, response.text
    assert response.json()["forecast_departures"] >= 0
