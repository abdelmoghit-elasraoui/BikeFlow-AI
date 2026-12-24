"""JWT authentication, password hashing, roles and in-memory API rate limits.

Secrets and password hashes come from the environment or a mode-600 file, never
from source code:

    BIKEFLOW_AUTH_REQUIRED=1          # default; 0 is only for local tests/dev
    BIKEFLOW_JWT_SECRET=<48+ chars>   # HS256 signing secret
    BIKEFLOW_USERS_FILE=/etc/bikeflow-users.json
    BIKEFLOW_USERS_JSON=[...]         # alternative to the file

User records contain only ``username``, ``role`` (operator/admin) and a
PBKDF2-HMAC-SHA256 ``password_hash``. Plaintext password fields are rejected.
Tokens are compact HS256 JWTs implemented with the standard library so the
deployment needs no extra JWT dependency.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

ROLES = ("operator", "admin")
HASH_ALGORITHM = "pbkdf2_sha256"
DEFAULT_ITERATIONS = 260_000
JWT_TTL_SECONDS = 3600
MIN_SECRET_LENGTH = 32
_bearer = HTTPBearer(auto_error=False)


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def hash_password(
    password: str, iterations: int = DEFAULT_ITERATIONS, salt: bytes | None = None
) -> str:
    """PBKDF2-HMAC-SHA256 password hash with a random per-password salt."""
    if not isinstance(password, str) or len(password) < 8:
        raise ValueError("Password must be at least 8 characters")
    if iterations < 100_000:
        raise ValueError("Password hash iterations must be at least 100000")
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"{HASH_ALGORITHM}${iterations}${_b64url(salt)}${_b64url(digest)}"


def verify_password(password: str, encoded: str) -> bool:
    """Constant-time verification of a stored PBKDF2 hash."""
    try:
        algorithm, raw_iterations, salt_text, digest_text = encoded.split("$", 3)
        iterations = int(raw_iterations)
        if algorithm != HASH_ALGORITHM:
            return False
        salt = _b64url_decode(salt_text)
        expected = _b64url_decode(digest_text)
    except (AttributeError, ValueError, TypeError):
        return False
    if not isinstance(password, str) or iterations < 100_000:
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(actual, expected)


def _sign(secret: str, message: bytes) -> bytes:
    return hmac.new(secret.encode("utf-8"), message, hashlib.sha256).digest()


def create_token(
    secret: str,
    subject: str,
    role: str,
    ttl_seconds: int = JWT_TTL_SECONDS,
    now: int | None = None,
) -> str:
    """Create an HS256 JWT with sub/role/iat/exp claims."""
    if role not in ROLES:
        raise ValueError(f"Unknown role {role!r}")
    issued = int(time.time() if now is None else now)
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": str(subject),
        "role": role,
        "iat": issued,
        "exp": issued + int(ttl_seconds),
        "jti": secrets.token_hex(8),
    }
    header_part = _b64url(json.dumps(header, separators=(",", ":")).encode())
    payload_part = _b64url(json.dumps(payload, separators=(",", ":")).encode())
    unsigned = f"{header_part}.{payload_part}".encode("ascii")
    signature = _b64url(_sign(secret, unsigned))
    return f"{header_part}.{payload_part}.{signature}"


def decode_token(secret: str, token: str, now: int | None = None) -> dict:
    """Verify signature/expiry and return the token payload; raises ValueError."""
    if not isinstance(token, str) or token.count(".") != 2:
        raise ValueError("Malformed token")
    header_part, payload_part, signature_part = token.split(".")
    try:
        header = json.loads(_b64url_decode(header_part))
        payload = json.loads(_b64url_decode(payload_part))
        signature = _b64url_decode(signature_part)
    except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError("Malformed token") from error
    if header.get("alg") != "HS256" or header.get("typ") != "JWT":
        raise ValueError("Unsupported token algorithm")
    expected = _sign(secret, f"{header_part}.{payload_part}".encode("ascii"))
    if not hmac.compare_digest(signature, expected):
        raise ValueError("Invalid token signature")
    if payload.get("role") not in ROLES:
        raise ValueError("Invalid role claim")
    current = int(time.time() if now is None else now)
    try:
        expires = int(payload.get("exp"))
    except (TypeError, ValueError) as error:
        raise ValueError("Invalid expiry claim") from error
    if current >= expires:
        raise ValueError("Token expired")
    if not isinstance(payload.get("sub"), str) or not payload["sub"]:
        raise ValueError("Invalid subject claim")
    return payload


@dataclass(frozen=True)
class User:
    username: str
    role: str
    password_hash: str


def parse_users(raw) -> dict[str, User]:
    """Validate environment user records; reject plaintext fields."""
    if isinstance(raw, dict):
        items = [
            {"username": username, **(record if isinstance(record, dict) else {})}
            for username, record in raw.items()
        ]
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError("Users configuration must be a JSON list or object")
    users: dict[str, User] = {}
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Each user record must be an object")
        for forbidden in ("password", "plaintext_password"):
            if forbidden in item:
                raise ValueError("Plaintext passwords are not accepted; use password_hash")
        username = str(item.get("username", "")).strip()
        role = item.get("role")
        password_hash = item.get("password_hash")
        if not username or len(username) > 64:
            raise ValueError("Invalid username in users configuration")
        if role not in ROLES:
            raise ValueError(f"Invalid role for user {username!r}; expected operator/admin")
        if not isinstance(password_hash, str) or not password_hash.startswith(HASH_ALGORITHM + "$"):
            raise ValueError(f"Invalid password_hash for user {username!r}")
        users[username] = User(username=username, role=role, password_hash=password_hash)
    if not users:
        raise ValueError("Users configuration is empty")
    return users


def _users_from_env() -> dict[str, User]:
    raw_json = os.getenv("BIKEFLOW_USERS_JSON")
    users_file = os.getenv("BIKEFLOW_USERS_FILE")
    if raw_json:
        payload = json.loads(raw_json)
    elif users_file:
        path = Path(users_file)
        mode = path.stat().st_mode & 0o777
        if mode & 0o077:
            raise RuntimeError(
                f"{users_file} is readable by other users (mode {oct(mode)}); chmod 600 it"
            )
        payload = json.loads(path.read_text())
    else:
        raise RuntimeError(
            "No users configured: set BIKEFLOW_USERS_FILE (mode 600) or BIKEFLOW_USERS_JSON"
        )
    return parse_users(payload)


class AuthManager:
    """Configuration plus FastAPI dependencies for JWT auth and roles."""

    def __init__(self, secret: str | None, users: dict[str, User], enabled: bool):
        self.enabled = bool(enabled)
        self.secret = secret
        self.users = users
        if self.enabled:
            if not secret or len(secret) < MIN_SECRET_LENGTH:
                raise RuntimeError(
                    f"BIKEFLOW_JWT_SECRET must be set to at least {MIN_SECRET_LENGTH} characters"
                )
            if not users:
                raise RuntimeError("No auth users configured")
        self.ttl_seconds = int(os.getenv("BIKEFLOW_JWT_TTL_SECONDS", str(JWT_TTL_SECONDS)))

    @classmethod
    def from_env(cls, enabled: bool | None = None):
        if enabled is None:
            enabled = os.getenv("BIKEFLOW_AUTH_REQUIRED", "1").lower() not in ("0", "false", "no")
        if not enabled:
            return cls(secret=None, users={}, enabled=False)
        secret = os.getenv("BIKEFLOW_JWT_SECRET")
        users = _users_from_env()
        return cls(secret=secret, users=users, enabled=True)

    def authenticate(self, username: str, password: str) -> User | None:
        user = self.users.get(username)
        if user is None:
            # Run a dummy hash so a missing username does not return faster.
            hash_password("dummy-password", iterations=100_000)
            return None
        if not verify_password(password, user.password_hash):
            return None
        return user

    def issue_token(self, user: User) -> str:
        if not self.enabled or not self.secret:
            raise RuntimeError("Auth is disabled")
        return create_token(self.secret, user.username, user.role, self.ttl_seconds)

    def verify(self, token: str) -> dict:
        if not self.enabled or not self.secret:
            raise ValueError("Auth disabled")
        payload = decode_token(self.secret, token)
        configured = self.users.get(payload["sub"])
        if configured is None or configured.role != payload["role"]:
            raise ValueError("User is no longer active with this role")
        return payload

    def _resolve(self, credentials: HTTPAuthorizationCredentials | None) -> dict:
        if not self.enabled:
            return {"sub": "anonymous", "role": "admin", "auth_disabled": True}
        if credentials is None or credentials.scheme.lower() != "bearer":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Not authenticated",
                headers={"WWW-Authenticate": "Bearer"},
            )
        try:
            return self.verify(credentials.credentials)
        except ValueError as error:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Invalid token: {error}",
                headers={"WWW-Authenticate": "Bearer"},
            ) from error

    def require_roles(self, *roles: str):
        """Return a FastAPI dependency requiring one of the given roles."""

        def dependency(
            credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
        ) -> dict:
            user = self._resolve(credentials)
            if self.enabled and user["role"] not in roles:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Role {user['role']!r} cannot access this route",
                )
            return user

        return dependency

    @property
    def require_operator(self):
        return self.require_roles("operator", "admin")

    @property
    def require_admin(self):
        return self.require_roles("admin")


class RateLimiter:
    """Thread-safe sliding-window request limiter keyed by client identity."""

    def __init__(self, limit: int, window_seconds: int = 60):
        if limit < 1:
            raise ValueError("Rate limit must be positive")
        self.limit = int(limit)
        self.window_seconds = int(window_seconds)
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> tuple[bool, int, int]:
        """Return (allowed, remaining, retry_after_seconds)."""
        current = time.monotonic() if now is None else now
        cutoff = current - self.window_seconds
        with self._lock:
            bucket = self._events.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.limit:
                retry = max(1, int(self.window_seconds - (current - bucket[0])) + 1)
                return False, 0, retry
            bucket.append(current)
            if len(self._events) > 10_000:
                # Drop stale buckets to bound memory under scanning traffic.
                stale = [k for k, v in self._events.items() if not v or v[-1] <= cutoff]
                for stale_key in stale[: len(stale) // 2 or 1]:
                    self._events.pop(stale_key, None)
            return True, self.limit - len(bucket), 0
