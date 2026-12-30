"""One storage interface for SQLite and PostgreSQL.

``BIKEFLOW_DATABASE_URL`` selects the backend; the code is identical either way:

    sqlite:////srv/bikeflow/data/observations.sqlite   (default when unset)
    postgresql://user:password@127.0.0.1:5432/bikeflow

The store indexes polls, errors and predictions. Raw GBFS snapshots stay on
disk as gzip files and are never pruned; this database is only their index plus
the prediction log. Every query is written once with ``?`` placeholders and
translated for PostgreSQL.

Predictions are deduplicated on
(snapshot_poll_id, target_window_utc, horizon_min, station_id, model_version):
a repeated ``/queue`` or ``/forecast`` call for the same snapshot updates the
row instead of logging it again. Rows older than the retention period (default
30 days) are deleted by ``prune_predictions``; raw snapshots are untouched.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

SQLITE_PREFIX = "sqlite:///"
POSTGRES_PREFIXES = ("postgresql://", "postgres://")
PREDICTION_COLUMNS = (
    "issued_at",
    "target_window_utc",
    "horizon_min",
    "station_id",
    "model_version",
    "snapshot_poll_id",
    "departures",
    "arrivals",
    "warning_score",
    "recommendation",
    "expected_bikes",
    "expected_docks",
    "state",
    "p_new_empty",
    "p_new_full",
    "p_new_any",
    "failure_priority",
    "expected_outage_minutes_4h",
)
POLL_COLUMNS = (
    "id",
    "retrieved_at",
    "source_updated",
    "status_hash",
    "repeated_source",
    "raw_path",
    "station_count",
    "invalid_count",
    "stale_count",
    "ttl",
    "eligible_count",
)
POLLS_SCHEMA = """
CREATE TABLE IF NOT EXISTS polls (
    id TEXT PRIMARY KEY,
    retrieved_at TEXT NOT NULL,
    source_updated TEXT,
    status_hash TEXT,
    repeated_source INTEGER,
    raw_path TEXT,
    station_count INTEGER,
    invalid_count INTEGER,
    stale_count INTEGER,
    ttl INTEGER,
    eligible_count INTEGER
)"""
PREDICTIONS_TABLE = """
CREATE TABLE IF NOT EXISTS predictions (
    id {identity},
    issued_at TEXT NOT NULL,
    target_window_utc TEXT NOT NULL,
    horizon_min INTEGER NOT NULL,
    station_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    snapshot_poll_id TEXT,
    departures {real} NOT NULL,
    arrivals {real} NOT NULL,
    warning_score {real},
    recommendation TEXT,
    expected_bikes {real},
    expected_docks {real},
    state TEXT,
    p_new_empty {real},
    p_new_full {real},
    p_new_any {real},
    failure_priority {real},
    expected_outage_minutes_4h {real}
)"""
SQLITE_SCHEMA = (
    POLLS_SCHEMA,
    "CREATE TABLE IF NOT EXISTS errors (retrieved_at TEXT NOT NULL, message TEXT NOT NULL)",
    PREDICTIONS_TABLE.format(identity="INTEGER PRIMARY KEY AUTOINCREMENT", real="REAL"),
    "CREATE INDEX IF NOT EXISTS predictions_issued_at ON predictions(issued_at)",
    "CREATE INDEX IF NOT EXISTS predictions_snapshot ON predictions(snapshot_poll_id)",
    "CREATE INDEX IF NOT EXISTS predictions_window "
    "ON predictions(target_window_utc, horizon_min, model_version)",
    "CREATE TABLE IF NOT EXISTS evaluations ("
    "id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, "
    "generated_at TEXT NOT NULL, payload TEXT NOT NULL)",
    "CREATE INDEX IF NOT EXISTS evaluations_name ON evaluations(name, generated_at)",
)
POSTGRES_SCHEMA = (
    POLLS_SCHEMA,
    "CREATE TABLE IF NOT EXISTS errors (retrieved_at TEXT NOT NULL, message TEXT NOT NULL)",
    # DOUBLE PRECISION: PostgreSQL REAL (float4) raises "value out of range:
    # underflow" for legitimate near-zero risk scores and flow forecasts.
    PREDICTIONS_TABLE.format(identity="SERIAL PRIMARY KEY", real="DOUBLE PRECISION"),
    "CREATE INDEX IF NOT EXISTS predictions_issued_at ON predictions(issued_at)",
    "CREATE INDEX IF NOT EXISTS predictions_snapshot ON predictions(snapshot_poll_id)",
    "CREATE INDEX IF NOT EXISTS predictions_window "
    "ON predictions(target_window_utc, horizon_min, model_version)",
    "CREATE TABLE IF NOT EXISTS evaluations ("
    "id SERIAL PRIMARY KEY, name TEXT NOT NULL, "
    "generated_at TEXT NOT NULL, payload TEXT NOT NULL)",
    "CREATE INDEX IF NOT EXISTS evaluations_name ON evaluations(name, generated_at)",
)
PREDICTION_UNIQUE = (
    "CREATE UNIQUE INDEX IF NOT EXISTS predictions_unique ON predictions "
    "(snapshot_poll_id, target_window_utc, horizon_min, station_id, model_version)"
)
UPSERT_PREDICTION = """
INSERT INTO predictions (issued_at, target_window_utc, horizon_min, station_id, model_version,
    snapshot_poll_id, departures, arrivals, warning_score, recommendation,
    expected_bikes, expected_docks, state,
    p_new_empty, p_new_full, p_new_any, failure_priority, expected_outage_minutes_4h)
VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
ON CONFLICT(snapshot_poll_id, target_window_utc, horizon_min, station_id, model_version)
DO UPDATE SET
    issued_at=excluded.issued_at,
    departures=excluded.departures,
    arrivals=excluded.arrivals,
    warning_score=excluded.warning_score,
    recommendation=excluded.recommendation,
    expected_bikes=excluded.expected_bikes,
    expected_docks=excluded.expected_docks,
    state=excluded.state,
    p_new_empty=excluded.p_new_empty,
    p_new_full=excluded.p_new_full,
    p_new_any=excluded.p_new_any,
    failure_priority=excluded.failure_priority,
    expected_outage_minutes_4h=excluded.expected_outage_minutes_4h
"""


def default_retention_days():
    return int(os.getenv("BIKEFLOW_PREDICTIONS_RETENTION_DAYS", "30"))


def sqlite_url(path):
    return SQLITE_PREFIX + str(Path(path).resolve())


@dataclass
class Store:
    url: str

    def __post_init__(self):
        if self.url.startswith(POSTGRES_PREFIXES):
            self.backend = "postgres"
            self.dsn = self.url
            self.path = None
        elif self.url.startswith(SQLITE_PREFIX):
            self.backend = "sqlite"
            self.dsn = None
            self.path = Path(self.url[len(SQLITE_PREFIX) :])
        else:
            self.backend = "sqlite"
            self.dsn = None
            self.path = Path(self.url)
        if self.backend == "sqlite":
            self.path.parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_data_dir(cls, data_dir, url=None, init=True):
        url = (
            url
            or os.getenv("BIKEFLOW_DATABASE_URL")
            or sqlite_url(Path(data_dir) / "observations.sqlite")
        )
        store = cls(url)
        if init:
            store.init_schema()
        return store

    # -- connections ---------------------------------------------------------
    @contextmanager
    def _connect(self):
        if self.backend == "sqlite":
            conn = sqlite3.connect(self.path, timeout=15)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=10000")
        else:
            import psycopg
            from psycopg.rows import dict_row

            conn = psycopg.connect(self.dsn, connect_timeout=5, row_factory=dict_row)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _sql(self, query):
        return query.replace("?", "%s") if self.backend == "postgres" else query

    def _rows(self, query, params=()):
        with self._connect() as conn:
            if self.backend == "sqlite":
                cursor = conn.execute(query, params)
            else:
                cursor = conn.cursor()
                cursor.execute(self._sql(query), params)
            rows = [dict(row) for row in cursor.fetchall()]
            if self.backend == "postgres":
                cursor.close()
            return rows

    def _execute(self, query, params=()):
        with self._connect() as conn:
            if self.backend == "sqlite":
                cursor = conn.execute(query, params)
            else:
                cursor = conn.cursor()
                cursor.execute(self._sql(query), params)
            count = cursor.rowcount
            if self.backend == "postgres":
                cursor.close()
            return count

    def _executemany(self, query, rows):
        if not rows:
            return 0
        with self._connect() as conn:
            if self.backend == "sqlite":
                cursor = conn.executemany(query, rows)
            else:
                cursor = conn.cursor()
                with cursor:
                    cursor.executemany(self._sql(query), rows)
            count = cursor.rowcount
            if self.backend == "postgres":
                cursor.close()
            return count

    # -- schema --------------------------------------------------------------
    def init_schema(self):
        statements = SQLITE_SCHEMA if self.backend == "sqlite" else POSTGRES_SCHEMA
        with self._connect() as conn:
            if self.backend == "sqlite":
                for statement in statements:
                    conn.execute(statement)
                columns = {row[1] for row in conn.execute("PRAGMA table_info(polls)")}
                if "eligible_count" not in columns:
                    conn.execute("ALTER TABLE polls ADD COLUMN eligible_count INTEGER")
                    conn.commit()
                prediction_columns = {
                    row[1] for row in conn.execute("PRAGMA table_info(predictions)")
                }
                for name, kind in (
                    ("expected_bikes", "REAL"),
                    ("expected_docks", "REAL"),
                    ("state", "TEXT"),
                    ("p_new_empty", "REAL"),
                    ("p_new_full", "REAL"),
                    ("p_new_any", "REAL"),
                    ("failure_priority", "REAL"),
                    ("expected_outage_minutes_4h", "REAL"),
                ):
                    if name not in prediction_columns:
                        conn.execute(f"ALTER TABLE predictions ADD COLUMN {name} {kind}")
                conn.commit()
                index = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='index' AND name='predictions_unique'"
                ).fetchone()
                if not index:
                    # Legacy databases predate the unique key; keep the latest row
                    # per (snapshot, window, horizon, station, model).
                    conn.execute(
                        """DELETE FROM predictions WHERE id NOT IN (
                               SELECT MAX(id) FROM predictions
                               GROUP BY snapshot_poll_id, target_window_utc,
                                        horizon_min, station_id, model_version)"""
                    )
                    conn.execute(PREDICTION_UNIQUE)
                    conn.commit()
            else:
                for statement in statements:
                    conn.execute(statement)
                # Existing deployments may still have REAL (float4) columns
                # from before the DOUBLE PRECISION fix.
                narrow = [
                    row["column_name"]
                    for row in conn.execute(
                        "SELECT column_name, data_type FROM information_schema.columns "
                        "WHERE table_name = 'predictions' AND data_type = 'real'"
                    ).fetchall()
                    if row["column_name"] in ("departures", "arrivals", "warning_score")
                ]
                if narrow:
                    conn.execute(
                        "ALTER TABLE predictions "
                        + ", ".join(f"ALTER COLUMN {name} TYPE DOUBLE PRECISION" for name in narrow)
                    )
                existing = {
                    row["column_name"]
                    for row in conn.execute(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_name = 'predictions'"
                    ).fetchall()
                }
                for name, kind in (
                    ("expected_bikes", "DOUBLE PRECISION"),
                    ("expected_docks", "DOUBLE PRECISION"),
                    ("state", "TEXT"),
                    ("p_new_empty", "DOUBLE PRECISION"),
                    ("p_new_full", "DOUBLE PRECISION"),
                    ("p_new_any", "DOUBLE PRECISION"),
                    ("failure_priority", "DOUBLE PRECISION"),
                    ("expected_outage_minutes_4h", "DOUBLE PRECISION"),
                ):
                    if name not in existing:
                        conn.execute(f"ALTER TABLE predictions ADD COLUMN {name} {kind}")
                conn.execute(
                    """DELETE FROM predictions a USING predictions b
                       WHERE a.id < b.id
                         AND a.snapshot_poll_id = b.snapshot_poll_id
                         AND a.target_window_utc = b.target_window_utc
                         AND a.horizon_min = b.horizon_min
                         AND a.station_id = b.station_id
                         AND a.model_version = b.model_version"""
                )
                conn.execute(PREDICTION_UNIQUE)
                conn.commit()

    # -- polls and errors ----------------------------------------------------
    def insert_poll(self, poll):
        """Insert one poll row; duplicate poll IDs are idempotent no-ops."""
        return self._execute(
            f"INSERT INTO polls ({','.join(POLL_COLUMNS)}) VALUES (?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(id) DO NOTHING",
            tuple(poll.get(column) for column in POLL_COLUMNS),
        )

    def insert_polls(self, polls):
        rows = [tuple(poll.get(column) for column in POLL_COLUMNS) for poll in polls]
        return self._executemany(
            f"INSERT INTO polls ({','.join(POLL_COLUMNS)}) VALUES (?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(id) DO NOTHING",
            rows,
        )

    def latest_poll(self):
        rows = self._rows(
            "SELECT id, retrieved_at, raw_path FROM polls ORDER BY retrieved_at DESC LIMIT 1"
        )
        return rows[0] if rows else None

    def poll_by_id(self, poll_id):
        rows = self._rows(
            "SELECT id, retrieved_at, raw_path FROM polls WHERE id = ? LIMIT 1", (poll_id,)
        )
        return rows[0] if rows else None

    def previous_status_hash(self):
        rows = self._rows("SELECT status_hash FROM polls ORDER BY retrieved_at DESC LIMIT 1")
        return rows[0]["status_hash"] if rows else None

    def polls_for_coverage(self):
        return self._rows(
            "SELECT retrieved_at, repeated_source, station_count, invalid_count, stale_count "
            "FROM polls ORDER BY retrieved_at"
        )

    def polls_between(self, start_iso, end_iso):
        return self._rows(
            "SELECT id, retrieved_at, raw_path FROM polls "
            "WHERE retrieved_at >= ? AND retrieved_at <= ? ORDER BY retrieved_at",
            (start_iso, end_iso),
        )

    def insert_error(self, retrieved_at, message):
        return self._execute(
            "INSERT INTO errors (retrieved_at, message) VALUES (?,?)", (retrieved_at, message)
        )

    def errors(self):
        return self._rows("SELECT retrieved_at, message FROM errors ORDER BY retrieved_at")

    # -- predictions ---------------------------------------------------------
    def record_predictions(self, rows):
        """Upsert prediction rows; a repeated snapshot+window+station is one row."""
        width = len(PREDICTION_COLUMNS)
        normalized = [
            tuple(row) if len(row) == width else tuple(row) + (None,) * (width - len(row))
            for row in rows
        ]
        return self._executemany(UPSERT_PREDICTION, normalized)

    def window_logged(self, target_window_utc, horizon, model_version):
        """True when predictions for this target window already exist.

        The dashboard's map endpoint is polled every minute while the target
        window only changes every 30 or 60 minutes. Without this guard a new
        snapshot every minute would log 2,460 rows each time; the first call in
        a window records the prediction, later calls only serve it.
        """
        rows = self._rows(
            "SELECT 1 AS present FROM predictions "
            "WHERE target_window_utc = ? AND horizon_min = ? AND model_version = ? LIMIT 1",
            (target_window_utc, int(horizon), model_version),
        )
        return bool(rows)

    def recent_predictions(self, limit=20):
        return self._rows(
            f"SELECT {','.join(PREDICTION_COLUMNS)} FROM predictions ORDER BY id DESC LIMIT ?",
            (int(limit),),
        )

    def predictions_for_poll(self, poll_id, horizon):
        return self._rows(
            f"SELECT {','.join(PREDICTION_COLUMNS)} FROM predictions "
            "WHERE snapshot_poll_id = ? AND horizon_min = ? ORDER BY warning_score DESC",
            (poll_id, int(horizon)),
        )

    def predictions_between(self, start_iso, end_iso):
        """Prediction rows whose target window is in [start_iso, end_iso)."""
        return self._rows(
            f"SELECT {','.join(PREDICTION_COLUMNS)} FROM predictions "
            "WHERE target_window_utc >= ? AND target_window_utc < ? "
            "ORDER BY target_window_utc, horizon_min",
            (str(start_iso), str(end_iso)),
        )

    def replay_moments(self, limit=50):
        moments = self._rows(
            """SELECT p.id AS poll_id, p.retrieved_at, COUNT(*) AS predictions,
                      MIN(pr.issued_at) AS issued_at, MAX(pr.model_version) AS model_version
               FROM predictions pr JOIN polls p ON p.id = pr.snapshot_poll_id
               GROUP BY p.id, p.retrieved_at
               ORDER BY p.retrieved_at DESC LIMIT ?""",
            (int(limit),),
        )
        if not moments:
            return []
        placeholders = ",".join("?" * len(moments))
        counts = self._rows(
            f"SELECT snapshot_poll_id, horizon_min, COUNT(*) AS n FROM predictions "
            f"WHERE snapshot_poll_id IN ({placeholders}) GROUP BY snapshot_poll_id, horizon_min",
            tuple(moment["poll_id"] for moment in moments),
        )
        by_poll = {}
        for row in counts:
            by_poll.setdefault(row["snapshot_poll_id"], {})[int(row["horizon_min"])] = int(row["n"])
        for moment in moments:
            per_horizon = by_poll.get(moment["poll_id"], {})
            moment["by_horizon"] = {str(horizon): n for horizon, n in sorted(per_horizon.items())}
            moment["horizons"] = sorted(per_horizon)
        return moments

    def prune_predictions(self, days=None, now=None):
        days = default_retention_days() if days is None else days
        if days < 0:
            raise ValueError("retention days must be non-negative")
        now = now or datetime.now(timezone.utc)
        cutoff = (now - timedelta(days=days)).isoformat()
        return self._execute("DELETE FROM predictions WHERE issued_at < ?", (cutoff,))

    # -- evaluation records -------------------------------------------------
    def save_evaluation(self, name, generated_at, payload):
        """Persist a versioned evaluation summary JSON payload."""
        import json

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Evaluation name must be non-empty")
        encoded = payload if isinstance(payload, str) else json.dumps(payload, default=str)
        return self._execute(
            "INSERT INTO evaluations (name, generated_at, payload) VALUES (?,?,?)",
            (name.strip(), str(generated_at), encoded),
        )

    def evaluations(self, limit=20):
        rows = self._rows(
            "SELECT id, name, generated_at, payload FROM evaluations ORDER BY id DESC LIMIT ?",
            (int(limit),),
        )
        import json

        for row in rows:
            try:
                row["payload"] = json.loads(row["payload"])
            except (TypeError, ValueError):
                pass
        return rows

    def count_evaluations(self):
        return self._rows("SELECT COUNT(*) AS n FROM evaluations")[0]["n"]

    def count_polls(self):
        return self._rows("SELECT COUNT(*) AS n FROM polls")[0]["n"]

    def count_predictions(self):
        return self._rows("SELECT COUNT(*) AS n FROM predictions")[0]["n"]

    def count_errors(self):
        return self._rows("SELECT COUNT(*) AS n FROM errors")[0]["n"]


def migrate_sqlite(sqlite_path, target_url, batch=2000):
    """Copy polls, errors and predictions from a SQLite database into a store.

    Safe to re-run: polls use ON CONFLICT DO NOTHING, predictions upsert on the
    dedup key, and errors are copied only when the target has none yet.
    """
    source = sqlite3.connect(sqlite_path)
    source.row_factory = sqlite3.Row
    polls = [dict(row) for row in source.execute("SELECT * FROM polls ORDER BY retrieved_at")]
    try:
        errors = [dict(row) for row in source.execute("SELECT retrieved_at, message FROM errors")]
    except sqlite3.OperationalError:
        errors = []
    predictions = []
    try:
        columns = {row[1] for row in source.execute("PRAGMA table_info(predictions)")}
        if columns:
            usable = [column for column in PREDICTION_COLUMNS if column in columns]
            query = f"SELECT {','.join(usable)} FROM predictions ORDER BY id"
            predictions = [dict(row) for row in source.execute(query)]
    except sqlite3.OperationalError:
        predictions = []
    source.close()

    target = Store(target_url)
    target.init_schema()
    for start in range(0, len(polls), batch):
        target.insert_polls(polls[start : start + batch])
    copied_errors = 0
    if errors and target.count_errors() == 0:
        for row in errors:
            target.insert_error(row["retrieved_at"], row["message"])
        copied_errors = len(errors)
    copied_predictions = 0
    for start in range(0, len(predictions), batch):
        chunk = predictions[start : start + batch]
        rows = [tuple(row.get(column) for column in PREDICTION_COLUMNS) for row in chunk]
        target.record_predictions(rows)
        copied_predictions += len(rows)
    return {
        "source_polls": len(polls),
        "source_errors": len(errors),
        "copied_errors": copied_errors,
        "source_predictions": len(predictions),
        "copied_predictions": copied_predictions,
        "target_polls": target.count_polls(),
        "target_errors": target.count_errors(),
        "target_predictions": target.count_predictions(),
    }
