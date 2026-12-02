"""SQLite schema initialization and connection management with FTS5."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS telemetry (
    frame_id TEXT PRIMARY KEY,
    drone_id TEXT NOT NULL,
    zone_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    latitude REAL,
    longitude REAL,
    altitude_m REAL,
    speed_mps REAL,
    heading_deg REAL,
    patrol_mode TEXT NOT NULL,
    metadata_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS frames (
    frame_id TEXT PRIMARY KEY,
    source_path TEXT NOT NULL,
    file_name TEXT NOT NULL,
    mime_type TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    size_bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    ingested_at TEXT NOT NULL,
    FOREIGN KEY (frame_id) REFERENCES telemetry(frame_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id TEXT NOT NULL,
    detector_name TEXT NOT NULL,
    label TEXT NOT NULL,
    confidence REAL NOT NULL,
    x_min REAL NOT NULL,
    y_min REAL NOT NULL,
    x_max REAL NOT NULL,
    y_max REAL NOT NULL,
    detector_source TEXT NOT NULL,
    attributes_json TEXT NOT NULL,
    inference_ms REAL,
    detected_at TEXT,
    FOREIGN KEY (frame_id) REFERENCES frames(frame_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS detection_runs (
    frame_id TEXT PRIMARY KEY,
    detector_name TEXT NOT NULL,
    detected_at TEXT NOT NULL,
    inference_ms REAL,
    object_count INTEGER NOT NULL,
    FOREIGN KEY (frame_id) REFERENCES frames(frame_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS security_events (
    event_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    drone_id TEXT NOT NULL,
    zone_id TEXT NOT NULL,
    frame_ids_json TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    severity TEXT NOT NULL,
    total_score INTEGER NOT NULL,
    score_json TEXT NOT NULL,
    detected_labels_json TEXT NOT NULL,
    observed_activities_json TEXT NOT NULL,
    supporting_event_ids_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_telemetry_zone_ts
    ON telemetry(zone_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_detections_frame_id
    ON detections(frame_id);
CREATE INDEX IF NOT EXISTS idx_events_zone_ts
    ON security_events(zone_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_events_severity
    ON security_events(severity);

CREATE VIRTUAL TABLE IF NOT EXISTS security_events_fts USING fts5(
    event_id UNINDEXED,
    zone_id,
    title,
    summary,
    detected_labels,
    observed_activities
);
"""


class DatabaseManager:
    """Manages SQLite connections and schema initialization."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)

    @property
    def db_path(self) -> str:
        """Return configured SQLite database path."""
        return self._db_path

    def connect(self) -> sqlite3.Connection:
        """Open a configured SQLite connection."""
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    @contextmanager
    def session(self) -> Iterator[sqlite3.Connection]:
        """Yield a transactional SQLite connection and close it on exit."""
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        """Create tables, indexes, and the FTS5 virtual table if absent."""
        with self._db_session_or_connect() as conn:
            conn.executescript(SCHEMA_SQL)
            columns = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(telemetry)").fetchall()
            }
            if "speed_mps" not in columns:
                conn.execute("ALTER TABLE telemetry ADD COLUMN speed_mps REAL")

            det_columns = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(detections)").fetchall()
            }
            if "detected_at" not in det_columns:
                conn.execute("ALTER TABLE detections ADD COLUMN detected_at TEXT")

    @contextmanager
    def _db_session_or_connect(self) -> Iterator[sqlite3.Connection]:
        with self.session() as conn:
            yield conn
