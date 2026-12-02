"""Repository for persisting and searching frames, detections, and events."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

from flytbase_security.models.detection import (
    BoundingBox,
    DetectedObject,
    DetectionResult,
)
from flytbase_security.models.event import (
    EventSearchHit,
    SecurityEvent,
    SecurityScore,
    SeverityLevel,
)
from flytbase_security.models.frame import FrameRecord, ImageMetadata
from flytbase_security.models.telemetry import DroneTelemetry, GeoCoordinate
from flytbase_security.storage.database import DatabaseManager


class SecurityRepository:
    """Data access layer over SQLite and SQLite FTS5."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self._db = db_manager

    def save_frame(self, record: FrameRecord) -> None:
        """Persist telemetry and frame metadata atomically."""
        t = record.telemetry
        img = record.image
        lat = t.location.latitude if t.location else None
        lon = t.location.longitude if t.location else None

        with self._db.session() as conn:
            conn.execute(
                """
                INSERT INTO telemetry (
                    frame_id, drone_id, zone_id, timestamp, latitude, longitude,
                    altitude_m, speed_mps, heading_deg, patrol_mode, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(frame_id) DO UPDATE SET
                    drone_id = excluded.drone_id,
                    zone_id = excluded.zone_id,
                    timestamp = excluded.timestamp,
                    latitude = excluded.latitude,
                    longitude = excluded.longitude,
                    altitude_m = excluded.altitude_m,
                    speed_mps = excluded.speed_mps,
                    heading_deg = excluded.heading_deg,
                    patrol_mode = excluded.patrol_mode,
                    metadata_json = excluded.metadata_json
                """,
                (
                    t.frame_id,
                    t.drone_id,
                    t.zone_id,
                    t.timestamp.isoformat(),
                    lat,
                    lon,
                    t.altitude_m,
                    t.speed_mps,
                    t.heading_deg,
                    t.patrol_mode,
                    json.dumps(t.metadata),
                ),
            )
            conn.execute(
                """
                INSERT INTO frames (
                    frame_id, source_path, file_name, mime_type,
                    width, height, size_bytes, sha256, ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(frame_id) DO UPDATE SET
                    source_path = excluded.source_path,
                    file_name = excluded.file_name,
                    mime_type = excluded.mime_type,
                    width = excluded.width,
                    height = excluded.height,
                    size_bytes = excluded.size_bytes,
                    sha256 = excluded.sha256,
                    ingested_at = excluded.ingested_at
                """,
                (
                    record.frame_id,
                    record.source_path,
                    img.file_name,
                    img.mime_type,
                    img.width,
                    img.height,
                    img.size_bytes,
                    img.sha256,
                    record.ingested_at.isoformat(),
                ),
            )

    def has_frame(self, frame_id: str) -> bool:
        """Check whether a frame_id is already indexed in storage."""
        with self._db.session() as conn:
            row = conn.execute(
                "SELECT 1 FROM frames WHERE frame_id = ? LIMIT 1",
                (frame_id,),
            ).fetchone()
        return row is not None

    def get_frame_by_sha256(self, sha256: str) -> FrameRecord | None:
        """Fetch an indexed FrameRecord by image SHA-256 checksum, if present."""
        with self._db.session() as conn:
            row = conn.execute(
                "SELECT frame_id FROM frames WHERE sha256 = ? LIMIT 1",
                (sha256,),
            ).fetchone()
        if row is None:
            return None
        return self.get_frame(row["frame_id"])

    def count_frames(self) -> int:
        """Return total number of indexed frames."""
        with self._db.session() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM frames").fetchone()
        return int(row["cnt"]) if row is not None else 0

    def get_frame(self, frame_id: str) -> FrameRecord | None:
        """Fetch a FrameRecord and its DroneTelemetry by frame_id."""
        with self._db.session() as conn:
            row = conn.execute(
                """
                SELECT
                    f.frame_id, f.source_path, f.file_name, f.mime_type,
                    f.width, f.height, f.size_bytes, f.sha256, f.ingested_at,
                    t.drone_id, t.zone_id, t.timestamp, t.latitude, t.longitude,
                    t.altitude_m, t.speed_mps, t.heading_deg, t.patrol_mode, t.metadata_json
                FROM frames f
                JOIN telemetry t ON t.frame_id = f.frame_id
                WHERE f.frame_id = ?
                """,
                (frame_id,),
            ).fetchone()

        if row is None:
            return None

        location = (
            GeoCoordinate(latitude=row["latitude"], longitude=row["longitude"])
            if row["latitude"] is not None and row["longitude"] is not None
            else None
        )
        telemetry = DroneTelemetry(
            frame_id=row["frame_id"],
            drone_id=row["drone_id"],
            zone_id=row["zone_id"],
            timestamp=datetime.fromisoformat(row["timestamp"]),
            location=location,
            altitude_m=row["altitude_m"],
            speed_mps=row["speed_mps"],
            heading_deg=row["heading_deg"],
            patrol_mode=row["patrol_mode"],
            metadata=json.loads(row["metadata_json"]),
        )
        image = ImageMetadata(
            file_name=row["file_name"],
            mime_type=row["mime_type"],
            width=row["width"],
            height=row["height"],
            size_bytes=row["size_bytes"],
            sha256=row["sha256"],
        )
        return FrameRecord(
            frame_id=row["frame_id"],
            source_path=row["source_path"],
            telemetry=telemetry,
            image=image,
            ingested_at=datetime.fromisoformat(row["ingested_at"]),
        )

    def save_detections(self, result: DetectionResult) -> None:
        """Replace detections stored for a frame and record the detection run."""
        detected_at_iso = result.detected_at.astimezone(timezone.utc).isoformat()
        with self._db.session() as conn:
            conn.execute(
                """
                INSERT INTO detection_runs (
                    frame_id, detector_name, detected_at, inference_ms, object_count
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(frame_id) DO UPDATE SET
                    detector_name = excluded.detector_name,
                    detected_at = excluded.detected_at,
                    inference_ms = excluded.inference_ms,
                    object_count = excluded.object_count
                """,
                (
                    result.frame_id,
                    result.detector_name,
                    detected_at_iso,
                    result.inference_ms,
                    len(result.objects),
                ),
            )
            conn.execute(
                "DELETE FROM detections WHERE frame_id = ?",
                (result.frame_id,),
            )
            for obj in result.objects:
                conn.execute(
                    """
                    INSERT INTO detections (
                        frame_id, detector_name, label, confidence,
                        x_min, y_min, x_max, y_max,
                        detector_source, attributes_json, inference_ms, detected_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        result.frame_id,
                        result.detector_name,
                        obj.label,
                        obj.confidence,
                        obj.bbox.x_min,
                        obj.bbox.y_min,
                        obj.bbox.x_max,
                        obj.bbox.y_max,
                        obj.detector_source,
                        json.dumps(obj.attributes),
                        result.inference_ms,
                        detected_at_iso,
                    ),
                )

    def has_detections_for_frame(self, frame_id: str) -> bool:
        """Check whether detection has already been recorded for a frame."""
        with self._db.session() as conn:
            run_row = conn.execute(
                "SELECT 1 FROM detection_runs WHERE frame_id = ? LIMIT 1",
                (frame_id,),
            ).fetchone()
            if run_row is not None:
                return True
            det_row = conn.execute(
                "SELECT 1 FROM detections WHERE frame_id = ? LIMIT 1",
                (frame_id,),
            ).fetchone()
        return det_row is not None

    def get_detections_for_frame(self, frame_id: str) -> DetectionResult | None:
        """Retrieve all stored detections (including empty runs) for a frame."""
        with self._db.session() as conn:
            run_row = conn.execute(
                "SELECT * FROM detection_runs WHERE frame_id = ?",
                (frame_id,),
            ).fetchone()
            rows = conn.execute(
                "SELECT * FROM detections WHERE frame_id = ? ORDER BY id ASC",
                (frame_id,),
            ).fetchall()

        if run_row is None and not rows:
            return None

        objects = [
            DetectedObject(
                label=row["label"],
                confidence=row["confidence"],
                bbox=BoundingBox(
                    x_min=row["x_min"],
                    y_min=row["y_min"],
                    x_max=row["x_max"],
                    y_max=row["y_max"],
                ),
                detector_source=row["detector_source"],
                attributes=json.loads(row["attributes_json"]),
            )
            for row in rows
        ]
        detector_name = (
            run_row["detector_name"] if run_row is not None else rows[0]["detector_name"]
        )
        inference_ms = (
            run_row["inference_ms"] if run_row is not None else rows[0]["inference_ms"]
        )
        raw_ts = (
            run_row["detected_at"]
            if run_row is not None
            else rows[0]["detected_at"]
        )
        detected_at = (
            datetime.fromisoformat(raw_ts)
            if raw_ts
            else datetime.now(timezone.utc)
        )
        return DetectionResult(
            frame_id=frame_id,
            detector_name=detector_name,
            objects=objects,
            inference_ms=inference_ms,
            detected_at=detected_at,
        )

    def save_event(self, event: SecurityEvent) -> None:
        """Persist a SecurityEvent and synchronize its FTS5 search entry."""
        with self._db.session() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO security_events (
                    event_id, timestamp, drone_id, zone_id, frame_ids_json,
                    title, summary, severity, total_score, score_json,
                    detected_labels_json, observed_activities_json,
                    supporting_event_ids_json, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.timestamp.astimezone(timezone.utc).isoformat(),
                    event.drone_id,
                    event.zone_id,
                    json.dumps(event.frame_ids),
                    event.title,
                    event.summary,
                    event.severity.value,
                    event.score.total_score,
                    event.score.model_dump_json(),
                    json.dumps(event.detected_labels),
                    json.dumps(event.observed_activities),
                    json.dumps(event.supporting_event_ids),
                    json.dumps(event.metadata),
                ),
            )
            conn.execute(
                "DELETE FROM security_events_fts WHERE event_id = ?",
                (event.event_id,),
            )
            conn.execute(
                """
                INSERT INTO security_events_fts (
                    event_id, zone_id, title, summary, detected_labels, observed_activities
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.zone_id,
                    event.title,
                    event.summary,
                    " ".join(event.detected_labels),
                    " ".join(event.observed_activities),
                ),
            )

    def get_event(self, event_id: str) -> SecurityEvent | None:
        """Fetch a single SecurityEvent by ID."""
        with self._db.session() as conn:
            row = conn.execute(
                "SELECT * FROM security_events WHERE event_id = ?",
                (event_id,),
            ).fetchone()
        return self._row_to_event(row) if row is not None else None

    def list_events(
        self,
        *,
        zone_id: str | None = None,
        severity: SeverityLevel | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int = 50,
    ) -> list[SecurityEvent]:
        """Query historical security events with optional structured filters."""
        clauses: list[str] = []
        params: list[Any] = []

        if zone_id is not None:
            clauses.append("zone_id = ?")
            params.append(zone_id)
        if severity is not None:
            clauses.append("severity = ?")
            params.append(severity.value)
        if start_time is not None:
            clauses.append("timestamp >= ?")
            params.append(start_time.astimezone(timezone.utc).isoformat())
        if end_time is not None:
            clauses.append("timestamp <= ?")
            params.append(end_time.astimezone(timezone.utc).isoformat())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT * FROM security_events
            {where_sql}
            ORDER BY timestamp DESC
            LIMIT ?
        """
        params.append(limit)

        with self._db.session() as conn:
            rows = conn.execute(sql, params).fetchall()

        return [self._row_to_event(row) for row in rows]

    def search_events_fts(self, query: str, limit: int = 20) -> list[EventSearchHit]:
        """Search historical security events using SQLite FTS5 BM25 ranking."""
        cleaned = query.strip()
        if not cleaned:
            return []

        sql = """
            SELECT
                e.*,
                bm25(security_events_fts) AS fts_rank,
                snippet(security_events_fts, 3, '[', ']', '...', 12) AS fts_snippet
            FROM security_events_fts
            JOIN security_events e ON e.event_id = security_events_fts.event_id
            WHERE security_events_fts MATCH ?
            ORDER BY fts_rank ASC, e.timestamp DESC
            LIMIT ?
        """
        with self._db.session() as conn:
            rows = conn.execute(sql, (cleaned, limit)).fetchall()

        return [
            EventSearchHit(
                event=self._row_to_event(row),
                rank=float(row["fts_rank"]),
                snippet=row["fts_snippet"] or "",
            )
            for row in rows
        ]

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> SecurityEvent:
        """Map a SQLite row into a validated SecurityEvent model."""
        return SecurityEvent(
            event_id=row["event_id"],
            timestamp=datetime.fromisoformat(row["timestamp"]),
            drone_id=row["drone_id"],
            zone_id=row["zone_id"],
            frame_ids=json.loads(row["frame_ids_json"]),
            title=row["title"],
            summary=row["summary"],
            severity=SeverityLevel(row["severity"]),
            score=SecurityScore.model_validate_json(row["score_json"]),
            detected_labels=json.loads(row["detected_labels_json"]),
            observed_activities=json.loads(row["observed_activities_json"]),
            supporting_event_ids=json.loads(row["supporting_event_ids_json"]),
            metadata=json.loads(row["metadata_json"]),
        )
