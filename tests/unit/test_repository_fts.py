"""Unit tests for SQLite persistence and FTS5 historical search."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from flytbase_security.ingestion.loader import FrameLoader
from flytbase_security.models.detection import DetectedObject, DetectionResult
from flytbase_security.models.event import (
    ScoringReason,
    SecurityEvent,
    SecurityScore,
    SeverityLevel,
)
from flytbase_security.models.telemetry import DroneTelemetry
from flytbase_security.storage.repository import SecurityRepository


def test_save_and_retrieve_frame_and_detections(
    repository: SecurityRepository,
    sample_image_path: Path,
    sample_telemetry: DroneTelemetry,
    default_person_detection: DetectedObject,
) -> None:
    """Frames, telemetry, and detections round-trip cleanly through SQLite."""
    loaded = FrameLoader().load_frame(sample_image_path, sample_telemetry)
    repository.save_frame(loaded.record)

    fetched_frame = repository.get_frame(loaded.frame_id)
    assert fetched_frame is not None
    assert fetched_frame.telemetry.drone_id == sample_telemetry.drone_id
    assert fetched_frame.image.sha256 == loaded.record.image.sha256

    detections = DetectionResult(
        frame_id=loaded.frame_id,
        detector_name="yolo-v8-mock",
        objects=[default_person_detection],
        inference_ms=11.5,
    )
    repository.save_detections(detections)

    fetched_detections = repository.get_detections_for_frame(loaded.frame_id)
    assert fetched_detections is not None
    assert len(fetched_detections.objects) == 1
    assert fetched_detections.objects[0].label == "person"


def test_event_filtering_and_fts5_search(repository: SecurityRepository) -> None:
    """Events can be filtered deterministically and searched via SQLite FTS5."""
    t0 = datetime(2026, 12, 2, 22, 0, 0, tzinfo=timezone.utc)
    event_gate = SecurityEvent(
        event_id="evt_gate_1",
        timestamp=t0,
        drone_id="drone-1",
        zone_id="perimeter-north-gate",
        frame_ids=["frm_1"],
        title="Unauthorized person near north gate",
        summary="Person observed climbing outer fence near north gate.",
        severity=SeverityLevel.HIGH,
        score=SecurityScore(
            total_score=75,
            severity=SeverityLevel.HIGH,
            reasons=[
                ScoringReason(
                    rule_id="PERSON_DETECTED",
                    description="Person detected",
                    points=25,
                )
            ],
        ),
        detected_labels=["person"],
        observed_activities=["climbing fence"],
    )
    event_bay = SecurityEvent(
        event_id="evt_bay_1",
        timestamp=t0 + timedelta(minutes=15),
        drone_id="drone-2",
        zone_id="loading-bay",
        frame_ids=["frm_2"],
        title="Delivery truck parked at loading bay",
        summary="White delivery truck stationary at loading dock.",
        severity=SeverityLevel.LOW,
        score=SecurityScore(total_score=20, severity=SeverityLevel.LOW),
        detected_labels=["truck"],
        observed_activities=["parked"],
    )

    repository.save_event(event_gate)
    repository.save_event(event_bay)

    high_events = repository.list_events(severity=SeverityLevel.HIGH)
    assert [e.event_id for e in high_events] == ["evt_gate_1"]

    window_events = repository.list_events(
        start_time=t0 + timedelta(minutes=5),
        end_time=t0 + timedelta(minutes=30),
    )
    assert [e.event_id for e in window_events] == ["evt_bay_1"]

    fence_hits = repository.search_events_fts("fence")
    assert len(fence_hits) == 1
    assert fence_hits[0].event.event_id == "evt_gate_1"
    assert "fence" in fence_hits[0].snippet.lower()

    truck_hits = repository.search_events_fts("delivery truck")
    assert len(truck_hits) == 1
    assert truck_hits[0].event.event_id == "evt_bay_1"

    assert repository.search_events_fts("   ") == []
