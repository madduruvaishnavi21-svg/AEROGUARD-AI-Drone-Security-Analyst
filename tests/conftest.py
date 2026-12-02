"""Shared pytest fixtures and offline AI mocks for Phase 1 tests."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import pytest
from PIL import Image

from flytbase_security.models.detection import (
    BoundingBox,
    DetectedObject,
    DetectionResult,
    VisualReasoningResult,
)
from flytbase_security.models.event import SecurityEvent
from flytbase_security.models.frame import LoadedFrame
from flytbase_security.models.telemetry import DroneTelemetry, GeoCoordinate
from flytbase_security.storage.database import DatabaseManager
from flytbase_security.storage.repository import SecurityRepository


class MockObjectDetector:
    """Deterministic offline object detector mock (simulating YOLO output)."""

    def __init__(self, objects: list[DetectedObject] | None = None) -> None:
        self._objects = objects if objects is not None else []

    @property
    def name(self) -> str:
        return "mock-yolo-detector"

    def detect(self, frame: LoadedFrame) -> DetectionResult:
        return DetectionResult(
            frame_id=frame.frame_id,
            detector_name=self.name,
            objects=list(self._objects),
            inference_ms=4.2,
        )


class MockVisualReasoner:
    """Deterministic offline VLM visual reasoner mock (simulating Gemini output)."""

    def __init__(
        self,
        *,
        summary: str = "Routine patrol view with no anomalies.",
        activities: list[str] | None = None,
        risk_cues: list[str] | None = None,
    ) -> None:
        self._summary = summary
        self._activities = activities if activities is not None else []
        self._risk_cues = risk_cues if risk_cues is not None else []
        self.last_recent_events_count: int = 0

    @property
    def name(self) -> str:
        return "mock-vlm-reasoner"

    def reason(
        self,
        frame: LoadedFrame,
        detections: DetectionResult,
        recent_events: Sequence[SecurityEvent] = (),
    ) -> VisualReasoningResult:
        self.last_recent_events_count = len(recent_events)
        return VisualReasoningResult(
            frame_id=frame.frame_id,
            model_name=self.name,
            scene_summary=self._summary,
            observed_activities=list(self._activities),
            risk_cues=list(self._risk_cues),
            raw_metadata={"detection_count": len(detections.objects)},
        )


@pytest.fixture
def db_manager(tmp_path: Path) -> DatabaseManager:
    """Provide an initialized temporary SQLite database manager."""
    manager = DatabaseManager(tmp_path / "test_aeroguard.db")
    manager.initialize()
    return manager


@pytest.fixture
def repository(db_manager: DatabaseManager) -> SecurityRepository:
    """Provide a SecurityRepository backed by a temporary SQLite DB."""
    return SecurityRepository(db_manager)


@pytest.fixture
def sample_image_path(tmp_path: Path) -> Path:
    """Create a valid temporary JPEG surveillance image."""
    image_path = tmp_path / "patrol_frame.jpg"
    img = Image.new("RGB", (320, 240), color=(24, 60, 96))
    img.save(image_path, format="JPEG")
    return image_path


@pytest.fixture
def sample_telemetry() -> DroneTelemetry:
    """Provide deterministic DroneTelemetry for tests."""
    return DroneTelemetry(
        frame_id="frm_test_001",
        drone_id="drone-alpha-01",
        zone_id="perimeter-north-gate",
        timestamp=datetime(2026, 12, 2, 23, 15, 0, tzinfo=timezone.utc),
        location=GeoCoordinate(latitude=37.7749, longitude=-122.4194),
        altitude_m=42.5,
        heading_deg=180.0,
        patrol_mode="perimeter_sweep",
        metadata={"battery_pct": 87},
    )


@pytest.fixture
def default_person_detection() -> DetectedObject:
    """Provide a sample person detection."""
    return DetectedObject(
        label="person",
        confidence=0.92,
        bbox=BoundingBox(x_min=0.2, y_min=0.3, x_max=0.4, y_max=0.8),
        detector_source="yolo",
        attributes={"posture": "standing"},
    )


@pytest.fixture
def mock_detector_factory():
    """Factory fixture creating offline MockObjectDetector instances."""

    def _factory(objects: list[DetectedObject] | None = None) -> MockObjectDetector:
        return MockObjectDetector(objects=objects)

    return _factory


@pytest.fixture
def mock_reasoner_factory():
    """Factory fixture creating offline MockVisualReasoner instances."""

    def _factory(
        *,
        summary: str = "Routine patrol view with no anomalies.",
        activities: list[str] | None = None,
        risk_cues: list[str] | None = None,
    ) -> MockVisualReasoner:
        return MockVisualReasoner(
            summary=summary,
            activities=activities,
            risk_cues=risk_cues,
        )

    return _factory
