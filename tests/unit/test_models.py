"""Unit tests for Pydantic domain schemas."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from flytbase_security.models.detection import BoundingBox, DetectedObject, DetectionResult
from flytbase_security.models.telemetry import DroneTelemetry, GeoCoordinate


def test_telemetry_normalizes_timestamps_to_utc() -> None:
    """Naive and offset timestamps are normalized to UTC."""
    naive = DroneTelemetry(
        drone_id="drone-1",
        zone_id="zone-a",
        timestamp=datetime(2026, 12, 2, 10, 0, 0),
    )
    assert naive.timestamp.tzinfo == timezone.utc

    ist_tz = timezone(timedelta(hours=5, minutes=30))
    aware = DroneTelemetry(
        drone_id="drone-1",
        zone_id="zone-a",
        timestamp=datetime(2026, 12, 2, 15, 30, 0, tzinfo=ist_tz),
    )
    assert aware.timestamp.tzinfo == timezone.utc
    assert aware.timestamp.hour == 10


def test_geocoordinate_rejects_out_of_bounds() -> None:
    """Out-of-range latitude/longitude raises ValidationError."""
    with pytest.raises(ValidationError):
        GeoCoordinate(latitude=95.0, longitude=0.0)

    with pytest.raises(ValidationError):
        GeoCoordinate(latitude=0.0, longitude=-181.0)


def test_bounding_box_enforces_positive_area() -> None:
    """BoundingBox requires x_min < x_max and y_min < y_max."""
    box = BoundingBox(x_min=0.1, y_min=0.2, x_max=0.5, y_max=0.8)
    assert box.x_max > box.x_min

    with pytest.raises(ValidationError):
        BoundingBox(x_min=0.6, y_min=0.2, x_max=0.5, y_max=0.8)

    with pytest.raises(ValidationError):
        BoundingBox(x_min=0.1, y_min=0.5, x_max=0.5, y_max=0.5)


def test_detection_result_validates_confidence() -> None:
    """Confidence must be within [0.0, 1.0]."""
    with pytest.raises(ValidationError):
        DetectedObject(
            label="person",
            confidence=1.2,
            bbox=BoundingBox(x_min=0.1, y_min=0.1, x_max=0.2, y_max=0.2),
        )

    result = DetectionResult(frame_id="frm_1", detector_name="yolo", objects=[])
    assert result.objects == []
