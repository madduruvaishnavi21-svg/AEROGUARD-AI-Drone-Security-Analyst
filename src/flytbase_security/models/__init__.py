"""Pydantic domain models for AEROGUARD AI."""

from flytbase_security.models.detection import (
    BoundingBox,
    DetectedObject,
    DetectionResult,
    VisualReasoningResult,
)
from flytbase_security.models.event import (
    EventSearchHit,
    ScoringReason,
    SecurityEvent,
    SecurityScore,
    SeverityLevel,
)
from flytbase_security.models.frame import FrameRecord, ImageMetadata, LoadedFrame
from flytbase_security.models.telemetry import DroneTelemetry, GeoCoordinate

__all__ = [
    "BoundingBox",
    "DetectedObject",
    "DetectionResult",
    "DroneTelemetry",
    "EventSearchHit",
    "FrameRecord",
    "GeoCoordinate",
    "ImageMetadata",
    "LoadedFrame",
    "ScoringReason",
    "SecurityEvent",
    "SecurityScore",
    "SeverityLevel",
    "VisualReasoningResult",
]
