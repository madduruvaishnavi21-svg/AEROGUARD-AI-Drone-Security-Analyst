"""Protocol interfaces for offline-mockable object detection and VLM reasoning."""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

from flytbase_security.models.detection import DetectionResult, VisualReasoningResult
from flytbase_security.models.event import SecurityEvent
from flytbase_security.models.frame import LoadedFrame


@runtime_checkable
class ObjectDetector(Protocol):
    """Contract for frame-level object detection (e.g., YOLO in Phase 2+)."""

    @property
    def name(self) -> str:
        """Identifier of the object detector implementation."""
        ...

    def detect(self, frame: LoadedFrame) -> DetectionResult:
        """Detect objects within a single surveillance frame."""
        ...


@runtime_checkable
class VisualReasoner(Protocol):
    """Contract for VLM-based contextual visual reasoning (e.g., Gemini in Phase 2+).

    Implementations analyze a frame alongside object detections and recent zone
    context to describe scenes and activities, without claiming persistent tracking.
    """

    @property
    def name(self) -> str:
        """Identifier of the visual reasoning implementation."""
        ...

    def reason(
        self,
        frame: LoadedFrame,
        detections: DetectionResult,
        recent_events: Sequence[SecurityEvent] = (),
    ) -> VisualReasoningResult:
        """Generate contextual visual reasoning for a frame."""
        ...
