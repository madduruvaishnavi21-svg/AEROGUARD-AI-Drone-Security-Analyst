"""Object detection and VLM visual reasoning schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class BoundingBox(BaseModel):
    """Normalized [0, 1] bounding box produced by an object detector."""

    x_min: float = Field(..., ge=0.0, le=1.0)
    y_min: float = Field(..., ge=0.0, le=1.0)
    x_max: float = Field(..., ge=0.0, le=1.0)
    y_max: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_bounds(self) -> BoundingBox:
        """Ensure box coordinates define a positive-area rectangle."""
        if self.x_min >= self.x_max:
            raise ValueError("x_min must be strictly less than x_max")
        if self.y_min >= self.y_max:
            raise ValueError("y_min must be strictly less than y_max")
        return self


class DetectedObject(BaseModel):
    """Single-frame detection from a dedicated object detector (e.g., YOLO)."""

    label: str = Field(..., min_length=1, max_length=64)
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: BoundingBox
    detector_source: str = Field(default="yolo", min_length=1, max_length=64)
    attributes: dict[str, Any] = Field(default_factory=dict)


class DetectionResult(BaseModel):
    """Output of the object detection stage for one frame."""

    frame_id: str = Field(..., min_length=1)
    detector_name: str = Field(..., min_length=1)
    objects: list[DetectedObject] = Field(default_factory=list)
    inference_ms: float | None = Field(default=None, ge=0.0)
    detected_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("detected_at")
    @classmethod
    def ensure_utc_timestamp(cls, value: datetime) -> datetime:
        """Normalize detection timestamp to UTC."""
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


class VisualReasoningResult(BaseModel):
    """Contextual scene analysis produced by a VLM (e.g., Gemini in Phase 2+).

    VLMs provide contextual visual reasoning and activity interpretation for a
    frame and recent event history; they do not provide persistent object tracking.
    """

    frame_id: str = Field(..., min_length=1)
    model_name: str = Field(..., min_length=1)
    scene_summary: str = Field(..., min_length=1)
    observed_activities: list[str] = Field(default_factory=list)
    risk_cues: list[str] = Field(default_factory=list)
    raw_metadata: dict[str, Any] = Field(default_factory=dict)
