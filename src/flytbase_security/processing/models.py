"""Pydantic schemas for video ingestion, image preprocessing, sync, and indexing."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from flytbase_security.models.frame import FrameRecord, ImageMetadata
from flytbase_security.models.telemetry import DroneTelemetry


class ExtractedVideoFrame(BaseModel):
    """Single frame sampled from a video file prior to telemetry sync."""

    source_video_path: str = Field(..., min_length=1)
    frame_index: int = Field(..., ge=0)
    timestamp: datetime
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    fps: float = Field(..., gt=0.0)
    mime_type: str = Field(default="image/jpeg", min_length=1)
    image_bytes: bytes = Field(..., min_length=1)

    @field_validator("timestamp")
    @classmethod
    def ensure_utc_timestamp(cls, value: datetime) -> datetime:
        """Normalize timestamps to UTC."""
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


class ImagePreprocessingOptions(BaseModel):
    """Non-destructive resizing and encoding options for surveillance frames."""

    target_width: int | None = Field(default=640, ge=64, le=3840)
    target_height: int | None = Field(default=360, ge=64, le=2160)
    preserve_aspect_ratio: bool = True
    jpeg_quality: int = Field(default=90, ge=1, le=100)


class ProcessedFrame(BaseModel):
    """Preprocessed frame paired with preserved original metadata and telemetry."""

    frame_id: str = Field(..., min_length=1)
    source_path: str = Field(..., min_length=1)
    telemetry: DroneTelemetry
    original_image: ImageMetadata
    processed_image: ImageMetadata
    processed_bytes: bytes = Field(..., min_length=1)
    is_synthetic: bool = False
    preprocessing_applied: dict[str, Any] = Field(default_factory=dict)


class TelemetrySyncMatch(BaseModel):
    """Frame matched to its nearest valid DroneTelemetry record within tolerance."""

    extracted_frame: ExtractedVideoFrame
    telemetry: DroneTelemetry
    delta_seconds: float = Field(..., ge=0.0)


class UnmatchedFrameReport(BaseModel):
    """Explicit report for a frame lacking telemetry within tolerance."""

    source_video_path: str = Field(..., min_length=1)
    frame_index: int = Field(..., ge=0)
    frame_timestamp: datetime
    nearest_delta_seconds: float | None = Field(default=None, ge=0.0)
    reason: str = Field(..., min_length=1)


class TelemetrySyncResult(BaseModel):
    """Batch output of timestamp-based telemetry synchronization."""

    matched: list[TelemetrySyncMatch] = Field(default_factory=list)
    unmatched: list[UnmatchedFrameReport] = Field(default_factory=list)


class IndexedFrameOutcome(BaseModel):
    """Result of indexing a single processed frame into SQLite."""

    frame_id: str = Field(..., min_length=1)
    status: Literal["indexed", "skipped_duplicate"]
    record: FrameRecord
    is_synthetic: bool = False
    cumulative_dwell_seconds: int | None = Field(default=None, ge=0)


class ProcessingBatchReport(BaseModel):
    """Summary report for processing a video stream or Phase 2 dataset."""

    source: str = Field(..., min_length=1)
    scenario: str | None = None
    total_frames: int = Field(..., ge=0)
    indexed_count: int = Field(..., ge=0)
    skipped_duplicate_count: int = Field(..., ge=0)
    unmatched_count: int = Field(..., ge=0)
    dwell_verified: bool | None = None
    outcomes: list[IndexedFrameOutcome] = Field(default_factory=list)
    unmatched: list[UnmatchedFrameReport] = Field(default_factory=list)
