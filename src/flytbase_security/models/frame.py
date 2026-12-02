"""Surveillance image frame and metadata schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

from flytbase_security.models.telemetry import DroneTelemetry


class ImageMetadata(BaseModel):
    """Validated properties of an ingested surveillance image."""

    file_name: str = Field(..., min_length=1)
    mime_type: str = Field(..., min_length=1)
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    size_bytes: int = Field(..., gt=0)
    sha256: str = Field(..., min_length=64, max_length=64)


class FrameRecord(BaseModel):
    """Persistable representation of a drone frame without raw binary payload."""

    frame_id: str = Field(..., min_length=1)
    source_path: str = Field(..., min_length=1)
    telemetry: DroneTelemetry
    image: ImageMetadata
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class LoadedFrame(BaseModel):
    """In-memory frame payload passed through ingestion and AI interfaces."""

    record: FrameRecord
    image_bytes: bytes = Field(..., min_length=1)

    @property
    def frame_id(self) -> str:
        """Return the canonical frame identifier."""
        return self.record.frame_id

    @property
    def telemetry(self) -> DroneTelemetry:
        """Return the associated drone telemetry."""
        return self.record.telemetry

    @property
    def source_path(self) -> Path:
        """Return the source path as a Path object."""
        return Path(self.record.source_path)
