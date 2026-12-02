"""Drone telemetry domain schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


class GeoCoordinate(BaseModel):
    """WGS-84 geographic coordinate."""

    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)


class DroneTelemetry(BaseModel):
    """Telemetry captured alongside a drone surveillance frame."""

    frame_id: str = Field(default_factory=lambda: f"frm_{uuid4().hex[:12]}")
    drone_id: str = Field(..., min_length=1, max_length=64)
    zone_id: str = Field(..., min_length=1, max_length=64)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    location: GeoCoordinate | None = None
    altitude_m: float | None = Field(default=None, ge=0.0, le=5000.0)
    speed_mps: float | None = Field(default=None, ge=0.0, le=100.0)
    heading_deg: float | None = Field(default=None, ge=0.0, lt=360.0)
    patrol_mode: str = Field(default="scheduled_patrol", min_length=1, max_length=64)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("timestamp")
    @classmethod
    def ensure_utc_timestamp(cls, value: datetime) -> datetime:
        """Normalize naive timestamps to UTC and convert aware ones to UTC."""
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
