"""Pydantic schemas for deterministic drone patrol simulation."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from flytbase_security.models.frame import ImageMetadata
from flytbase_security.models.telemetry import GeoCoordinate


class ScenarioName(str, Enum):
    """Supported reproducible drone patrol scenarios."""

    NORMAL_PATROL = "normal_patrol"
    VEHICLE_ARRIVING_MAIN_GATE = "vehicle_arriving_main_gate"
    PERSON_ENTERING_RESTRICTED_AREA = "person_entering_restricted_area"
    PERSON_LOITERING_MAIN_GATE = "person_loitering_main_gate"
    NIGHT_SUSPICIOUS_ACTIVITY = "night_suspicious_activity"


class PropertyZoneSpec(BaseModel):
    """Fixed property security zone definition."""

    zone_id: str = Field(..., min_length=1)
    display_name: str = Field(..., min_length=1)
    center: GeoCoordinate
    radius_m: float = Field(..., gt=0.0, le=500.0)
    patrol_altitude_m: float = Field(..., ge=5.0, le=200.0)
    is_restricted: bool = False
    description: str = Field(..., min_length=1)


class SimulatedActor(BaseModel):
    """Synthetic person or vehicle placed in a simulated surveillance frame."""

    actor_id: str = Field(..., min_length=1)
    kind: Literal["person", "vehicle"]
    label: str = Field(..., min_length=1)
    norm_x: float = Field(..., ge=0.05, le=0.95)
    norm_y: float = Field(..., ge=0.15, le=0.90)
    heading_deg: float = Field(default=0.0, ge=0.0, lt=360.0)
    note: str = ""


class ScenarioStep(BaseModel):
    """Single simulation step blueprint produced by a scenario generator."""

    step_index: int = Field(..., ge=0)
    zone_id: str = Field(..., min_length=1)
    patrol_mode: str = Field(..., min_length=1)
    lighting: Literal["day", "night"] = "day"
    nominal_speed_mps: float = Field(..., ge=0.0, le=40.0)
    actors: list[SimulatedActor] = Field(default_factory=list)
    scene_note: str = Field(..., min_length=1)
    dwell_seconds: int = Field(default=0, ge=0)


class SimulationConfig(BaseModel):
    """Validated configuration for a deterministic patrol simulation run."""

    scenario: ScenarioName = ScenarioName.NORMAL_PATROL
    seed: int = Field(default=42, ge=0)
    drone_id: str = Field(default="aeroguard-drone-01", min_length=1, max_length=64)
    num_frames: int = Field(default=6, ge=1, le=200)
    step_seconds: int = Field(default=10, ge=1, le=3600)
    start_time: datetime | None = None
    image_width: int = Field(default=640, ge=320, le=1920)
    image_height: int = Field(default=360, ge=240, le=1080)
    output_dir: Path | None = None

    @field_validator("drone_id")
    @classmethod
    def validate_drone_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("drone_id cannot be blank")
        return stripped

    @field_validator("start_time")
    @classmethod
    def normalize_start_time(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


class DatasetEntry(BaseModel):
    """Single frame + telemetry pair recorded in a simulation manifest."""

    index: int = Field(..., ge=0)
    frame_id: str = Field(..., min_length=1)
    timestamp: datetime
    zone_id: str = Field(..., min_length=1)
    image_rel_path: str = Field(..., min_length=1)
    telemetry_rel_path: str = Field(..., min_length=1)
    image_metadata: ImageMetadata


class SimulationManifest(BaseModel):
    """Structured dataset manifest consumable by Phase 1 FrameLoader/SecurityPipeline."""

    run_id: str = Field(..., min_length=1)
    property_name: str = Field(..., min_length=1)
    scenario: ScenarioName
    seed: int = Field(..., ge=0)
    drone_id: str = Field(..., min_length=1)
    start_time: datetime
    step_seconds: int = Field(..., ge=1)
    frame_count: int = Field(..., ge=1)
    synthetic_disclaimer: str
    entries: list[DatasetEntry] = Field(..., min_length=1)
