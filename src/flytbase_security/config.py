"""Application configuration loaded from YAML and environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class StorageConfig(BaseModel):
    """Persistence settings for SQLite storage."""

    db_path: Path = Path("data/db/aeroguard.db")


class IngestionConfig(BaseModel):
    """Constraints applied when loading surveillance frames."""

    allowed_mime_types: list[str] = Field(
        default_factory=lambda: ["image/jpeg", "image/png", "image/webp"]
    )
    max_file_size_mb: int = Field(default=20, ge=1)


class ZonesConfig(BaseModel):
    """Patrol zone sensitivity configuration."""

    default_sensitivity: str = "standard"
    restricted_zones: list[str] = Field(default_factory=list)


class SeverityThresholds(BaseModel):
    """Score thresholds mapping deterministic scores to severity levels."""

    low: int = Field(default=20, ge=0)
    medium: int = Field(default=45, ge=0)
    high: int = Field(default=70, ge=0)
    critical: int = Field(default=90, ge=0)


class ScoringConfig(BaseModel):
    """Deterministic rule-based security scoring parameters."""

    after_hours_start_utc: int = Field(default=22, ge=0, le=23)
    after_hours_end_utc: int = Field(default=6, ge=0, le=23)
    min_detection_confidence: float = Field(default=0.45, ge=0.0, le=1.0)
    severity_thresholds: SeverityThresholds = Field(default_factory=SeverityThresholds)


class AIConfig(BaseModel):
    """Non-secret AI backend configuration."""

    detector_backend: str = "yolo"
    vlm_backend: str = "unconfigured"
    vlm_model: str | None = None


class YOLOConfig(BaseModel):
    """Configuration for Ultralytics YOLO object detection."""

    model_path: str = "models/yolo26n.pt"
    confidence_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    device: str = "auto"
    imgsz: int = Field(default=640, ge=64, le=2048)
    auto_download: bool = False
    supported_classes: list[str] = Field(
        default_factory=lambda: [
            "person",
            "car",
            "truck",
            "bus",
            "motorcycle",
            "bicycle",
        ]
    )


class SimulationDefaultsConfig(BaseModel):
    """Default parameters for deterministic drone patrol simulation."""

    default_seed: int = Field(default=42, ge=0)
    default_drone_id: str = Field(default="aeroguard-drone-01", min_length=1)
    default_step_seconds: int = Field(default=10, ge=1)
    frame_width: int = Field(default=640, ge=160, le=3840)
    frame_height: int = Field(default=360, ge=120, le=2160)
    output_root: Path = Path("data/simulated_patrols")


class ProcessingConfig(BaseModel):
    """Parameters for video ingestion, image preprocessing, and telemetry sync."""

    supported_video_extensions: list[str] = Field(
        default_factory=lambda: [".mp4", ".avi", ".mov", ".mkv"]
    )
    default_sample_interval_seconds: float = Field(default=1.0, gt=0.0)
    target_width: int | None = Field(default=640, ge=64, le=3840)
    target_height: int | None = Field(default=360, ge=64, le=2160)
    preserve_aspect_ratio: bool = True
    jpeg_quality: int = Field(default=90, ge=1, le=100)
    max_sync_tolerance_seconds: float = Field(default=5.0, ge=0.0)


class EnvOverrides(BaseSettings):
    """Environment variable overrides (never store secrets in source files)."""

    model_config = SettingsConfigDict(
        env_prefix="AEROGUARD_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    db_path: Path | None = None
    config_path: Path = Path("config/settings.yaml")


class AppSettings(BaseModel):
    """Top-level validated application settings."""

    project_name: str = "AEROGUARD AI"
    storage: StorageConfig = Field(default_factory=StorageConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    zones: ZonesConfig = Field(default_factory=ZonesConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    ai: AIConfig = Field(default_factory=AIConfig)
    yolo: YOLOConfig = Field(default_factory=YOLOConfig)
    simulation: SimulationDefaultsConfig = Field(default_factory=SimulationDefaultsConfig)
    processing: ProcessingConfig = Field(default_factory=ProcessingConfig)


def load_settings(config_path: str | Path | None = None) -> AppSettings:
    """Load settings from YAML and apply AEROGUARD_* environment overrides."""
    env = EnvOverrides()
    resolved_path = Path(config_path) if config_path is not None else env.config_path

    raw_data: dict[str, Any] = {}
    if resolved_path.exists():
        loaded = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw_data = loaded

    settings = AppSettings.model_validate(raw_data)

    # Apply explicit environment override for database path if provided.
    if env.db_path is not None:
        settings.storage.db_path = env.db_path
    elif "AEROGUARD_DB_PATH" in os.environ and os.environ["AEROGUARD_DB_PATH"].strip():
        settings.storage.db_path = Path(os.environ["AEROGUARD_DB_PATH"].strip())

    return settings
