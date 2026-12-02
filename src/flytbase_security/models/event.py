"""Security scoring, event persistence, and FTS search result schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class SeverityLevel(str, Enum):
    """Discrete security severity levels."""

    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ScoringReason(BaseModel):
    """Explainable contribution from one deterministic security rule."""

    rule_id: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    points: int = Field(..., ge=0)
    evidence: list[str] = Field(default_factory=list)


class SecurityScore(BaseModel):
    """Deterministic risk score with explainable reasons and supporting IDs."""

    total_score: int = Field(..., ge=0, le=100)
    severity: SeverityLevel
    reasons: list[ScoringReason] = Field(default_factory=list)
    supporting_event_ids: list[str] = Field(default_factory=list)


class SecurityEvent(BaseModel):
    """Persisted contextual security event derived from frame analysis."""

    event_id: str = Field(default_factory=lambda: f"evt_{uuid4().hex[:12]}")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    drone_id: str = Field(..., min_length=1)
    zone_id: str = Field(..., min_length=1)
    frame_ids: list[str] = Field(..., min_length=1)
    title: str = Field(..., min_length=1, max_length=200)
    summary: str = Field(..., min_length=1)
    severity: SeverityLevel
    score: SecurityScore
    detected_labels: list[str] = Field(default_factory=list)
    observed_activities: list[str] = Field(default_factory=list)
    supporting_event_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EventSearchHit(BaseModel):
    """Single full-text search match returned by SQLite FTS5."""

    event: SecurityEvent
    rank: float
    snippet: str = ""
