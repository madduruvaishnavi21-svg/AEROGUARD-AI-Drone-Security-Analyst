"""Pydantic models for incident reports, recommendations, and historical Q&A."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from flytbase_security.models.event import (
    EventSearchHit,
    ScoringReason,
    SecurityEvent,
    SeverityLevel,
)

RecommendationPriority = Literal["routine", "monitor", "dispatch", "escalate"]


class IncidentRecommendation(BaseModel):
    """Actionable operator recommendation derived from deterministic risk rules."""

    priority: RecommendationPriority
    action: str = Field(..., min_length=1)
    rationale: str = Field(..., min_length=1)
    rule_ids: list[str] = Field(default_factory=list)


class IncidentReport(BaseModel):
    """Explainable security incident summary with risk breakdown and actions."""

    event: SecurityEvent
    risk_breakdown: list[ScoringReason] = Field(default_factory=list)
    recommendations: list[IncidentRecommendation] = Field(default_factory=list)
    historical_context_ids: list[str] = Field(default_factory=list)
    narrative_summary: str = Field(..., min_length=1)


class HistoricalQueryResult(BaseModel):
    """Grounded answer synthesized from stored SQLite events and FTS5 hits."""

    query: str
    zone_id: str | None = None
    severity: SeverityLevel | None = None
    matched_events: list[SecurityEvent] = Field(default_factory=list)
    fts_hits: list[EventSearchHit] = Field(default_factory=list)
    summary: str = Field(..., min_length=1)
    recommendations: list[IncidentRecommendation] = Field(default_factory=list)
    missing_context_notes: list[str] = Field(default_factory=list)
