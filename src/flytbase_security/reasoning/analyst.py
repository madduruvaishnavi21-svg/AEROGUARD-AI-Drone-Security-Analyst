"""Offline security incident reasoning, recommendations, and SQLite retrieval."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from flytbase_security.ai.interfaces import ObjectDetector, VisualReasoner
from flytbase_security.ai.offline_reasoner import OfflineSecurityReasoner
from flytbase_security.config import IngestionConfig, ScoringConfig, ZonesConfig
from flytbase_security.ingestion.loader import FrameLoader
from flytbase_security.models.event import (
    EventSearchHit,
    SecurityEvent,
    SeverityLevel,
)
from flytbase_security.pipeline.processor import SecurityPipeline
from flytbase_security.reasoning.models import (
    HistoricalQueryResult,
    IncidentRecommendation,
    IncidentReport,
)
from flytbase_security.scoring.rules import RuleBasedSecurityScorer
from flytbase_security.simulation.models import SimulationManifest
from flytbase_security.storage.repository import SecurityRepository

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "at",
        "by",
        "for",
        "from",
        "happened",
        "in",
        "is",
        "it",
        "near",
        "of",
        "on",
        "or",
        "show",
        "the",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
    }
)


class SecurityAnalystError(ValueError):
    """Raised when analyst query parameters or dataset inputs are invalid."""


class SecurityAnalystService:
    """Provides explainable incident summaries, recommendations, and SQLite Q&A."""

    def __init__(
        self,
        *,
        repository: SecurityRepository,
        scoring_config: ScoringConfig | None = None,
        zones_config: ZonesConfig | None = None,
        ingestion_config: IngestionConfig | None = None,
    ) -> None:
        self._repository = repository
        self._scoring = scoring_config or ScoringConfig()
        self._zones = zones_config or ZonesConfig()
        self._ingestion = ingestion_config or IngestionConfig()

    def recommend_actions(self, event: SecurityEvent) -> list[IncidentRecommendation]:
        """Derive deterministic, rule-grounded operator recommendations for an event."""
        reason_ids = {reason.rule_id for reason in event.score.reasons}
        recommendations: list[IncidentRecommendation] = []

        if "RESTRICTED_ZONE_ACTIVITY" in reason_ids:
            recommendations.append(
                IncidentRecommendation(
                    priority="escalate",
                    action=(
                        f"Dispatch security patrol to verify restricted zone '{event.zone_id}' "
                        "and confirm whether personnel/vehicle authorization exists."
                    ),
                    rationale="Activity occurred inside a configured restricted zone.",
                    rule_ids=["RESTRICTED_ZONE_ACTIVITY"],
                )
            )

        if "AFTER_HOURS_ACTIVITY" in reason_ids:
            recommendations.append(
                IncidentRecommendation(
                    priority="dispatch",
                    action=(
                        f"Review live camera/drone feed for '{event.zone_id}' and log "
                        "after-hours access verification."
                    ),
                    rationale="Activity was observed during the after-hours UTC window.",
                    rule_ids=["AFTER_HOURS_ACTIVITY"],
                )
            )

        if "RECENT_ZONE_CORRELATION" in reason_ids:
            recommendations.append(
                IncidentRecommendation(
                    priority="dispatch",
                    action=(
                        f"Inspect recurring activity in '{event.zone_id}' across linked "
                        f"prior events: {', '.join(event.supporting_event_ids)}."
                    ),
                    rationale="Multiple consecutive or recent events occurred in the same zone.",
                    rule_ids=["RECENT_ZONE_CORRELATION"],
                )
            )

        if "PERSON_DETECTED" in reason_ids and "RESTRICTED_ZONE_ACTIVITY" not in reason_ids:
            recommendations.append(
                IncidentRecommendation(
                    priority="monitor" if event.severity in {SeverityLevel.INFO, SeverityLevel.LOW} else "dispatch",
                    action=f"Verify identity/authorization of person observed in '{event.zone_id}'.",
                    rationale="Person detected above confidence threshold.",
                    rule_ids=["PERSON_DETECTED"],
                )
            )

        if "VEHICLE_DETECTED" in reason_ids:
            recommendations.append(
                IncidentRecommendation(
                    priority="monitor",
                    action=f"Confirm vehicle gate log or delivery schedule for '{event.zone_id}'.",
                    rationale="Vehicle detected in surveillance frame.",
                    rule_ids=["VEHICLE_DETECTED"],
                )
            )

        if not recommendations:
            if event.severity in {SeverityLevel.HIGH, SeverityLevel.CRITICAL}:
                recommendations.append(
                    IncidentRecommendation(
                        priority="escalate",
                        action=f"Escalate '{event.event_id}' in '{event.zone_id}' for immediate operator review.",
                        rationale=f"Event reached {event.severity.value} severity (score {event.score.total_score}/100).",
                        rule_ids=sorted(reason_ids),
                    )
                )
            else:
                recommendations.append(
                    IncidentRecommendation(
                        priority="routine",
                        action=f"Log routine check for '{event.zone_id}' and continue scheduled patrol.",
                        rationale="No elevated risk rules triggered.",
                        rule_ids=sorted(reason_ids),
                    )
                )

        return recommendations

    def build_incident_report(self, event: SecurityEvent) -> IncidentReport:
        """Assemble a complete explainable IncidentReport from a SecurityEvent."""
        recommendations = self.recommend_actions(event)
        reasons_text = (
            "; ".join(
                f"{r.rule_id} (+{r.points}): {r.description}"
                for r in event.score.reasons
            )
            if event.score.reasons
            else "No risk rules triggered."
        )
        history_text = (
            f" Correlated history: {', '.join(event.supporting_event_ids)}."
            if event.supporting_event_ids
            else " No prior correlated events in this zone."
        )
        narrative = (
            f"Event {event.event_id} in zone '{event.zone_id}' at "
            f"{event.timestamp.isoformat()} scored {event.score.total_score}/100 "
            f"({event.severity.value.upper()}). Summary: {event.summary} "
            f"Risk factors: {reasons_text}{history_text}"
        )

        return IncidentReport(
            event=event,
            risk_breakdown=list(event.score.reasons),
            recommendations=recommendations,
            historical_context_ids=list(event.supporting_event_ids),
            narrative_summary=narrative,
        )

    def answer_query(
        self,
        query: str,
        *,
        zone_id: str | None = None,
        severity: SeverityLevel | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int = 10,
    ) -> HistoricalQueryResult:
        """Answer a security analyst query strictly from stored SQLite events."""
        if limit < 1:
            raise SecurityAnalystError("limit must be >= 1")
        if start_time is not None and end_time is not None and start_time > end_time:
            raise SecurityAnalystError("start_time must be <= end_time")

        fts_query = self._build_safe_fts_query(query)
        fts_hits: list[EventSearchHit] = []
        missing_notes: list[str] = []

        if fts_query:
            raw_hits = self._repository.search_events_fts(fts_query, limit=limit * 3)
            for hit in raw_hits:
                if self._matches_filters(
                    hit.event,
                    zone_id=zone_id,
                    severity=severity,
                    start_time=start_time,
                    end_time=end_time,
                ):
                    fts_hits.append(hit)
                if len(fts_hits) >= limit:
                    break
            matched_events = [hit.event for hit in fts_hits]
        else:
            if query.strip():
                missing_notes.append(
                    "Query contained no searchable keywords; applied structured SQL filters only."
                )
            matched_events = self._repository.list_events(
                zone_id=zone_id,
                severity=severity,
                start_time=start_time,
                end_time=end_time,
                limit=limit,
            )

        if not matched_events and fts_query and (zone_id or severity or start_time or end_time):
            fallback = self._repository.list_events(
                zone_id=zone_id,
                severity=severity,
                start_time=start_time,
                end_time=end_time,
                limit=limit,
            )
            if fallback:
                matched_events = fallback
                missing_notes.append(
                    "No FTS keyword match; fell back to structured SQL filters (zone/severity/time)."
                )

        if not matched_events:
            missing_notes.append(
                "No matching historical security events found in SQLite."
            )
            return HistoricalQueryResult(
                query=query,
                zone_id=zone_id,
                severity=severity,
                matched_events=[],
                fts_hits=[],
                summary=(
                    "No matching historical security events were found in SQLite "
                    f"for query '{query.strip()}'."
                ),
                recommendations=[
                    IncidentRecommendation(
                        priority="monitor",
                        action="Broaden search keywords or verify patrol ingestion for the requested window.",
                        rationale="Historical query returned zero stored events.",
                        rule_ids=[],
                    )
                ],
                missing_context_notes=missing_notes,
            )

        severity_order = {
            SeverityLevel.INFO: 0,
            SeverityLevel.LOW: 1,
            SeverityLevel.MEDIUM: 2,
            SeverityLevel.HIGH: 3,
            SeverityLevel.CRITICAL: 4,
        }
        highest_event = max(
            matched_events,
            key=lambda evt: (severity_order[evt.severity], evt.score.total_score),
        )
        recommendations = self.recommend_actions(highest_event)

        cited_lines = [
            f"{evt.event_id} [{evt.severity.value.upper()} {evt.score.total_score}/100] "
            f"zone={evt.zone_id} ts={evt.timestamp.isoformat()}: {evt.summary}"
            for evt in matched_events[:5]
        ]
        summary = (
            f"Found {len(matched_events)} historical event(s). "
            f"Highest severity: {highest_event.severity.value.upper()} "
            f"({highest_event.event_id}). Top matches: " + " | ".join(cited_lines)
        )

        return HistoricalQueryResult(
            query=query,
            zone_id=zone_id,
            severity=severity,
            matched_events=matched_events,
            fts_hits=fts_hits,
            summary=summary,
            recommendations=recommendations,
            missing_context_notes=missing_notes,
        )

    def analyze_simulated_dataset(
        self,
        dataset_path: str | Path,
        *,
        detector: ObjectDetector,
        reasoner: VisualReasoner | None = None,
    ) -> list[IncidentReport]:
        """Run SecurityPipeline over a Phase 2 simulated dataset and return IncidentReports."""
        path = Path(dataset_path)
        manifest_path = path / "manifest.json" if path.is_dir() else path
        if not manifest_path.is_file():
            raise SecurityAnalystError(f"Simulation manifest not found: {manifest_path}")

        dataset_root = manifest_path.parent
        try:
            manifest = SimulationManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
        except Exception as exc:
            raise SecurityAnalystError(
                f"Invalid simulation manifest at {manifest_path}: {exc}"
            ) from exc

        active_reasoner = reasoner or OfflineSecurityReasoner(
            scoring_config=self._scoring,
            zones_config=self._zones,
        )
        pipeline = SecurityPipeline(
            loader=FrameLoader(self._ingestion),
            detector=detector,
            reasoner=active_reasoner,
            scorer=RuleBasedSecurityScorer(
                scoring_config=self._scoring,
                zones_config=self._zones,
            ),
            repository=self._repository,
        )

        ordered_entries = sorted(
            manifest.entries,
            key=lambda e: (e.timestamp, e.index),
        )
        reports: list[IncidentReport] = []
        for entry in ordered_entries:
            event = pipeline.process_frame(
                dataset_root / entry.image_rel_path,
                dataset_root / entry.telemetry_rel_path,
            )
            reports.append(self.build_incident_report(event))
        return reports

    @staticmethod
    def _build_safe_fts_query(raw_query: str) -> str:
        tokens = re.findall(r"[A-Za-z0-9_]+", raw_query.lower())
        meaningful = [tok for tok in tokens if len(tok) >= 2 and tok not in _STOP_WORDS]
        if not meaningful:
            meaningful = [tok for tok in tokens if len(tok) >= 2]
        if not meaningful:
            return ""
        # Quote every token so FTS5 reserved keywords/operators never cause syntax errors.
        return " OR ".join(f'"{tok}"' for tok in dict.fromkeys(meaningful))

    @staticmethod
    def _matches_filters(
        event: SecurityEvent,
        *,
        zone_id: str | None,
        severity: SeverityLevel | None,
        start_time: datetime | None,
        end_time: datetime | None,
    ) -> bool:
        if zone_id is not None and event.zone_id != zone_id:
            return False
        if severity is not None and event.severity != severity:
            return False
        if start_time is not None and event.timestamp < start_time:
            return False
        if end_time is not None and event.timestamp > end_time:
            return False
        return True
