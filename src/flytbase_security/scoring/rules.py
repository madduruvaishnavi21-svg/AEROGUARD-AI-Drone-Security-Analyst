"""Deterministic rule-based security scoring with explainable reasons."""

from __future__ import annotations

from typing import Sequence

from flytbase_security.config import ScoringConfig, ZonesConfig
from flytbase_security.models.detection import DetectionResult, VisualReasoningResult
from flytbase_security.models.event import (
    ScoringReason,
    SecurityEvent,
    SecurityScore,
    SeverityLevel,
)
from flytbase_security.models.telemetry import DroneTelemetry


class RuleBasedSecurityScorer:
    """Computes explainable deterministic risk scores without LLM opacity."""

    def __init__(
        self,
        scoring_config: ScoringConfig | None = None,
        zones_config: ZonesConfig | None = None,
    ) -> None:
        self._scoring = scoring_config or ScoringConfig()
        self._zones = zones_config or ZonesConfig()

    def score(
        self,
        telemetry: DroneTelemetry,
        detections: DetectionResult,
        reasoning: VisualReasoningResult | None = None,
        recent_events: Sequence[SecurityEvent] = (),
    ) -> SecurityScore:
        """Evaluate deterministic security rules and return an explainable score."""
        reasons: list[ScoringReason] = []
        supporting_ids: list[str] = []

        qualifying = [
            obj
            for obj in detections.objects
            if obj.confidence >= self._scoring.min_detection_confidence
        ]
        person_count = sum(1 for obj in qualifying if obj.label.lower() == "person")
        vehicle_labels = [
            obj.label.lower()
            for obj in qualifying
            if obj.label.lower() in {"vehicle", "car", "truck", "van", "bus", "motorcycle"}
        ]

        if person_count > 0:
            points = 25 + (10 if person_count > 1 else 0)
            reasons.append(
                ScoringReason(
                    rule_id="PERSON_DETECTED",
                    description=f"Detected {person_count} person(s) above confidence threshold.",
                    points=points,
                    evidence=[f"frame:{telemetry.frame_id}", f"person_count:{person_count}"],
                )
            )

        if vehicle_labels:
            reasons.append(
                ScoringReason(
                    rule_id="VEHICLE_DETECTED",
                    description=f"Detected {len(vehicle_labels)} vehicle(s) in patrol frame.",
                    points=15,
                    evidence=[f"frame:{telemetry.frame_id}", *sorted(set(vehicle_labels))],
                )
            )

        has_activity_or_actor = bool(
            person_count > 0
            or vehicle_labels
            or (reasoning and (reasoning.observed_activities or reasoning.risk_cues))
        )

        if telemetry.zone_id in self._zones.restricted_zones and has_activity_or_actor:
            reasons.append(
                ScoringReason(
                    rule_id="RESTRICTED_ZONE_ACTIVITY",
                    description=f"Activity observed inside restricted zone '{telemetry.zone_id}'.",
                    points=25,
                    evidence=[f"zone:{telemetry.zone_id}"],
                )
            )

        if self._is_after_hours(telemetry.timestamp.hour) and has_activity_or_actor:
            reasons.append(
                ScoringReason(
                    rule_id="AFTER_HOURS_ACTIVITY",
                    description="Activity detected during configured after-hours UTC window.",
                    points=15,
                    evidence=[f"utc_hour:{telemetry.timestamp.hour}"],
                )
            )

        if reasoning and reasoning.risk_cues:
            cue_points = min(20, 10 * len(reasoning.risk_cues))
            reasons.append(
                ScoringReason(
                    rule_id="VISUAL_RISK_CUES",
                    description="Visual reasoning identified explicit security risk cues.",
                    points=cue_points,
                    evidence=list(reasoning.risk_cues),
                )
            )

        same_zone_recent = [
            evt for evt in recent_events if evt.zone_id == telemetry.zone_id
        ]
        if same_zone_recent and has_activity_or_actor:
            supporting_ids = [evt.event_id for evt in same_zone_recent]
            reasons.append(
                ScoringReason(
                    rule_id="RECENT_ZONE_CORRELATION",
                    description=(
                        f"Correlated with {len(same_zone_recent)} recent event(s) "
                        f"in zone '{telemetry.zone_id}'."
                    ),
                    points=15,
                    evidence=list(supporting_ids),
                )
            )

        total_score = min(100, sum(reason.points for reason in reasons))
        severity = self._map_severity(total_score)

        return SecurityScore(
            total_score=total_score,
            severity=severity,
            reasons=reasons,
            supporting_event_ids=supporting_ids,
        )

    def _is_after_hours(self, hour_utc: int) -> bool:
        """Check whether hour_utc falls inside the configured after-hours window."""
        start = self._scoring.after_hours_start_utc
        end = self._scoring.after_hours_end_utc
        if start <= end:
            return start <= hour_utc < end
        return hour_utc >= start or hour_utc < end

    def _map_severity(self, total_score: int) -> SeverityLevel:
        """Map a numeric score [0, 100] to a discrete SeverityLevel."""
        t = self._scoring.severity_thresholds
        if total_score >= t.critical:
            return SeverityLevel.CRITICAL
        if total_score >= t.high:
            return SeverityLevel.HIGH
        if total_score >= t.medium:
            return SeverityLevel.MEDIUM
        if total_score >= t.low:
            return SeverityLevel.LOW
        return SeverityLevel.INFO
