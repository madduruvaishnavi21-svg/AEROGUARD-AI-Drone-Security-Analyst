"""Orchestrates frame ingestion, AI interfaces, rule scoring, and persistence."""

from __future__ import annotations

from pathlib import Path

from flytbase_security.ai.interfaces import ObjectDetector, VisualReasoner
from flytbase_security.ingestion.loader import FrameLoader
from flytbase_security.models.event import SecurityEvent
from flytbase_security.models.telemetry import DroneTelemetry
from flytbase_security.scoring.rules import RuleBasedSecurityScorer
from flytbase_security.storage.repository import SecurityRepository


class SecurityPipeline:
    """Phase 1 pipeline skeleton with injectable, offline-mockable AI backends."""

    def __init__(
        self,
        *,
        loader: FrameLoader,
        detector: ObjectDetector,
        reasoner: VisualReasoner,
        scorer: RuleBasedSecurityScorer,
        repository: SecurityRepository,
        recent_context_limit: int = 5,
    ) -> None:
        self._loader = loader
        self._detector = detector
        self._reasoner = reasoner
        self._scorer = scorer
        self._repository = repository
        self._recent_context_limit = recent_context_limit

    def process_frame(
        self,
        image_path: str | Path,
        telemetry: DroneTelemetry | str | Path,
    ) -> SecurityEvent:
        """Ingest a frame, run detection + reasoning, score risk, and persist."""
        loaded_frame = self._loader.load_frame(image_path, telemetry)
        self._repository.save_frame(loaded_frame.record)

        detection_result = self._detector.detect(loaded_frame)
        self._repository.save_detections(detection_result)

        recent_events = self._repository.list_events(
            zone_id=loaded_frame.telemetry.zone_id,
            limit=self._recent_context_limit,
        )

        reasoning_result = self._reasoner.reason(
            loaded_frame,
            detection_result,
            recent_events=recent_events,
        )

        score = self._scorer.score(
            loaded_frame.telemetry,
            detection_result,
            reasoning=reasoning_result,
            recent_events=recent_events,
        )

        detected_labels = sorted({obj.label for obj in detection_result.objects})
        title = (
            f"[{score.severity.value.upper()}] {loaded_frame.telemetry.zone_id}: "
            f"{', '.join(detected_labels) if detected_labels else 'patrol check'}"
        )

        event = SecurityEvent(
            timestamp=loaded_frame.telemetry.timestamp,
            drone_id=loaded_frame.telemetry.drone_id,
            zone_id=loaded_frame.telemetry.zone_id,
            frame_ids=[loaded_frame.frame_id],
            title=title[:200],
            summary=reasoning_result.scene_summary,
            severity=score.severity,
            score=score,
            detected_labels=detected_labels,
            observed_activities=list(reasoning_result.observed_activities),
            supporting_event_ids=list(score.supporting_event_ids),
            metadata={
                "detector": detection_result.detector_name,
                "reasoner": reasoning_result.model_name,
            },
        )
        self._repository.save_event(event)
        return event
