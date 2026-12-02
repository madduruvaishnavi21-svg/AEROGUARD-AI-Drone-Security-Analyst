"""Unit tests for deterministic rule-based scoring and offline pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from flytbase_security.config import ScoringConfig, ZonesConfig
from flytbase_security.ingestion.loader import FrameLoader
from flytbase_security.models.detection import (
    BoundingBox,
    DetectedObject,
    DetectionResult,
    VisualReasoningResult,
)
from flytbase_security.models.event import SeverityLevel
from flytbase_security.models.telemetry import DroneTelemetry
from flytbase_security.pipeline.processor import SecurityPipeline
from flytbase_security.scoring.rules import RuleBasedSecurityScorer
from flytbase_security.storage.repository import SecurityRepository


def test_deterministic_scoring_with_explainable_reasons(
    sample_telemetry: DroneTelemetry,
    default_person_detection: DetectedObject,
) -> None:
    """RuleBasedSecurityScorer produces transparent reasons and severity."""
    scorer = RuleBasedSecurityScorer(
        scoring_config=ScoringConfig(),
        zones_config=ZonesConfig(restricted_zones=["perimeter-north-gate"]),
    )
    detections = DetectionResult(
        frame_id=sample_telemetry.frame_id,
        detector_name="mock-yolo",
        objects=[
            default_person_detection,
            DetectedObject(
                label="truck",
                confidence=0.88,
                bbox=BoundingBox(x_min=0.5, y_min=0.4, x_max=0.9, y_max=0.9),
            ),
        ],
    )
    reasoning = VisualReasoningResult(
        frame_id=sample_telemetry.frame_id,
        model_name="mock-vlm",
        scene_summary="Person approaching stationary truck at restricted gate.",
        observed_activities=["approaching truck"],
        risk_cues=["entry_near_restricted_gate"],
    )

    score = scorer.score(sample_telemetry, detections, reasoning=reasoning)

    rule_ids = {r.rule_id for r in score.reasons}
    assert {
        "PERSON_DETECTED",
        "VEHICLE_DETECTED",
        "RESTRICTED_ZONE_ACTIVITY",
        "AFTER_HOURS_ACTIVITY",
        "VISUAL_RISK_CUES",
    }.issubset(rule_ids)
    # 25 (person) + 15 (vehicle) + 25 (restricted) + 15 (after hours) + 10 (cue) = 90
    assert score.total_score == 90
    assert score.severity == SeverityLevel.CRITICAL


def test_offline_pipeline_processes_frames_and_links_history(
    repository: SecurityRepository,
    sample_image_path: Path,
    default_person_detection: DetectedObject,
    mock_detector_factory,
    mock_reasoner_factory,
) -> None:
    """SecurityPipeline runs end-to-end offline and correlates prior zone events."""
    scorer = RuleBasedSecurityScorer(
        scoring_config=ScoringConfig(),
        zones_config=ZonesConfig(restricted_zones=["perimeter-north-gate"]),
    )
    detector = mock_detector_factory(objects=[default_person_detection])
    reasoner = mock_reasoner_factory(
        summary="Person walking near perimeter fence after hours.",
        activities=["walking near fence"],
        risk_cues=["perimeter_proximity"],
    )
    pipeline = SecurityPipeline(
        loader=FrameLoader(),
        detector=detector,
        reasoner=reasoner,
        scorer=scorer,
        repository=repository,
    )

    t1 = DroneTelemetry(
        frame_id="frm_seq_1",
        drone_id="drone-alpha-01",
        zone_id="perimeter-north-gate",
        timestamp=datetime(2026, 12, 2, 23, 10, 0, tzinfo=timezone.utc),
    )
    first_event = pipeline.process_frame(sample_image_path, t1)
    assert reasoner.last_recent_events_count == 0
    assert first_event.supporting_event_ids == []

    t2 = DroneTelemetry(
        frame_id="frm_seq_2",
        drone_id="drone-alpha-01",
        zone_id="perimeter-north-gate",
        timestamp=datetime(2026, 12, 2, 23, 12, 0, tzinfo=timezone.utc),
    )
    second_event = pipeline.process_frame(sample_image_path, t2)

    assert reasoner.last_recent_events_count == 1
    assert first_event.event_id in second_event.supporting_event_ids
    assert any(
        reason.rule_id == "RECENT_ZONE_CORRELATION"
        for reason in second_event.score.reasons
    )

    hits = repository.search_events_fts("perimeter fence")
    assert len(hits) == 2
