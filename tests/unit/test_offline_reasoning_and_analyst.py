"""Unit tests for OfflineSecurityReasoner and SecurityAnalystService."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from flytbase_security.ai.interfaces import VisualReasoner
from flytbase_security.ai.offline_reasoner import (
    OfflineReasoningError,
    OfflineSecurityReasoner,
)
from flytbase_security.config import ScoringConfig, ZonesConfig
from flytbase_security.ingestion.loader import FrameLoader
from flytbase_security.models.detection import (
    BoundingBox,
    DetectedObject,
    DetectionResult,
)
from flytbase_security.models.event import SeverityLevel
from flytbase_security.models.telemetry import DroneTelemetry
from flytbase_security.pipeline.processor import SecurityPipeline
from flytbase_security.reasoning.analyst import (
    SecurityAnalystError,
    SecurityAnalystService,
)
from flytbase_security.reasoning.cli import main as reasoning_cli_main
from flytbase_security.scoring.rules import RuleBasedSecurityScorer
from flytbase_security.simulation.models import ScenarioName, SimulationConfig
from flytbase_security.simulation.simulator import DronePatrolSimulator
from flytbase_security.storage.repository import SecurityRepository


def test_offline_reasoner_protocol_and_normal_activity(
    sample_image_path: Path,
) -> None:
    """Normal daytime patrol produces clear summary and routine recommendation."""
    reasoner = OfflineSecurityReasoner(
        scoring_config=ScoringConfig(),
        zones_config=ZonesConfig(restricted_zones=["restricted_perimeter"]),
    )
    assert isinstance(reasoner, VisualReasoner)

    telemetry = DroneTelemetry(
        frame_id="frm_normal_01",
        drone_id="drone-1",
        zone_id="parking_area",
        timestamp=datetime(2026, 12, 2, 14, 0, 0, tzinfo=timezone.utc),
        patrol_mode="scheduled_patrol",
    )
    loaded = FrameLoader().load_frame(sample_image_path, telemetry)
    detections = DetectionResult(
        frame_id="frm_normal_01",
        detector_name="mock-yolo",
        objects=[],
    )

    result = reasoner.reason(loaded, detections, recent_events=[])

    assert result.model_name == "offline-rule-reasoner"
    assert "routine_clear_patrol" in result.observed_activities
    assert result.risk_cues == []
    assert "gps_location_missing" in result.raw_metadata["missing_context"]
    assert "no_prior_zone_history" in result.raw_metadata["missing_context"]
    assert "no qualifying object detections" in result.scene_summary


def test_suspicious_activity_reasoning_scoring_and_recommendations(
    repository: SecurityRepository,
    sample_image_path: Path,
    default_person_detection: DetectedObject,
    mock_detector_factory,
) -> None:
    """Suspicious restricted after-hours activity yields explainable high-risk report."""
    zones_cfg = ZonesConfig(restricted_zones=["restricted_perimeter"])
    scoring_cfg = ScoringConfig()
    reasoner = OfflineSecurityReasoner(scoring_cfg, zones_cfg)
    scorer = RuleBasedSecurityScorer(scoring_cfg, zones_cfg)

    pipeline = SecurityPipeline(
        loader=FrameLoader(),
        detector=mock_detector_factory(
            objects=[
                default_person_detection,
                DetectedObject(
                    label="bus",
                    confidence=0.87,
                    bbox=BoundingBox(x_min=0.5, y_min=0.3, x_max=0.9, y_max=0.8),
                ),
            ]
        ),
        reasoner=reasoner,
        scorer=scorer,
        repository=repository,
    )

    t1 = DroneTelemetry(
        frame_id="frm_susp_01",
        drone_id="drone-alpha",
        zone_id="restricted_perimeter",
        timestamp=datetime(2026, 12, 2, 23, 30, 0, tzinfo=timezone.utc),
        patrol_mode="night_overwatch",
        metadata={"lighting": "night", "dwell_seconds": 30},
    )
    event = pipeline.process_frame(sample_image_path, t1)

    analyst = SecurityAnalystService(
        repository=repository,
        scoring_config=scoring_cfg,
        zones_config=zones_cfg,
    )
    report = analyst.build_incident_report(event)

    assert report.event.severity == SeverityLevel.CRITICAL
    rule_ids = {r.rule_id for r in report.risk_breakdown}
    assert {
        "PERSON_DETECTED",
        "VEHICLE_DETECTED",
        "RESTRICTED_ZONE_ACTIVITY",
        "AFTER_HOURS_ACTIVITY",
        "VISUAL_RISK_CUES",
    }.issubset(rule_ids)
    assert any(rec.priority == "escalate" for rec in report.recommendations)
    assert event.event_id in report.narrative_summary


def test_historical_retrieval_with_natural_language_and_missing_results(
    repository: SecurityRepository,
    sample_image_path: Path,
    default_person_detection: DetectedObject,
    mock_detector_factory,
) -> None:
    """Historical Q&A handles FTS5 punctuation, filters, and empty matches."""
    zones_cfg = ZonesConfig(restricted_zones=["restricted_perimeter"])
    scoring_cfg = ScoringConfig()
    pipeline = SecurityPipeline(
        loader=FrameLoader(),
        detector=mock_detector_factory(objects=[default_person_detection]),
        reasoner=OfflineSecurityReasoner(scoring_cfg, zones_cfg),
        scorer=RuleBasedSecurityScorer(scoring_cfg, zones_cfg),
        repository=repository,
    )
    t_gate = DroneTelemetry(
        frame_id="frm_hist_1",
        drone_id="drone-1",
        zone_id="main_gate",
        timestamp=datetime(2026, 12, 2, 18, 10, 0, tzinfo=timezone.utc),
        patrol_mode="dwell_monitoring",
        metadata={"dwell_seconds": 25},
    )
    stored_event = pipeline.process_frame(sample_image_path, t_gate)

    analyst = SecurityAnalystService(
        repository=repository,
        scoring_config=scoring_cfg,
        zones_config=zones_cfg,
    )

    # Punctuated natural-language query must not crash FTS5.
    res = analyst.answer_query("What happened at main_gate with dwell?")
    assert len(res.matched_events) == 1
    assert res.matched_events[0].event_id == stored_event.event_id
    assert stored_event.event_id in res.summary

    # Filter-only fallback when query keywords don't match text.
    fallback = analyst.answer_query("helicopter", zone_id="main_gate")
    assert len(fallback.matched_events) == 1
    assert any("Fell back" in note or "fell back" in note for note in fallback.missing_context_notes)

    # Missing history reported cleanly without fabricating incidents.
    empty = analyst.answer_query("nonexistent intruder", zone_id="warehouse")
    assert empty.matched_events == []
    assert any("No matching historical" in note for note in empty.missing_context_notes)
    assert empty.recommendations[0].priority == "monitor"


def test_reasoning_and_analyst_failure_handling(
    repository: SecurityRepository,
    sample_image_path: Path,
    sample_telemetry: DroneTelemetry,
) -> None:
    """Invalid inputs raise explicit OfflineReasoningError or SecurityAnalystError."""
    reasoner = OfflineSecurityReasoner()
    loaded = FrameLoader().load_frame(sample_image_path, sample_telemetry)
    mismatched_det = DetectionResult(
        frame_id="frm_other_id",
        detector_name="mock",
        objects=[],
    )
    with pytest.raises(OfflineReasoningError, match="Frame ID mismatch"):
        reasoner.reason(loaded, mismatched_det)

    analyst = SecurityAnalystService(repository=repository)
    with pytest.raises(SecurityAnalystError, match="limit"):
        analyst.answer_query("gate", limit=0)

    t1 = datetime(2026, 12, 2, 12, 0, 0, tzinfo=timezone.utc)
    with pytest.raises(SecurityAnalystError, match="start_time"):
        analyst.answer_query("gate", start_time=t1 + timedelta(hours=1), end_time=t1)

    with pytest.raises(SecurityAnalystError, match="Simulation manifest not found"):
        analyst.analyze_simulated_dataset(
            sample_image_path.parent / "missing_dir",
            detector=lambda x: None,  # type: ignore[arg-type]
        )


def test_reasoning_cli_analyzes_simulated_dataset_and_answers_query(
    tmp_path: Path,
    capsys,
) -> None:
    """CLI analyzes a Phase 2 dataset offline and answers SQLite FTS5 queries."""
    dataset_dir = tmp_path / "loiter_sim"
    DronePatrolSimulator().run(
        SimulationConfig(
            scenario=ScenarioName.PERSON_LOITERING_MAIN_GATE,
            seed=42,
            num_frames=3,
            step_seconds=15,
            output_dir=dataset_dir,
        )
    )
    db_path = tmp_path / "phase5_cli.db"

    rc1 = reasoning_cli_main(
        ["analyze-dataset", "--dataset", str(dataset_dir), "--db-path", str(db_path)]
    )
    assert rc1 == 0
    out1 = capsys.readouterr().out
    assert "Analyzed 3 frame(s)" in out1
    assert "main_gate" in out1

    rc2 = reasoning_cli_main(
        [
            "ask",
            "--query",
            "What happened at main_gate?",
            "--zone-id",
            "main_gate",
            "--db-path",
            str(db_path),
        ]
    )
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "Matches: 3" in out2
    assert "Recommendation" in out2
