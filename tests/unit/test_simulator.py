"""Unit tests for deterministic drone patrol simulation and dataset output."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest

from flytbase_security.config import ScoringConfig, ZonesConfig
from flytbase_security.ingestion.loader import FrameLoader
from flytbase_security.models.detection import BoundingBox, DetectedObject
from flytbase_security.pipeline.processor import SecurityPipeline
from flytbase_security.scoring.rules import RuleBasedSecurityScorer
from flytbase_security.simulation.cli import main as sim_cli_main
from flytbase_security.simulation.models import ScenarioName, SimulationConfig
from flytbase_security.simulation.simulator import DronePatrolSimulator
from flytbase_security.storage.repository import SecurityRepository


@pytest.mark.parametrize("scenario", list(ScenarioName))
def test_all_scenarios_generate_valid_telemetry_and_frames(
    tmp_path: Path,
    scenario: ScenarioName,
) -> None:
    """Every scenario produces unique frame IDs, valid telemetry, and JPEG frames."""
    out_dir = tmp_path / scenario.value
    config = SimulationConfig(
        scenario=scenario,
        seed=7,
        drone_id="drone-sim-01",
        num_frames=5,
        step_seconds=15,
        output_dir=out_dir,
    )
    manifest = DronePatrolSimulator().run(config)

    assert manifest.frame_count == 5
    assert len(manifest.entries) == 5
    assert "NOT REAL CAMERA FOOTAGE" in manifest.synthetic_disclaimer

    frame_ids = [entry.frame_id for entry in manifest.entries]
    assert len(set(frame_ids)) == 5

    loader = FrameLoader()
    prev_ts = None
    for idx, entry in enumerate(manifest.entries):
        image_path = out_dir / entry.image_rel_path
        telemetry_path = out_dir / entry.telemetry_rel_path
        assert image_path.is_file()
        assert telemetry_path.is_file()

        loaded = loader.load_frame(image_path, telemetry_path)
        t = loaded.telemetry

        assert t.frame_id == entry.frame_id
        assert t.drone_id == "drone-sim-01"
        assert t.zone_id == entry.zone_id
        assert t.location is not None
        assert t.altitude_m is not None and t.altitude_m > 0
        assert t.speed_mps is not None and t.speed_mps >= 0
        assert t.heading_deg is not None and 0.0 <= t.heading_deg < 360.0
        assert t.metadata["synthetic"] is True
        assert loaded.record.image.mime_type == "image/jpeg"

        if prev_ts is not None:
            assert t.timestamp - prev_ts == timedelta(seconds=15)
        prev_ts = t.timestamp

        if scenario == ScenarioName.NORMAL_PATROL:
            expected_zones = ["main_gate", "parking_area", "warehouse", "restricted_perimeter"]
            assert t.zone_id == expected_zones[idx % len(expected_zones)]
        elif scenario == ScenarioName.VEHICLE_ARRIVING_MAIN_GATE:
            assert t.zone_id == "main_gate"
        elif scenario == ScenarioName.PERSON_ENTERING_RESTRICTED_AREA:
            assert t.zone_id == "restricted_perimeter"
        elif scenario == ScenarioName.PERSON_LOITERING_MAIN_GATE:
            assert t.zone_id == "main_gate"
            assert t.metadata["dwell_seconds"] == idx * 15
        elif scenario == ScenarioName.NIGHT_SUSPICIOUS_ACTIVITY:
            assert t.timestamp.hour == 23
            assert t.metadata["lighting"] == "night"


def test_simulation_reproducibility_by_seed(tmp_path: Path) -> None:
    """Identical seeds yield identical telemetry; different seeds diverge."""
    sim = DronePatrolSimulator()

    run_a = sim.run(
        SimulationConfig(
            scenario=ScenarioName.PERSON_LOITERING_MAIN_GATE,
            seed=123,
            num_frames=3,
            output_dir=tmp_path / "run_a",
        )
    )
    run_b = sim.run(
        SimulationConfig(
            scenario=ScenarioName.PERSON_LOITERING_MAIN_GATE,
            seed=123,
            num_frames=3,
            output_dir=tmp_path / "run_b",
        )
    )
    run_c = sim.run(
        SimulationConfig(
            scenario=ScenarioName.PERSON_LOITERING_MAIN_GATE,
            seed=999,
            num_frames=3,
            output_dir=tmp_path / "run_c",
        )
    )

    for entry_a, entry_b in zip(run_a.entries, run_b.entries):
        tel_a = (tmp_path / "run_a" / entry_a.telemetry_rel_path).read_text(encoding="utf-8")
        tel_b = (tmp_path / "run_b" / entry_b.telemetry_rel_path).read_text(encoding="utf-8")
        assert tel_a == tel_b
        assert entry_a.image_metadata.sha256 == entry_b.image_metadata.sha256

    tel_a0 = json.loads(
        (tmp_path / "run_a" / run_a.entries[0].telemetry_rel_path).read_text(encoding="utf-8")
    )
    tel_c0 = json.loads(
        (tmp_path / "run_c" / run_c.entries[0].telemetry_rel_path).read_text(encoding="utf-8")
    )
    assert tel_a0["frame_id"] != tel_c0["frame_id"]
    assert tel_a0["location"] != tel_c0["location"]


def test_simulated_dataset_feeds_phase1_security_pipeline(
    tmp_path: Path,
    repository: SecurityRepository,
    mock_detector_factory,
    mock_reasoner_factory,
) -> None:
    """Generated datasets are directly consumable by Phase 1 SecurityPipeline."""
    out_dir = tmp_path / "night_run"
    manifest = DronePatrolSimulator().run(
        SimulationConfig(
            scenario=ScenarioName.NIGHT_SUSPICIOUS_ACTIVITY,
            seed=42,
            num_frames=2,
            output_dir=out_dir,
        )
    )

    person_det = DetectedObject(
        label="person",
        confidence=0.91,
        bbox=BoundingBox(x_min=0.4, y_min=0.5, x_max=0.5, y_max=0.7),
    )
    pipeline = SecurityPipeline(
        loader=FrameLoader(),
        detector=mock_detector_factory(objects=[person_det]),
        reasoner=mock_reasoner_factory(
            summary="After-hours person spotted near restricted perimeter.",
            activities=["moving along fence"],
            risk_cues=["after_hours_perimeter"],
        ),
        scorer=RuleBasedSecurityScorer(
            scoring_config=ScoringConfig(),
            zones_config=ZonesConfig(restricted_zones=["restricted_perimeter"]),
        ),
        repository=repository,
    )

    events = [
        pipeline.process_frame(
            out_dir / entry.image_rel_path,
            out_dir / entry.telemetry_rel_path,
        )
        for entry in manifest.entries
    ]

    assert len(events) == 2
    assert events[1].zone_id == "restricted_perimeter"
    assert repository.get_frame(events[1].frame_ids[0]) is not None
    assert len(repository.search_events_fts("perimeter")) == 2


def test_simulator_cli_list_and_generate(tmp_path: Path, capsys) -> None:
    """Simulator CLI lists scenarios and generates/inspects datasets."""
    exit_list = sim_cli_main(["--list-scenarios"])
    assert exit_list == 0
    captured_list = capsys.readouterr().out
    assert "restricted_perimeter" in captured_list
    assert "night_suspicious_activity" in captured_list

    out_dir = tmp_path / "cli_run"
    exit_run = sim_cli_main(
        [
            "--scenario",
            "vehicle_arriving_main_gate",
            "--seed",
            "11",
            "--frames",
            "3",
            "--output-dir",
            str(out_dir),
            "--inspect",
        ]
    )
    assert exit_run == 0
    captured_run = capsys.readouterr().out
    assert "Sample telemetry (frame 0):" in captured_run
    assert (out_dir / "manifest.json").is_file()
