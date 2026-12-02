"""Unit tests for telemetry sync, duplicate-safe indexing, and Phase 2 integration."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest

from flytbase_security.models.detection import BoundingBox, DetectedObject, DetectionResult
from flytbase_security.models.telemetry import DroneTelemetry, GeoCoordinate
from flytbase_security.processing.cli import main as proc_cli_main
from flytbase_security.processing.dataset_processor import (
    DatasetProcessingError,
    MediaProcessingPipeline,
)
from flytbase_security.processing.models import ExtractedVideoFrame
from flytbase_security.processing.telemetry_sync import (
    TelemetrySyncError,
    TelemetrySynchronizer,
)
from flytbase_security.simulation.models import (
    ScenarioName,
    SimulationConfig,
    SimulationManifest,
)
from flytbase_security.simulation.simulator import DronePatrolSimulator
from flytbase_security.storage.repository import SecurityRepository


def _make_extracted_frame(
    ts: datetime,
    frame_index: int = 0,
    video_path: str = "patrol.avi",
) -> ExtractedVideoFrame:
    return ExtractedVideoFrame(
        source_video_path=video_path,
        frame_index=frame_index,
        timestamp=ts,
        width=320,
        height=240,
        fps=10.0,
        image_bytes=b"\xff\xd8\xff\xe0dummy-jpeg-bytes",
    )


def _write_test_avi(path: Path, num_frames: int = 20, fps: float = 10.0) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 240))
    assert writer.isOpened()
    try:
        for idx in range(num_frames):
            img = np.full((240, 320, 3), fill_value=(idx * 10) % 255, dtype=np.uint8)
            writer.write(img)
    finally:
        writer.release()
    return path


def test_telemetry_sync_matches_closest_and_preserves_fields() -> None:
    """TelemetrySynchronizer matches nearest telemetry within tolerance."""
    t0 = datetime(2026, 12, 2, 10, 0, 0, tzinfo=timezone.utc)
    frames = [
        _make_extracted_frame(t0 + timedelta(seconds=1.2), frame_index=12),
    ]
    telemetry = [
        DroneTelemetry(
            frame_id="tel_0",
            drone_id="drone-alpha",
            zone_id="main_gate",
            timestamp=t0,
            location=GeoCoordinate(latitude=37.4212, longitude=-122.0848),
            altitude_m=28.0,
            speed_mps=4.5,
            heading_deg=90.0,
        ),
        DroneTelemetry(
            frame_id="tel_1",
            drone_id="drone-alpha",
            zone_id="parking_area",
            timestamp=t0 + timedelta(seconds=1.0),
            location=GeoCoordinate(latitude=37.4217, longitude=-122.0841),
            altitude_m=32.5,
            speed_mps=5.1,
            heading_deg=145.0,
        ),
    ]

    result = TelemetrySynchronizer(max_tolerance_seconds=1.0).synchronize(
        frames, telemetry
    )

    assert len(result.matched) == 1
    assert result.unmatched == []
    match = result.matched[0]
    assert match.delta_seconds == pytest.approx(0.2, abs=1e-4)
    assert match.telemetry.zone_id == "parking_area"
    assert match.telemetry.drone_id == "drone-alpha"
    assert match.telemetry.location == GeoCoordinate(latitude=37.4217, longitude=-122.0841)
    assert match.telemetry.altitude_m == 32.5
    assert match.telemetry.speed_mps == 5.1
    assert match.telemetry.heading_deg == 145.0


def test_telemetry_sync_reports_missing_and_out_of_tolerance() -> None:
    """Missing or stale telemetry is explicitly reported, never invented."""
    t0 = datetime(2026, 12, 2, 10, 0, 0, tzinfo=timezone.utc)
    frames = [_make_extracted_frame(t0, frame_index=0)]

    empty_res = TelemetrySynchronizer(max_tolerance_seconds=2.0).synchronize(frames, [])
    assert empty_res.matched == []
    assert len(empty_res.unmatched) == 1
    assert empty_res.unmatched[0].nearest_delta_seconds is None

    stale_tel = [
        DroneTelemetry(
            drone_id="drone-1",
            zone_id="warehouse",
            timestamp=t0 + timedelta(seconds=12),
        )
    ]
    stale_res = TelemetrySynchronizer(max_tolerance_seconds=2.0).synchronize(
        frames, stale_tel
    )
    assert stale_res.matched == []
    assert len(stale_res.unmatched) == 1
    assert stale_res.unmatched[0].nearest_delta_seconds == 12.0

    with pytest.raises(TelemetrySyncError):
        TelemetrySynchronizer(max_tolerance_seconds=2.0).synchronize(
            frames, stale_tel, strict=True
        )


def test_video_processing_avoids_duplicates_and_preserves_detections(
    tmp_path: Path,
    repository: SecurityRepository,
) -> None:
    """Re-processing the same video skips duplicate records and preserves detections."""
    video_path = _write_test_avi(tmp_path / "patrol.avi", num_frames=20, fps=10.0)
    t0 = datetime(2026, 12, 2, 15, 0, 0, tzinfo=timezone.utc)
    telemetry_stream = [
        DroneTelemetry(
            frame_id=f"tel_{i}",
            drone_id="drone-vid-1",
            zone_id="warehouse",
            timestamp=t0 + timedelta(seconds=i),
            location=GeoCoordinate(latitude=37.4224, longitude=-122.0833),
            altitude_m=36.0,
            speed_mps=4.0,
            heading_deg=180.0,
        )
        for i in range(2)
    ]

    pipeline = MediaProcessingPipeline(repository=repository)
    first_report = pipeline.process_video(
        video_path,
        telemetry_stream,
        sample_interval_seconds=1.0,
        start_time=t0,
    )
    assert first_report.total_frames == 2
    assert first_report.indexed_count == 2
    assert first_report.skipped_duplicate_count == 0
    assert repository.count_frames() == 2

    # Attach a detection to frame 0 and confirm re-saving/re-indexing does not drop it.
    first_frame_id = first_report.outcomes[0].frame_id
    repository.save_detections(
        DetectionResult(
            frame_id=first_frame_id,
            detector_name="mock",
            objects=[
                DetectedObject(
                    label="person",
                    confidence=0.9,
                    bbox=BoundingBox(x_min=0.1, y_min=0.1, x_max=0.3, y_max=0.4),
                )
            ],
        )
    )

    second_report = pipeline.process_video(
        video_path,
        telemetry_stream,
        sample_interval_seconds=1.0,
        start_time=t0,
    )
    assert second_report.indexed_count == 0
    assert second_report.skipped_duplicate_count == 2
    assert repository.count_frames() == 2
    assert repository.get_detections_for_frame(first_frame_id) is not None


@pytest.mark.parametrize("scenario", list(ScenarioName))
def test_process_all_phase2_scenarios_preserves_synthetic_and_order(
    tmp_path: Path,
    repository: SecurityRepository,
    scenario: ScenarioName,
) -> None:
    """MediaProcessingPipeline processes all 5 Phase 2 scenarios cleanly."""
    dataset_dir = tmp_path / scenario.value
    DronePatrolSimulator().run(
        SimulationConfig(
            scenario=scenario,
            seed=42,
            num_frames=4,
            step_seconds=10,
            output_dir=dataset_dir,
        )
    )

    # Shuffle manifest entry order to confirm pipeline enforces chronological ordering.
    manifest_path = dataset_dir / "manifest.json"
    manifest = SimulationManifest.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )
    manifest.entries = list(reversed(manifest.entries))
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    pipeline = MediaProcessingPipeline(repository=repository)
    report = pipeline.process_simulated_dataset(dataset_dir)

    assert report.total_frames == 4
    assert report.indexed_count == 4
    assert report.skipped_duplicate_count == 0
    assert all(outcome.is_synthetic for outcome in report.outcomes)

    timestamps = [outcome.record.telemetry.timestamp for outcome in report.outcomes]
    assert timestamps == sorted(timestamps)

    if scenario == ScenarioName.PERSON_LOITERING_MAIN_GATE:
        assert report.dwell_verified is True
        dwells = [outcome.cumulative_dwell_seconds for outcome in report.outcomes]
        assert dwells == [0, 10, 20, 30]

    # Re-processing same dataset avoids duplicates.
    repeat_report = pipeline.process_simulated_dataset(dataset_dir)
    assert repeat_report.indexed_count == 0
    assert repeat_report.skipped_duplicate_count == 4


def test_loitering_fails_if_dwell_not_increasing(
    tmp_path: Path,
    repository: SecurityRepository,
) -> None:
    """Pipeline rejects loitering datasets lacking increasing cumulative dwell time."""
    dataset_dir = tmp_path / "bad_loiter"
    manifest = DronePatrolSimulator().run(
        SimulationConfig(
            scenario=ScenarioName.PERSON_LOITERING_MAIN_GATE,
            seed=5,
            num_frames=2,
            output_dir=dataset_dir,
        )
    )
    # Tamper frame 1 telemetry so dwell does not increase while timestamp equals frame 0.
    tel0_path = dataset_dir / manifest.entries[0].telemetry_rel_path
    tel1_path = dataset_dir / manifest.entries[1].telemetry_rel_path
    tel0 = DroneTelemetry.model_validate_json(tel0_path.read_text(encoding="utf-8"))
    tel1 = DroneTelemetry.model_validate_json(tel1_path.read_text(encoding="utf-8"))
    tel1_bad = tel1.model_copy(
        update={
            "timestamp": tel0.timestamp,
            "metadata": {**tel1.metadata, "dwell_seconds": 0},
        }
    )
    tel1_path.write_text(tel1_bad.model_dump_json(indent=2), encoding="utf-8")

    with pytest.raises(DatasetProcessingError, match="strictly increasing cumulative dwell"):
        MediaProcessingPipeline(repository=repository).process_simulated_dataset(
            dataset_dir
        )


def test_processing_cli_processes_phase2_dataset(
    tmp_path: Path,
    capsys,
) -> None:
    """Processing CLI indexes a generated dataset into a target SQLite DB."""
    dataset_dir = tmp_path / "sim_dataset"
    DronePatrolSimulator().run(
        SimulationConfig(
            scenario=ScenarioName.PERSON_LOITERING_MAIN_GATE,
            seed=42,
            num_frames=3,
            output_dir=dataset_dir,
        )
    )
    db_path = tmp_path / "cli_proc.db"

    exit_code = proc_cli_main(["--dataset", str(dataset_dir), "--db-path", str(db_path)])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Indexed: 3" in out
    assert "Cumulative loitering dwell verified: True" in out
