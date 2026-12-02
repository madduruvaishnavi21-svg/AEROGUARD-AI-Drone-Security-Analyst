"""Unified video stream and Phase 2 simulated dataset processing orchestrator."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Sequence

from flytbase_security.config import ProcessingConfig
from flytbase_security.models.telemetry import DroneTelemetry
from flytbase_security.processing.frame_indexer import FrameIndexer
from flytbase_security.processing.image_processor import ImageProcessor
from flytbase_security.processing.models import (
    ImagePreprocessingOptions,
    IndexedFrameOutcome,
    ProcessingBatchReport,
)
from flytbase_security.processing.telemetry_sync import TelemetrySynchronizer
from flytbase_security.processing.video_ingestor import VideoIngestor
from flytbase_security.simulation.models import ScenarioName, SimulationManifest
from flytbase_security.storage.repository import SecurityRepository


class DatasetProcessingError(ValueError):
    """Raised when a Phase 2 simulated dataset cannot be loaded or validated."""


class MediaProcessingPipeline:
    """Prepares video or Phase 2 simulated frames with synced telemetry in SQLite."""

    def __init__(
        self,
        *,
        repository: SecurityRepository,
        config: ProcessingConfig | None = None,
        video_ingestor: VideoIngestor | None = None,
        image_processor: ImageProcessor | None = None,
        synchronizer: TelemetrySynchronizer | None = None,
        indexer: FrameIndexer | None = None,
    ) -> None:
        self._config = config or ProcessingConfig()
        self._repository = repository
        self._video_ingestor = video_ingestor or VideoIngestor(self._config)
        self._image_processor = image_processor or ImageProcessor(
            processing_config=self._config
        )
        self._synchronizer = synchronizer or TelemetrySynchronizer(
            max_tolerance_seconds=self._config.max_sync_tolerance_seconds
        )
        self._indexer = indexer or FrameIndexer(repository)

    def process_video(
        self,
        video_path: str | Path,
        telemetry_records: Sequence[DroneTelemetry],
        *,
        sample_interval_seconds: float | None = None,
        sample_every_n_frames: int | None = None,
        start_time: datetime | None = None,
        options: ImagePreprocessingOptions | None = None,
        strict_sync: bool = False,
    ) -> ProcessingBatchReport:
        """Extract frames from video, sync to telemetry, preprocess, and index."""
        extracted = self._video_ingestor.extract_frames(
            video_path,
            sample_interval_seconds=sample_interval_seconds,
            sample_every_n_frames=sample_every_n_frames,
            start_time=start_time,
        )
        sync_result = self._synchronizer.synchronize(
            extracted,
            telemetry_records,
            strict=strict_sync,
        )

        outcomes: list[IndexedFrameOutcome] = []
        indexed_count = 0
        skipped_count = 0

        for match in sync_result.matched:
            frame_id = self._indexer.build_video_frame_id(
                video_path,
                match.extracted_frame.frame_index,
            )
            processed = self._image_processor.process_extracted_video_frame(
                match.extracted_frame,
                match.telemetry,
                frame_id=frame_id,
                options=options,
            )
            outcome = self._indexer.index_processed_frame(processed)
            outcomes.append(outcome)
            if outcome.status == "indexed":
                indexed_count += 1
            else:
                skipped_count += 1

        return ProcessingBatchReport(
            source=str(video_path),
            scenario=None,
            total_frames=len(extracted),
            indexed_count=indexed_count,
            skipped_duplicate_count=skipped_count,
            unmatched_count=len(sync_result.unmatched),
            dwell_verified=None,
            outcomes=outcomes,
            unmatched=sync_result.unmatched,
        )

    def process_simulated_dataset(
        self,
        dataset_path: str | Path,
        *,
        options: ImagePreprocessingOptions | None = None,
    ) -> ProcessingBatchReport:
        """Process a Phase 2 simulated patrol dataset into the SQLite repository."""
        path = Path(dataset_path)
        manifest_path = path / "manifest.json" if path.is_dir() else path
        if not manifest_path.is_file():
            raise DatasetProcessingError(f"Simulation manifest not found: {manifest_path}")

        dataset_root = manifest_path.parent
        try:
            manifest = SimulationManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
        except Exception as exc:
            raise DatasetProcessingError(
                f"Invalid simulation manifest at {manifest_path}: {exc}"
            ) from exc

        ordered_entries = sorted(
            manifest.entries,
            key=lambda e: (e.timestamp, e.index),
        )

        outcomes: list[IndexedFrameOutcome] = []
        indexed_count = 0
        skipped_count = 0
        dwell_values: list[int] = []
        loitering_first_ts: datetime | None = None

        is_loitering_scenario = (
            manifest.scenario == ScenarioName.PERSON_LOITERING_MAIN_GATE
        )

        for entry in ordered_entries:
            image_path = dataset_root / entry.image_rel_path
            telemetry_path = dataset_root / entry.telemetry_rel_path
            processed = self._image_processor.process_image_file(
                image_path,
                telemetry_path,
                options=options,
            )
            if not processed.is_synthetic:
                raise DatasetProcessingError(
                    f"Simulated frame '{processed.frame_id}' is missing synthetic=True flag."
                )

            cumulative_dwell: int | None = None
            if (
                is_loitering_scenario
                or processed.telemetry.patrol_mode == "dwell_monitoring"
            ):
                if loitering_first_ts is None:
                    loitering_first_ts = processed.telemetry.timestamp
                elapsed = int(
                    round(
                        (
                            processed.telemetry.timestamp - loitering_first_ts
                        ).total_seconds()
                    )
                )
                raw_dwell = processed.telemetry.metadata.get("dwell_seconds")
                cumulative_dwell = (
                    int(raw_dwell) if raw_dwell is not None else max(0, elapsed)
                )
                if raw_dwell is not None and elapsed > 0 and cumulative_dwell < elapsed:
                    cumulative_dwell = elapsed
                dwell_values.append(cumulative_dwell)

            outcome = self._indexer.index_processed_frame(
                processed,
                cumulative_dwell_seconds=cumulative_dwell,
            )
            outcomes.append(outcome)
            if outcome.status == "indexed":
                indexed_count += 1
            else:
                skipped_count += 1

        dwell_verified: bool | None = None
        if is_loitering_scenario:
            if len(dwell_values) >= 2:
                dwell_verified = all(
                    b > a for a, b in zip(dwell_values, dwell_values[1:])
                )
                if not dwell_verified:
                    raise DatasetProcessingError(
                        "Person loitering scenario must exhibit strictly increasing "
                        f"cumulative dwell time across frames, got {dwell_values}"
                    )
            else:
                dwell_verified = len(dwell_values) == 1

        return ProcessingBatchReport(
            source=str(dataset_root),
            scenario=manifest.scenario.value,
            total_frames=len(ordered_entries),
            indexed_count=indexed_count,
            skipped_duplicate_count=skipped_count,
            unmatched_count=0,
            dwell_verified=dwell_verified,
            outcomes=outcomes,
            unmatched=[],
        )
