"""Duplicate-safe SQLite frame indexing for processed video and dataset frames."""

from __future__ import annotations

import hashlib
from pathlib import Path

from flytbase_security.models.frame import FrameRecord
from flytbase_security.processing.models import IndexedFrameOutcome, ProcessedFrame
from flytbase_security.storage.repository import SecurityRepository


class FrameIndexer:
    """Prepares and indexes processed FrameRecords into SecurityRepository."""

    def __init__(self, repository: SecurityRepository) -> None:
        self._repository = repository

    @staticmethod
    def build_video_frame_id(video_path: str | Path, frame_index: int) -> str:
        """Create a deterministic unique frame ID from video identity and frame index."""
        resolved = str(Path(video_path).resolve())
        digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:10]
        return f"frm_vid_{digest}_{frame_index:06d}"

    def index_processed_frame(
        self,
        processed: ProcessedFrame,
        *,
        cumulative_dwell_seconds: int | None = None,
    ) -> IndexedFrameOutcome:
        """Persist a processed frame if not already indexed in the repository."""
        existing = self._repository.get_frame(processed.frame_id)
        if existing is not None:
            return IndexedFrameOutcome(
                frame_id=existing.frame_id,
                status="skipped_duplicate",
                record=existing,
                is_synthetic=bool(existing.telemetry.metadata.get("synthetic", False)),
                cumulative_dwell_seconds=cumulative_dwell_seconds,
            )

        updated_metadata = {
            **processed.telemetry.metadata,
            "synthetic": processed.is_synthetic,
            "preprocessing": processed.preprocessing_applied,
            "processed_image_sha256": processed.processed_image.sha256,
            "processed_width": processed.processed_image.width,
            "processed_height": processed.processed_image.height,
        }
        if cumulative_dwell_seconds is not None:
            updated_metadata["cumulative_dwell_seconds"] = cumulative_dwell_seconds

        telemetry_to_store = processed.telemetry.model_copy(
            update={
                "frame_id": processed.frame_id,
                "metadata": updated_metadata,
            }
        )
        record = FrameRecord(
            frame_id=processed.frame_id,
            source_path=processed.source_path,
            telemetry=telemetry_to_store,
            image=processed.original_image,
        )
        self._repository.save_frame(record)

        return IndexedFrameOutcome(
            frame_id=record.frame_id,
            status="indexed",
            record=record,
            is_synthetic=processed.is_synthetic,
            cumulative_dwell_seconds=cumulative_dwell_seconds,
        )
