"""Standalone YOLO detection pipeline independent of VLM visual reasoning."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Sequence

from pydantic import BaseModel, Field

from flytbase_security.ai.interfaces import ObjectDetector
from flytbase_security.ai.yolo_detector import annotate_frame_image
from flytbase_security.ingestion.loader import FrameLoader
from flytbase_security.models.detection import DetectionResult
from flytbase_security.models.frame import LoadedFrame
from flytbase_security.models.telemetry import DroneTelemetry
from flytbase_security.processing.models import ProcessedFrame
from flytbase_security.storage.repository import SecurityRepository


class DetectionRunOutcome(BaseModel):
    """Result of running object detection and SQLite persistence on one frame."""

    frame_id: str = Field(..., min_length=1)
    status: Literal["detected", "skipped_duplicate"]
    result: DetectionResult
    annotated_path: str | None = None


class DetectionPipeline:
    """Runs ObjectDetector over frames independently from Gemini VLM reasoning."""

    def __init__(
        self,
        *,
        detector: ObjectDetector,
        repository: SecurityRepository,
        loader: FrameLoader | None = None,
    ) -> None:
        self._detector = detector
        self._repository = repository
        self._loader = loader or FrameLoader()

    def detect_frame(
        self,
        frame: LoadedFrame | ProcessedFrame,
        *,
        force: bool = False,
        annotate_dir: str | Path | None = None,
    ) -> DetectionRunOutcome:
        """Run detection on an in-memory frame, skipping duplicates unless forced."""
        if isinstance(frame, LoadedFrame):
            if not self._repository.has_frame(frame.frame_id):
                self._repository.save_frame(frame.record)
            image_bytes = frame.image_bytes
        else:
            if not self._repository.has_frame(frame.frame_id):
                raise ValueError(
                    f"ProcessedFrame '{frame.frame_id}' must be indexed before detection."
                )
            image_bytes = frame.processed_bytes

        if not force:
            existing = self._repository.get_detections_for_frame(frame.frame_id)
            if existing is not None:
                return DetectionRunOutcome(
                    frame_id=frame.frame_id,
                    status="skipped_duplicate",
                    result=existing,
                    annotated_path=None,
                )

        result = self._detector.detect(frame)
        self._repository.save_detections(result)

        annotated_path: str | None = None
        if annotate_dir is not None:
            dest = Path(annotate_dir) / f"{frame.frame_id}_annotated.jpg"
            annotate_frame_image(image_bytes, result, output_path=dest)
            annotated_path = str(dest)

        return DetectionRunOutcome(
            frame_id=frame.frame_id,
            status="detected",
            result=result,
            annotated_path=annotated_path,
        )

    def detect_file(
        self,
        image_path: str | Path,
        telemetry: DroneTelemetry | str | Path,
        *,
        force: bool = False,
        annotate_dir: str | Path | None = None,
    ) -> DetectionRunOutcome:
        """Load a surveillance image + telemetry and run duplicate-safe detection."""
        loaded = self._loader.load_frame(image_path, telemetry)
        return self.detect_frame(loaded, force=force, annotate_dir=annotate_dir)

    def detect_batch(
        self,
        frames: Sequence[LoadedFrame | ProcessedFrame],
        *,
        force: bool = False,
        annotate_dir: str | Path | None = None,
    ) -> list[DetectionRunOutcome]:
        """Run detection across a sequence of frames using the cached detector."""
        return [
            self.detect_frame(frame, force=force, annotate_dir=annotate_dir)
            for frame in frames
        ]
