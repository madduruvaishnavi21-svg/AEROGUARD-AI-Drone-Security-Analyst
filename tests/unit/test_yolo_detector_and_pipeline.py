"""Offline unit tests for YOLOObjectDetector, annotation, and DetectionPipeline."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from flytbase_security.ai.interfaces import ObjectDetector
from flytbase_security.ai.yolo_detector import (
    YOLODetectionError,
    YOLOModelLoadError,
    YOLOObjectDetector,
    annotate_frame_image,
)
from flytbase_security.config import YOLOConfig
from flytbase_security.ingestion.loader import FrameLoader
from flytbase_security.models.frame import LoadedFrame
from flytbase_security.models.telemetry import DroneTelemetry
from flytbase_security.pipeline.detection_pipeline import DetectionPipeline
from flytbase_security.processing.image_processor import ImageProcessor
from flytbase_security.processing.models import ImagePreprocessingOptions
from flytbase_security.storage.repository import SecurityRepository


@dataclass
class _FakeBoxes:
    xyxyn: list[list[float]]
    conf: list[float]
    cls: list[int]

    def __len__(self) -> int:
        return len(self.cls)


@dataclass
class _FakeResult:
    boxes: _FakeBoxes | None
    names: dict[int, str]


class _FakeYOLOModel:
    def __init__(
        self,
        results: list[_FakeResult] | None = None,
        *,
        names: dict[int, str] | None = None,
        raise_on_predict: Exception | None = None,
    ) -> None:
        self.names = names or {
            0: "person",
            1: "bicycle",
            2: "car",
            3: "motorcycle",
            5: "bus",
            7: "truck",
            16: "dog",
        }
        self._results = results if results is not None else []
        self._raise_on_predict = raise_on_predict
        self.predict_calls: int = 0
        self.last_kwargs: dict[str, Any] = {}

    def predict(self, **kwargs: Any) -> list[_FakeResult]:
        self.predict_calls += 1
        self.last_kwargs = kwargs
        if self._raise_on_predict is not None:
            raise self._raise_on_predict
        return self._results


def test_yolo_detector_satisfies_object_detector_protocol() -> None:
    """YOLOObjectDetector implements ObjectDetector."""
    detector = YOLOObjectDetector(YOLOConfig(device="cpu"))
    assert isinstance(detector, ObjectDetector)
    assert detector.name == "yolo:yolo26n.pt"
    assert detector.resolved_device == "cpu"


def test_model_loaded_once_and_reused_across_frames(
    sample_image_path: Path,
    sample_telemetry: DroneTelemetry,
) -> None:
    """Model loader runs once on first detect() and reuses cached weights."""
    fake_model = _FakeYOLOModel(results=[_FakeResult(boxes=None, names={})])
    load_calls = 0

    def loader(_path: str) -> _FakeYOLOModel:
        nonlocal load_calls
        load_calls += 1
        return fake_model

    detector = YOLOObjectDetector(
        YOLOConfig(device="cpu"),
        model_loader=loader,
    )
    frame = FrameLoader().load_frame(sample_image_path, sample_telemetry)

    assert not detector.is_loaded
    detector.detect(frame)
    detector.detect(frame)

    assert detector.is_loaded
    assert load_calls == 1
    assert fake_model.predict_calls == 2


def test_missing_weights_and_loader_errors_handled_gracefully(tmp_path: Path) -> None:
    """Missing local weights or broken loaders raise YOLOModelLoadError."""
    missing = tmp_path / "missing_weights.pt"
    detector = YOLOObjectDetector(
        YOLOConfig(model_path=str(missing), auto_download=False, device="cpu")
    )
    with pytest.raises(YOLOModelLoadError, match="not found"):
        detector.load_model()

    def failing_loader(_path: str) -> Any:
        raise RuntimeError("corrupt checkpoint")

    bad_detector = YOLOObjectDetector(
        YOLOConfig(device="cpu"),
        model_loader=failing_loader,
    )
    with pytest.raises(YOLOModelLoadError, match="Failed to load YOLO model"):
        bad_detector.load_model()


def test_class_mapping_bbox_clamping_and_confidence_filtering(
    sample_image_path: Path,
    sample_telemetry: DroneTelemetry,
) -> None:
    """Detector maps person/vehicle classes, filters low conf & unsupported classes."""
    fake_boxes = _FakeBoxes(
        xyxyn=[
            [-0.05, 0.10, 0.45, 0.90],   # person (clamped x_min -> 0.0)
            [0.50, 0.40, 0.95, 0.85],    # car
            [0.20, 0.20, 0.60, 0.70],    # truck
            [0.10, 0.10, 0.30, 0.30],    # bus (below conf threshold 0.35 -> filtered)
            [0.60, 0.10, 0.80, 0.35],    # motorcycle
            [0.05, 0.50, 0.25, 0.75],    # bicycle
            [0.70, 0.70, 0.90, 0.90],    # dog (unsupported -> filtered)
            [0.50, 0.50, 0.50, 0.80],    # degenerate zero-width box -> filtered
        ],
        conf=[0.91, 0.82, 0.67, 0.20, 0.58, 0.49, 0.95, 0.88],
        cls=[0, 2, 7, 5, 3, 1, 16, 2],
    )
    fake_model = _FakeYOLOModel(
        results=[_FakeResult(boxes=fake_boxes, names=_FakeYOLOModel().names)]
    )
    detector = YOLOObjectDetector(
        YOLOConfig(confidence_threshold=0.35, iou_threshold=0.50, device="cpu"),
        model_loader=lambda _p: fake_model,
    )
    frame = FrameLoader().load_frame(sample_image_path, sample_telemetry)

    result = detector.detect(frame)

    assert result.frame_id == frame.frame_id
    assert result.detector_name == "yolo:yolo26n.pt"
    assert result.inference_ms is not None and result.inference_ms >= 0.0
    assert result.detected_at.tzinfo is not None

    labels = [obj.label for obj in result.objects]
    assert labels == ["person", "car", "truck", "motorcycle", "bicycle"]
    assert result.objects[0].bbox.x_min == 0.0
    assert result.objects[0].confidence == 0.91
    assert fake_model.last_kwargs["conf"] == 0.35
    assert fake_model.last_kwargs["iou"] == 0.50
    assert fake_model.last_kwargs["device"] == "cpu"


def test_invalid_images_and_inference_errors_raise_yolo_detection_error(
    sample_image_path: Path,
    sample_telemetry: DroneTelemetry,
) -> None:
    """Corrupt image bytes and predict() exceptions raise YOLODetectionError."""
    loaded = FrameLoader().load_frame(sample_image_path, sample_telemetry)
    corrupt_frame = LoadedFrame(record=loaded.record, image_bytes=b"not-an-image")

    detector = YOLOObjectDetector(
        YOLOConfig(device="cpu"),
        model_loader=lambda _p: _FakeYOLOModel(),
    )
    with pytest.raises(YOLODetectionError, match="Invalid or corrupt image"):
        detector.detect(corrupt_frame)

    failing_model = _FakeYOLOModel(raise_on_predict=RuntimeError("CUDA OOM"))
    failing_detector = YOLOObjectDetector(
        YOLOConfig(device="cpu"),
        model_loader=lambda _p: failing_model,
    )
    with pytest.raises(YOLODetectionError, match="YOLO inference failed"):
        failing_detector.detect(loaded)


def test_detection_pipeline_persistence_empty_results_duplicates_and_annotation(
    tmp_path: Path,
    repository: SecurityRepository,
    sample_image_path: Path,
    sample_telemetry: DroneTelemetry,
) -> None:
    """DetectionPipeline persists detections, handles empty runs, skips duplicates, and annotates."""
    fake_boxes = _FakeBoxes(
        xyxyn=[[0.15, 0.25, 0.45, 0.80]],
        conf=[0.88],
        cls=[0],
    )
    fake_model = _FakeYOLOModel(
        results=[_FakeResult(boxes=fake_boxes, names={0: "person"})]
    )
    detector = YOLOObjectDetector(
        YOLOConfig(device="cpu"),
        model_loader=lambda _p: fake_model,
    )
    pipeline = DetectionPipeline(detector=detector, repository=repository)

    orig_bytes = sample_image_path.read_bytes()
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()
    annotate_dir = tmp_path / "annotated"

    first = pipeline.detect_file(
        sample_image_path,
        sample_telemetry,
        annotate_dir=annotate_dir,
    )
    assert first.status == "detected"
    assert len(first.result.objects) == 1
    assert first.annotated_path is not None
    assert Path(first.annotated_path).is_file()
    # Original image must remain unaltered.
    assert hashlib.sha256(sample_image_path.read_bytes()).hexdigest() == orig_sha

    stored = repository.get_detections_for_frame(sample_telemetry.frame_id)
    assert stored is not None
    assert len(stored.objects) == 1
    assert stored.objects[0].label == "person"

    # Second run avoids duplicate inference.
    second = pipeline.detect_file(sample_image_path, sample_telemetry)
    assert second.status == "skipped_duplicate"
    assert fake_model.predict_calls == 1

    # Forced run re-executes inference; test empty detection persistence on another frame.
    empty_model = _FakeYOLOModel(results=[_FakeResult(boxes=None, names={})])
    empty_pipeline = DetectionPipeline(
        detector=YOLOObjectDetector(
            YOLOConfig(device="cpu"),
            model_loader=lambda _p: empty_model,
        ),
        repository=repository,
    )
    tel_empty = sample_telemetry.model_copy(update={"frame_id": "frm_empty_001"})
    empty_out = empty_pipeline.detect_file(sample_image_path, tel_empty)
    assert empty_out.status == "detected"
    assert empty_out.result.objects == []

    stored_empty = repository.get_detections_for_frame("frm_empty_001")
    assert stored_empty is not None
    assert stored_empty.objects == []
    assert repository.has_detections_for_frame("frm_empty_001") is True


def test_processed_frame_and_offline_mock_compatibility(
    repository: SecurityRepository,
    sample_image_path: Path,
    sample_telemetry: DroneTelemetry,
    mock_detector_factory,
    default_person_detection,
) -> None:
    """ProcessedFrame works with YOLOObjectDetector and offline mock detectors."""
    processed = ImageProcessor().process_image_file(
        sample_image_path,
        sample_telemetry,
        options=ImagePreprocessingOptions(target_width=256, target_height=256),
    )
    loaded = FrameLoader().load_frame(sample_image_path, sample_telemetry)
    repository.save_frame(loaded.record)

    fake_model = _FakeYOLOModel(
        results=[
            _FakeResult(
                boxes=_FakeBoxes(xyxyn=[[0.1, 0.2, 0.5, 0.6]], conf=[0.79], cls=[2]),
                names={2: "car"},
            )
        ]
    )
    yolo_detector = YOLOObjectDetector(
        YOLOConfig(device="cpu"),
        model_loader=lambda _p: fake_model,
    )
    yolo_pipeline = DetectionPipeline(detector=yolo_detector, repository=repository)
    outcome = yolo_pipeline.detect_frame(processed)
    assert outcome.result.objects[0].label == "car"

    # Verify annotate_frame_image returns valid JPEG bytes even for empty detections.
    annotated_bytes = annotate_frame_image(processed.processed_bytes, outcome.result)
    with Image.open(Path(sample_image_path)):
        assert annotated_bytes[:2] == b"\xff\xd8"

    # Offline mock detector satisfies the same DetectionPipeline contract.
    mock_det = mock_detector_factory(objects=[default_person_detection])
    mock_pipeline = DetectionPipeline(detector=mock_det, repository=repository)
    forced = mock_pipeline.detect_frame(processed, force=True)
    assert forced.status == "detected"
    assert forced.result.objects[0].label == "person"
