
from types import SimpleNamespace

import pytest
from PIL import Image

from flytbase_security.ai.yolo_detector import (
    YOLODetectionError,
    YOLOObjectDetector,
    annotate_frame_image,
)
from flytbase_security.config import YOLOConfig
from flytbase_security.ingestion.loader import FrameLoader


class FakeBoxes:
    def __init__(self):
        self.xyxyn = [
            [0.10, 0.20, 0.50, 0.80],
            [0.20, 0.30, 0.70, 0.90],
            [0.15, 0.15, 0.40, 0.40],
        ]
        self.conf = [0.91, 0.88, 0.99]
        self.cls = [0, 2, 7]

    def __len__(self):
        return len(self.conf)


class FakeModel:
    names = {0: "person", 2: "car", 7: "dog"}

    def __init__(self):
        self.predict_calls = 0

    def predict(self, **kwargs):
        self.predict_calls += 1
        return [SimpleNamespace(boxes=FakeBoxes(), names=self.names)]


def test_yolo_loads_model_once_and_filters_classes(
    sample_image_path, sample_telemetry
):
    frame = FrameLoader().load_frame(sample_image_path, sample_telemetry)
    fake_model = FakeModel()
    load_calls = []

    def model_loader(path):
        load_calls.append(path)
        return fake_model

    config = YOLOConfig(device="cpu", supported_classes=["person", "car"])
    detector = YOLOObjectDetector(config, model_loader=model_loader)

    first = detector.detect(frame)
    second = detector.detect(frame)

    assert len(load_calls) == 1
    assert fake_model.predict_calls == 2
    assert [obj.label for obj in first.objects] == ["person", "car"]
    assert [obj.label for obj in second.objects] == ["person", "car"]
    assert first.objects[0].confidence == 0.91
    assert first.objects[0].bbox.x_min == 0.10
    assert first.detected_at.tzinfo is not None


def test_yolo_rejects_invalid_image_bytes():
    with pytest.raises(YOLODetectionError):
        YOLOObjectDetector._decode_image(b"not-an-image", "bad-frame")


def test_yolo_rejects_empty_image_bytes():
    with pytest.raises(YOLODetectionError):
        YOLOObjectDetector._decode_image(b"", "empty-frame")


def test_annotation_creates_output_image(
    sample_image_path, default_person_detection, tmp_path
):
    from flytbase_security.models.detection import DetectionResult

    result = DetectionResult(
        frame_id="annotation-test",
        detector_name="test-yolo",
        objects=[default_person_detection],
    )

    output_path = tmp_path / "annotated.jpg"
    annotated = annotate_frame_image(
        sample_image_path.read_bytes(),
        result,
        output_path=output_path,
    )

    assert output_path.exists()
    assert len(annotated) > 0

    with Image.open(output_path) as image:
        assert image.format == "JPEG"
        assert image.size == (320, 240)


def test_yolo_returns_empty_list_when_no_boxes(sample_image_path, sample_telemetry):
    frame = FrameLoader().load_frame(sample_image_path, sample_telemetry)

    class EmptyModel:
        names = {0: "person"}

        def predict(self, **kwargs):
            return [SimpleNamespace(boxes=None, names=self.names)]

    detector = YOLOObjectDetector(
        YOLOConfig(device="cpu"),
        model_loader=lambda path: EmptyModel(),
    )

    result = detector.detect(frame)

    assert result.objects == []
    assert result.frame_id == frame.frame_id
