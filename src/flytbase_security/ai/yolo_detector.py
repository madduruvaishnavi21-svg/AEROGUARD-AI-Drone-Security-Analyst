"""Ultralytics YOLO object detection adapter and bounding-box annotator."""

from __future__ import annotations

import io
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

from flytbase_security.config import YOLOConfig
from flytbase_security.models.detection import (
    BoundingBox,
    DetectedObject,
    DetectionResult,
)
from flytbase_security.models.frame import LoadedFrame
from flytbase_security.processing.models import ProcessedFrame

SUPPORTED_VEHICLE_AND_PERSON_CLASSES: frozenset[str] = frozenset(
    {"person", "car", "truck", "bus", "motorcycle", "bicycle"}
)

_CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "person": (255, 85, 55),
    "car": (60, 190, 255),
    "truck": (255, 195, 45),
    "bus": (180, 110, 255),
    "motorcycle": (70, 230, 150),
    "bicycle": (120, 240, 90),
}


class YOLODetectionError(RuntimeError):
    """Base error raised when YOLO model loading or inference fails."""


class YOLOModelLoadError(YOLODetectionError):
    """Raised when YOLO weights cannot be located or loaded."""


class YOLOObjectDetector:
    """Frame-level YOLO adapter implementing the Phase 1 ObjectDetector protocol."""

    def __init__(
        self,
        config: YOLOConfig | None = None,
        *,
        model_loader: Callable[[str], Any] | None = None,
    ) -> None:
        self._config = config or YOLOConfig()
        self._model_loader = model_loader
        self._model: Any | None = None
        self._resolved_device: str | None = None
        self._allowed_classes = {
            cls.strip().lower() for cls in self._config.supported_classes
        }

    @property
    def name(self) -> str:
        """Identifier of the YOLO detector and configured weights."""
        return f"yolo:{Path(self._config.model_path).name}"

    @property
    def is_loaded(self) -> bool:
        """Whether model weights have been loaded into memory."""
        return self._model is not None

    @property
    def resolved_device(self) -> str:
        """Return the resolved inference device ('cpu' or 'cuda:...')."""
        if self._resolved_device is None:
            self._resolved_device = self._select_device(self._config.device)
        return self._resolved_device

    def load_model(self) -> Any:
        """Load YOLO weights once and reuse across subsequent frames."""
        if self._model is not None:
            return self._model

        model_path = self._config.model_path
        local_candidate = Path(model_path)

        if self._model_loader is not None:
            try:
                self._model = self._model_loader(model_path)
            except Exception as exc:
                raise YOLOModelLoadError(
                    f"Failed to load YOLO model '{model_path}': {exc}"
                ) from exc
            return self._model

        if not local_candidate.is_file() and not self._config.auto_download:
            raise YOLOModelLoadError(
                f"YOLO weights not found at '{model_path}' and auto_download is disabled."
            )

        if self._config.auto_download and not local_candidate.is_file():
            local_candidate.parent.mkdir(parents=True, exist_ok=True)

        try:
            from ultralytics import YOLO

            self._model = YOLO(model_path)
        except Exception as exc:
            raise YOLOModelLoadError(
                f"Unable to initialize Ultralytics YOLO with '{model_path}': {exc}"
            ) from exc

        return self._model

    def detect(self, frame: LoadedFrame | ProcessedFrame) -> DetectionResult:
        """Run YOLO detection on frame pixels (never reading simulated metadata)."""
        image_bytes = (
            frame.processed_bytes
            if isinstance(frame, ProcessedFrame)
            else frame.image_bytes
        )
        pil_image = self._decode_image(image_bytes, frame.frame_id)

        model = self.load_model()
        device = self.resolved_device

        start_perf = time.perf_counter()
        try:
            raw_results = model.predict(
                source=pil_image,
                conf=self._config.confidence_threshold,
                iou=self._config.iou_threshold,
                imgsz=self._config.imgsz,
                device=device,
                verbose=False,
            )
        except Exception as exc:
            raise YOLODetectionError(
                f"YOLO inference failed on frame '{frame.frame_id}': {exc}"
            ) from exc
        elapsed_ms = round((time.perf_counter() - start_perf) * 1000.0, 2)

        objects = self._extract_detected_objects(raw_results, device=device)

        return DetectionResult(
            frame_id=frame.frame_id,
            detector_name=self.name,
            objects=objects,
            inference_ms=elapsed_ms,
            detected_at=datetime.now(timezone.utc),
        )

    def _extract_detected_objects(
        self,
        raw_results: Any,
        *,
        device: str,
    ) -> list[DetectedObject]:
        if not raw_results:
            return []

        first = raw_results[0]
        boxes = getattr(first, "boxes", None)
        names = getattr(first, "names", None) or getattr(self._model, "names", {}) or {}
        if boxes is None or len(boxes) == 0:
            return []

        xyxyn_list = _to_python_list(getattr(boxes, "xyxyn", []))
        conf_list = _to_python_list(getattr(boxes, "conf", []))
        cls_list = _to_python_list(getattr(boxes, "cls", []))

        detected: list[DetectedObject] = []
        for coords, conf_val, cls_val in zip(xyxyn_list, conf_list, cls_list):
            conf = float(conf_val)
            if conf < self._config.confidence_threshold:
                continue

            cls_idx = int(cls_val)
            raw_label = (
                names[cls_idx]
                if isinstance(names, dict) and cls_idx in names
                else (
                    names[cls_idx]
                    if isinstance(names, (list, tuple)) and 0 <= cls_idx < len(names)
                    else str(cls_idx)
                )
            )
            label = str(raw_label).strip().lower()
            if label not in self._allowed_classes:
                continue

            x_min = max(0.0, min(1.0, float(coords[0])))
            y_min = max(0.0, min(1.0, float(coords[1])))
            x_max = max(0.0, min(1.0, float(coords[2])))
            y_max = max(0.0, min(1.0, float(coords[3])))
            if x_min >= x_max or y_min >= y_max:
                continue

            detected.append(
                DetectedObject(
                    label=label,
                    confidence=round(conf, 4),
                    bbox=BoundingBox(
                        x_min=x_min,
                        y_min=y_min,
                        x_max=x_max,
                        y_max=y_max,
                    ),
                    detector_source="yolo",
                    attributes={"class_id": cls_idx, "device": device},
                )
            )

        return detected

    @staticmethod
    def _decode_image(image_bytes: bytes, frame_id: str) -> Image.Image:
        if not image_bytes:
            raise YOLODetectionError(f"Frame '{frame_id}' contains empty image bytes.")
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                img.verify()
            with Image.open(io.BytesIO(image_bytes)) as img:
                return img.convert("RGB")
        except (UnidentifiedImageError, OSError, SyntaxError) as exc:
            raise YOLODetectionError(
                f"Invalid or corrupt image bytes for frame '{frame_id}': {exc}"
            ) from exc

    @staticmethod
    def _select_device(requested: str) -> str:
        normalized = requested.strip().lower()
        if normalized and normalized != "auto":
            return requested
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda:0"
        except Exception:
            pass
        return "cpu"


def annotate_frame_image(
    image_bytes: bytes,
    detection_result: DetectionResult,
    *,
    output_path: str | Path | None = None,
    jpeg_quality: int = 90,
) -> bytes:
    """Draw detection bounding boxes and confidence labels onto an image copy."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            annotated = img.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise YOLODetectionError(
            f"Cannot annotate corrupt image for frame '{detection_result.frame_id}': {exc}"
        ) from exc

    width, height = annotated.size
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()

    for obj in detection_result.objects:
        x1 = int(obj.bbox.x_min * width)
        y1 = int(obj.bbox.y_min * height)
        x2 = int(obj.bbox.x_max * width)
        y2 = int(obj.bbox.y_max * height)
        color = _CLASS_COLORS.get(obj.label.lower(), (255, 220, 60))

        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        caption = f"{obj.label} {obj.confidence:.2f}"
        text_y = max(0, y1 - 14)
        draw.rectangle([x1, text_y, min(width, x1 + len(caption) * 7 + 6), text_y + 14], fill=color)
        draw.text((x1 + 3, text_y + 2), caption, fill=(10, 10, 10), font=font)

    out_buf = io.BytesIO()
    annotated.save(out_buf, format="JPEG", quality=jpeg_quality)
    annotated_bytes = out_buf.getvalue()

    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(annotated_bytes)

    return annotated_bytes


def _to_python_list(value: Any) -> list[Any]:
    if hasattr(value, "tolist"):
        return list(value.tolist())
    return list(value)
