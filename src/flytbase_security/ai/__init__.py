"""AI component interfaces and concrete YOLO object detector."""

from flytbase_security.ai.interfaces import ObjectDetector, VisualReasoner
from flytbase_security.ai.offline_reasoner import (
    OfflineReasoningError,
    OfflineSecurityReasoner,
)
from flytbase_security.ai.yolo_detector import (
    SUPPORTED_VEHICLE_AND_PERSON_CLASSES,
    YOLODetectionError,
    YOLOModelLoadError,
    YOLOObjectDetector,
    annotate_frame_image,
)

__all__ = [
    "ObjectDetector",
    "OfflineReasoningError",
    "OfflineSecurityReasoner",
    "SUPPORTED_VEHICLE_AND_PERSON_CLASSES",
    "VisualReasoner",
    "YOLODetectionError",
    "YOLOModelLoadError",
    "YOLOObjectDetector",
    "annotate_frame_image",
]
