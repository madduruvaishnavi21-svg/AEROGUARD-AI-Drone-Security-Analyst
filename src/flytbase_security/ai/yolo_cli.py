"""CLI runner for evaluating Ultralytics YOLO object detection on images."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from flytbase_security.ai.yolo_detector import YOLOObjectDetector
from flytbase_security.config import load_settings
from flytbase_security.ingestion.loader import FrameLoader
from flytbase_security.models.telemetry import DroneTelemetry
from flytbase_security.pipeline.detection_pipeline import DetectionPipeline
from flytbase_security.storage.database import DatabaseManager
from flytbase_security.storage.repository import SecurityRepository


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for running YOLO object detection."""
    parser = argparse.ArgumentParser(
        prog="python -m flytbase_security.ai.yolo_cli",
        description="Run pretrained YOLO object detection on surveillance images.",
    )
    parser.add_argument(
        "--images",
        type=Path,
        nargs="+",
        required=True,
        help="One or more image paths to analyze.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Optional override for YOLO weights path.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Optional confidence threshold override.",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=None,
        help="Optional IoU threshold override.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device override ('auto', 'cpu', or 'cuda:0').",
    )
    parser.add_argument(
        "--download-weights",
        action="store_true",
        help="Allow downloading pretrained YOLO weights if missing locally.",
    )
    parser.add_argument(
        "--annotate-dir",
        type=Path,
        default=None,
        help="Optional directory to save annotated bounding-box images.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Optional SQLite DB path to persist frames and detections.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute YOLO detection on sample images and print structured results."""
    args = build_parser().parse_args(argv)
    settings = load_settings()
    yolo_cfg = settings.yolo.model_copy(
        update={
            "model_path": args.model_path or settings.yolo.model_path,
            "confidence_threshold": (
                args.conf
                if args.conf is not None
                else settings.yolo.confidence_threshold
            ),
            "iou_threshold": (
                args.iou if args.iou is not None else settings.yolo.iou_threshold
            ),
            "device": args.device or settings.yolo.device,
            "auto_download": args.download_weights or settings.yolo.auto_download,
        }
    )

    detector = YOLOObjectDetector(yolo_cfg)
    loader = FrameLoader(settings.ingestion)

    db_path = args.db_path or Path("data/db/yolo_evaluation.db")
    db = DatabaseManager(db_path)
    db.initialize()
    repo = SecurityRepository(db)
    pipeline = DetectionPipeline(detector=detector, repository=repo, loader=loader)

    for idx, image_path in enumerate(args.images):
        telemetry = DroneTelemetry(
            frame_id=f"frm_eval_{idx + 1:04d}_{image_path.stem}",
            drone_id="eval-camera",
            zone_id="evaluation",
        )
        outcome = pipeline.detect_file(
            image_path,
            telemetry,
            annotate_dir=args.annotate_dir,
        )
        res = outcome.result
        print(
            f"Image: {image_path} | Frame: {res.frame_id} | Model: {res.detector_name} | "
            f"Device: {detector.resolved_device} | Inference: {res.inference_ms} ms | "
            f"Detections: {len(res.objects)}"
        )
        for obj in res.objects:
            b = obj.bbox
            print(
                f"  - {obj.label} (conf={obj.confidence:.4f}) "
                f"bbox=({b.x_min:.3f}, {b.y_min:.3f}, {b.x_max:.3f}, {b.y_max:.3f})"
            )
        if outcome.annotated_path:
            print(f"  Annotated image saved: {outcome.annotated_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
