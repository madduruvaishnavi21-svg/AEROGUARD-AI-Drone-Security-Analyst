"""CLI runner to process simulated patrol datasets into SQLite."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from flytbase_security.config import load_settings
from flytbase_security.processing.dataset_processor import MediaProcessingPipeline
from flytbase_security.processing.models import ImagePreprocessingOptions
from flytbase_security.storage.database import DatabaseManager
from flytbase_security.storage.repository import SecurityRepository


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for Phase 3 processing."""
    parser = argparse.ArgumentParser(
        prog="python -m flytbase_security.processing",
        description="Process a simulated drone patrol dataset into SQLite.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to simulated dataset directory or manifest.json.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Optional SQLite database path override.",
    )
    parser.add_argument(
        "--target-width",
        type=int,
        default=None,
        help="Optional resized width override.",
    )
    parser.add_argument(
        "--target-height",
        type=int,
        default=None,
        help="Optional resized height override.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run Phase 3 dataset processing and print summary."""
    args = build_parser().parse_args(argv)
    settings = load_settings()

    db_path = args.db_path or settings.storage.db_path
    db_manager = DatabaseManager(db_path)
    db_manager.initialize()
    repository = SecurityRepository(db_manager)

    proc_cfg = settings.processing
    options = ImagePreprocessingOptions(
        target_width=args.target_width or proc_cfg.target_width,
        target_height=args.target_height or proc_cfg.target_height,
        preserve_aspect_ratio=proc_cfg.preserve_aspect_ratio,
        jpeg_quality=proc_cfg.jpeg_quality,
    )

    pipeline = MediaProcessingPipeline(repository=repository, config=proc_cfg)
    report = pipeline.process_simulated_dataset(args.dataset, options=options)

    print(f"Processed dataset: {report.source}")
    print(
        f"Scenario: {report.scenario} | Total: {report.total_frames} | "
        f"Indexed: {report.indexed_count} | Skipped duplicates: {report.skipped_duplicate_count}"
    )
    if report.dwell_verified is not None:
        print(f"Cumulative loitering dwell verified: {report.dwell_verified}")
    for outcome in report.outcomes:
        dwell_str = (
            f" | dwell={outcome.cumulative_dwell_seconds}s"
            if outcome.cumulative_dwell_seconds is not None
            else ""
        )
        print(
            f"  - {outcome.frame_id} [{outcome.status}] "
            f"zone={outcome.record.telemetry.zone_id} "
            f"ts={outcome.record.telemetry.timestamp.isoformat()} "
            f"synthetic={outcome.is_synthetic}{dwell_str}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
