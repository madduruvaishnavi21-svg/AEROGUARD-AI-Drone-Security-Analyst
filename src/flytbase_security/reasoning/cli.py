"""CLI runner for offline security reasoning and SQLite historical Q&A."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from flytbase_security.ai.yolo_detector import YOLOObjectDetector
from flytbase_security.config import load_settings
from flytbase_security.models.detection import DetectionResult
from flytbase_security.models.event import SeverityLevel
from flytbase_security.models.frame import LoadedFrame
from flytbase_security.reasoning.analyst import SecurityAnalystService
from flytbase_security.storage.database import DatabaseManager
from flytbase_security.storage.repository import SecurityRepository


class _EmptyOfflineDetector:
    """Explicit zero-detection offline stub (never fabricates detections)."""

    @property
    def name(self) -> str:
        return "offline-empty-detector"

    def detect(self, frame: LoadedFrame) -> DetectionResult:
        return DetectionResult(
            frame_id=frame.frame_id,
            detector_name=self.name,
            objects=[],
            inference_ms=0.0,
        )


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for Phase 5 reasoning and historical querying."""
    parser = argparse.ArgumentParser(
        prog="python -m flytbase_security.reasoning",
        description="Offline drone security reasoning and SQLite FTS5 historical Q&A.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze_p = subparsers.add_parser(
        "analyze-dataset",
        help="Analyze a Phase 2 simulated dataset offline and persist SecurityEvents.",
    )
    analyze_p.add_argument("--dataset", type=Path, required=True)
    analyze_p.add_argument("--db-path", type=Path, default=None)
    analyze_p.add_argument(
        "--use-yolo",
        action="store_true",
        help="Use configured YOLOObjectDetector instead of the zero-detection offline stub.",
    )

    ask_p = subparsers.add_parser(
        "ask",
        help="Query stored security events using SQLite FTS5 and structured filters.",
    )
    ask_p.add_argument("--query", type=str, required=True)
    ask_p.add_argument("--zone-id", type=str, default=None)
    ask_p.add_argument(
        "--severity",
        type=str,
        default=None,
        choices=[s.value for s in SeverityLevel],
    )
    ask_p.add_argument("--limit", type=int, default=10)
    ask_p.add_argument("--db-path", type=Path, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute Phase 5 reasoning CLI commands."""
    args = build_parser().parse_args(argv)
    settings = load_settings()

    db_path = args.db_path or settings.storage.db_path
    db = DatabaseManager(db_path)
    db.initialize()
    repo = SecurityRepository(db)

    analyst = SecurityAnalystService(
        repository=repo,
        scoring_config=settings.scoring,
        zones_config=settings.zones,
        ingestion_config=settings.ingestion,
    )

    if args.command == "analyze-dataset":
        detector = (
            YOLOObjectDetector(settings.yolo)
            if args.use_yolo
            else _EmptyOfflineDetector()
        )
        reports = analyst.analyze_simulated_dataset(args.dataset, detector=detector)
        print(
            f"Analyzed {len(reports)} frame(s) from {args.dataset} "
            f"(detector={detector.name}, db={db_path})"
        )
        for report in reports:
            evt = report.event
            top_rec = report.recommendations[0]
            print(
                f"  - {evt.event_id} | {evt.severity.value.upper()} ({evt.score.total_score}/100) "
                f"| zone={evt.zone_id} | ts={evt.timestamp.isoformat()}"
            )
            print(f"    Summary: {evt.summary}")
            print(
                "    Reasons: "
                + (
                    ", ".join(f"{r.rule_id}(+{r.points})" for r in report.risk_breakdown)
                    or "none"
                )
            )
            print(f"    Action [{top_rec.priority}]: {top_rec.action}")
        return 0

    if args.command == "ask":
        sev = SeverityLevel(args.severity) if args.severity else None
        result = analyst.answer_query(
            args.query,
            zone_id=args.zone_id,
            severity=sev,
            limit=args.limit,
        )
        print(f"Query: {result.query}")
        print(f"Matches: {len(result.matched_events)}")
        print(f"Summary: {result.summary}")
        for note in result.missing_context_notes:
            print(f"Note: {note}")
        for rec in result.recommendations:
            print(f"Recommendation [{rec.priority}]: {rec.action}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
