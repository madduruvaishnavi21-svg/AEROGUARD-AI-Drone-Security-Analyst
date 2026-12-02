"""Timestamp-based synchronization between extracted frames and drone telemetry."""

from __future__ import annotations

from bisect import bisect_left
from datetime import datetime
from typing import Sequence

from flytbase_security.models.telemetry import DroneTelemetry
from flytbase_security.processing.models import (
    ExtractedVideoFrame,
    TelemetrySyncMatch,
    TelemetrySyncResult,
    UnmatchedFrameReport,
)


class TelemetrySyncError(ValueError):
    """Raised in strict mode when a frame lacks telemetry within tolerance."""


class TelemetrySynchronizer:
    """Matches video frames to the nearest DroneTelemetry record within tolerance."""

    def __init__(self, max_tolerance_seconds: float = 5.0) -> None:
        if max_tolerance_seconds < 0.0:
            raise ValueError("max_tolerance_seconds must be >= 0.0")
        self._max_tolerance = max_tolerance_seconds

    @property
    def max_tolerance_seconds(self) -> float:
        """Return maximum allowed timestamp gap in seconds."""
        return self._max_tolerance

    def synchronize(
        self,
        frames: Sequence[ExtractedVideoFrame],
        telemetry_records: Sequence[DroneTelemetry],
        *,
        strict: bool = False,
    ) -> TelemetrySyncResult:
        """Associate each frame with the closest telemetry record within tolerance."""
        if not frames:
            return TelemetrySyncResult()

        if not telemetry_records:
            reason = "No telemetry records available for synchronization."
            if strict:
                raise TelemetrySyncError(reason)
            unmatched = [
                UnmatchedFrameReport(
                    source_video_path=frame.source_video_path,
                    frame_index=frame.frame_index,
                    frame_timestamp=frame.timestamp,
                    nearest_delta_seconds=None,
                    reason=reason,
                )
                for frame in frames
            ]
            return TelemetrySyncResult(matched=[], unmatched=unmatched)

        sorted_telemetry = sorted(telemetry_records, key=lambda rec: rec.timestamp)
        sorted_timestamps: list[datetime] = [rec.timestamp for rec in sorted_telemetry]

        matched: list[TelemetrySyncMatch] = []
        unmatched: list[UnmatchedFrameReport] = []

        for frame in frames:
            nearest, delta_seconds = self._find_closest(
                frame.timestamp,
                sorted_telemetry,
                sorted_timestamps,
            )
            if delta_seconds <= self._max_tolerance:
                enriched_metadata = {
                    **nearest.metadata,
                    "source_video_path": frame.source_video_path,
                    "video_frame_index": frame.frame_index,
                    "video_fps": frame.fps,
                    "telemetry_sync_delta_seconds": round(delta_seconds, 6),
                    "source_telemetry_frame_id": nearest.frame_id,
                }
                synced_telemetry = nearest.model_copy(
                    update={
                        "timestamp": frame.timestamp,
                        "metadata": enriched_metadata,
                    }
                )
                matched.append(
                    TelemetrySyncMatch(
                        extracted_frame=frame,
                        telemetry=synced_telemetry,
                        delta_seconds=round(delta_seconds, 6),
                    )
                )
            else:
                reason = (
                    f"Nearest telemetry is {delta_seconds:.3f}s away, exceeding "
                    f"max_tolerance_seconds={self._max_tolerance:.3f}s."
                )
                if strict:
                    raise TelemetrySyncError(
                        f"Frame {frame.frame_index} ({frame.source_video_path}): {reason}"
                    )
                unmatched.append(
                    UnmatchedFrameReport(
                        source_video_path=frame.source_video_path,
                        frame_index=frame.frame_index,
                        frame_timestamp=frame.timestamp,
                        nearest_delta_seconds=round(delta_seconds, 6),
                        reason=reason,
                    )
                )

        return TelemetrySyncResult(matched=matched, unmatched=unmatched)

    @staticmethod
    def _find_closest(
        target_ts: datetime,
        sorted_telemetry: list[DroneTelemetry],
        sorted_timestamps: list[datetime],
    ) -> tuple[DroneTelemetry, float]:
        pos = bisect_left(sorted_timestamps, target_ts)
        candidates: list[DroneTelemetry] = []
        if pos < len(sorted_telemetry):
            candidates.append(sorted_telemetry[pos])
        if pos > 0:
            candidates.append(sorted_telemetry[pos - 1])

        best = min(
            candidates,
            key=lambda rec: abs((target_ts - rec.timestamp).total_seconds()),
        )
        delta = abs((target_ts - best.timestamp).total_seconds())
        return best, delta
