"""OpenCV-based drone surveillance video reader and frame extractor."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2

from flytbase_security.config import ProcessingConfig
from flytbase_security.processing.models import ExtractedVideoFrame


class VideoIngestionError(ValueError):
    """Raised when a video file cannot be opened, decoded, or sampled."""


class VideoIngestor:
    """Extracts timestamped surveillance frames from MP4/AVI videos using OpenCV."""

    def __init__(self, config: ProcessingConfig | None = None) -> None:
        self._config = config or ProcessingConfig()

    def extract_frames(
        self,
        video_path: str | Path,
        *,
        sample_interval_seconds: float | None = None,
        sample_every_n_frames: int | None = None,
        start_time: datetime | None = None,
        max_frames: int | None = None,
    ) -> list[ExtractedVideoFrame]:
        """Read a video file and sample frames at the configured interval."""
        path = Path(video_path)
        if not path.is_file():
            raise VideoIngestionError(f"Video file not found: {path}")

        allowed_exts = {ext.lower() for ext in self._config.supported_video_extensions}
        if path.suffix.lower() not in allowed_exts:
            raise VideoIngestionError(
                f"Unsupported video format '{path.suffix}' for {path}. "
                f"Supported: {sorted(allowed_exts)}"
            )

        if path.stat().st_size == 0:
            raise VideoIngestionError(f"Video file is empty: {path}")

        if sample_every_n_frames is not None and sample_every_n_frames < 1:
            raise VideoIngestionError("sample_every_n_frames must be >= 1")

        interval_sec = (
            sample_interval_seconds
            if sample_interval_seconds is not None
            else self._config.default_sample_interval_seconds
        )
        if interval_sec <= 0.0:
            raise VideoIngestionError("sample_interval_seconds must be > 0")

        if max_frames is not None and max_frames < 1:
            raise VideoIngestionError("max_frames must be >= 1")

        base_time = self._resolve_start_time(path, start_time)

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            raise VideoIngestionError(f"OpenCV could not open video: {path}")

        extracted: list[ExtractedVideoFrame] = []
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if math.isnan(fps) or fps <= 0.0:
                raise VideoIngestionError(f"Video has invalid FPS ({fps}): {path}")

            frame_index = 0
            next_target_offset = 0.0

            while True:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break

                pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                offset_seconds = (
                    pos_msec / 1000.0
                    if frame_index > 0 and pos_msec > 0.0
                    else frame_index / fps
                )

                should_sample = (
                    frame_index % sample_every_n_frames == 0
                    if sample_every_n_frames is not None
                    else offset_seconds + 1e-6 >= next_target_offset
                )

                if should_sample:
                    encoded_ok, encoded_buf = cv2.imencode(
                        ".jpg",
                        frame_bgr,
                        [int(cv2.IMWRITE_JPEG_QUALITY), self._config.jpeg_quality],
                    )
                    if not encoded_ok:
                        raise VideoIngestionError(
                            f"Failed to JPEG-encode frame {frame_index} from {path}"
                        )

                    height, width = frame_bgr.shape[:2]
                    frame_ts = base_time + timedelta(seconds=offset_seconds)
                    extracted.append(
                        ExtractedVideoFrame(
                            source_video_path=str(path),
                            frame_index=frame_index,
                            timestamp=frame_ts,
                            width=int(width),
                            height=int(height),
                            fps=fps,
                            mime_type="image/jpeg",
                            image_bytes=encoded_buf.tobytes(),
                        )
                    )
                    if sample_every_n_frames is None:
                        next_target_offset += interval_sec

                    if max_frames is not None and len(extracted) >= max_frames:
                        break

                frame_index += 1
        finally:
            cap.release()

        if not extracted:
            raise VideoIngestionError(
                f"No readable frames could be decoded from video: {path}"
            )

        return extracted

    @staticmethod
    def _resolve_start_time(path: Path, start_time: datetime | None) -> datetime:
        if start_time is None:
            return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        if start_time.tzinfo is None:
            return start_time.replace(tzinfo=timezone.utc)
        return start_time.astimezone(timezone.utc)
