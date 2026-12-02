"""Unit tests for OpenCV video ingestion and non-destructive image preprocessing."""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from flytbase_security.models.telemetry import DroneTelemetry
from flytbase_security.processing.image_processor import (
    ImageProcessingError,
    ImageProcessor,
)
from flytbase_security.processing.models import ImagePreprocessingOptions
from flytbase_security.processing.video_ingestor import (
    VideoIngestionError,
    VideoIngestor,
)


def _write_synthetic_video(
    path: Path,
    *,
    num_frames: int = 20,
    fps: float = 10.0,
    width: int = 320,
    height: int = 240,
    fourcc_str: str = "MJPG",
) -> Path:
    """Create a deterministic test video using OpenCV."""
    fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"
    try:
        for idx in range(num_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :] = (20, (idx * 12) % 255, 180)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_video_ingestor_extracts_frames_with_sampling_interval(tmp_path: Path) -> None:
    """VideoIngestor samples frames at the requested interval and preserves order."""
    video_path = _write_synthetic_video(
        tmp_path / "patrol.avi",
        num_frames=30,
        fps=10.0,
    )
    start_ts = datetime(2026, 12, 2, 12, 0, 0, tzinfo=timezone.utc)

    ingestor = VideoIngestor()
    frames = ingestor.extract_frames(
        video_path,
        sample_interval_seconds=1.0,
        start_time=start_ts,
    )

    assert len(frames) == 3
    assert [f.frame_index for f in frames] == [0, 10, 20]
    assert frames[0].timestamp == start_ts
    assert frames[1].timestamp == start_ts + timedelta(seconds=1)
    assert frames[2].timestamp == start_ts + timedelta(seconds=2)
    assert frames[0].width == 320
    assert frames[0].height == 240


def test_video_ingestor_samples_every_n_frames_and_mp4(tmp_path: Path) -> None:
    """VideoIngestor supports MP4 containers and explicit frame-stride sampling."""
    video_path = _write_synthetic_video(
        tmp_path / "patrol.mp4",
        num_frames=12,
        fps=6.0,
        fourcc_str="mp4v",
    )

    frames = VideoIngestor().extract_frames(video_path, sample_every_n_frames=4)
    assert [f.frame_index for f in frames] == [0, 4, 8]


def test_video_ingestor_rejects_missing_empty_corrupt_and_invalid(tmp_path: Path) -> None:
    """Invalid paths, extensions, empty files, corrupt videos, and bad intervals fail cleanly."""
    ingestor = VideoIngestor()

    with pytest.raises(VideoIngestionError, match="Video file not found"):
        ingestor.extract_frames(tmp_path / "missing.mp4")

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("not a video", encoding="utf-8")
    with pytest.raises(VideoIngestionError, match="Unsupported video format"):
        ingestor.extract_frames(bad_ext)

    empty_mp4 = tmp_path / "empty.mp4"
    empty_mp4.write_bytes(b"")
    with pytest.raises(VideoIngestionError, match="Video file is empty"):
        ingestor.extract_frames(empty_mp4)

    corrupt_avi = tmp_path / "corrupt.avi"
    corrupt_avi.write_bytes(b"corrupted-non-avi-binary-payload-1234567890")
    with pytest.raises(VideoIngestionError):
        ingestor.extract_frames(corrupt_avi)

    valid_avi = _write_synthetic_video(tmp_path / "ok.avi", num_frames=5, fps=5.0)
    with pytest.raises(VideoIngestionError, match="sample_interval_seconds"):
        ingestor.extract_frames(valid_avi, sample_interval_seconds=0.0)
    with pytest.raises(VideoIngestionError, match="sample_every_n_frames"):
        ingestor.extract_frames(valid_avi, sample_every_n_frames=0)


def test_image_processor_resizes_without_altering_source_image(
    tmp_path: Path,
    sample_telemetry: DroneTelemetry,
) -> None:
    """ImageProcessor resizes in memory while keeping source file and IDs intact."""
    src_path = tmp_path / "large_frame.jpg"
    Image.new("RGB", (800, 400), color=(40, 90, 140)).save(src_path, format="JPEG")
    original_bytes = src_path.read_bytes()
    original_sha = hashlib.sha256(original_bytes).hexdigest()

    synthetic_telemetry = sample_telemetry.model_copy(
        update={"metadata": {"synthetic": True, "source": "sim"}}
    )

    processor = ImageProcessor()
    processed = processor.process_image_file(
        src_path,
        synthetic_telemetry,
        options=ImagePreprocessingOptions(
            target_width=320,
            target_height=320,
            preserve_aspect_ratio=True,
        ),
    )

    assert processed.frame_id == synthetic_telemetry.frame_id
    assert processed.original_image.width == 800
    assert processed.original_image.height == 400
    assert processed.original_image.sha256 == original_sha
    assert processed.processed_image.width == 320
    assert processed.processed_image.height == 160
    assert processed.is_synthetic is True

    # Original file on disk must remain byte-for-byte untouched.
    assert src_path.read_bytes() == original_bytes


def test_image_processor_rejects_missing_file(
    tmp_path: Path,
    sample_telemetry: DroneTelemetry,
) -> None:
    """Missing disk images raise ImageProcessingError."""
    with pytest.raises(ImageProcessingError, match="Image file not found"):
        ImageProcessor().process_image_file(tmp_path / "missing.jpg", sample_telemetry)
