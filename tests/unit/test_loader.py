"""Unit tests for the image and telemetry FrameLoader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from flytbase_security.config import IngestionConfig
from flytbase_security.ingestion.loader import FrameLoader, FrameLoadError
from flytbase_security.models.telemetry import DroneTelemetry


def test_load_frame_with_telemetry_json(
    tmp_path: Path,
    sample_image_path: Path,
    sample_telemetry: DroneTelemetry,
) -> None:
    """FrameLoader reads image metadata, SHA-256, and telemetry JSON."""
    telemetry_path = tmp_path / "telemetry.json"
    telemetry_path.write_text(sample_telemetry.model_dump_json(), encoding="utf-8")

    loader = FrameLoader()
    loaded = loader.load_frame(sample_image_path, telemetry_path)

    assert loaded.frame_id == sample_telemetry.frame_id
    assert loaded.record.image.mime_type == "image/jpeg"
    assert loaded.record.image.width == 320
    assert loaded.record.image.height == 240
    assert len(loaded.record.image.sha256) == 64
    assert len(loaded.image_bytes) > 0


def test_load_frame_rejects_corrupt_image(
    tmp_path: Path,
    sample_telemetry: DroneTelemetry,
) -> None:
    """Corrupt image bytes raise FrameLoadError."""
    bad_image = tmp_path / "corrupt.jpg"
    bad_image.write_bytes(b"not-a-valid-image")

    loader = FrameLoader()
    with pytest.raises(FrameLoadError, match="Corrupt or unreadable image"):
        loader.load_frame(bad_image, sample_telemetry)


def test_load_frame_rejects_disallowed_mime(
    tmp_path: Path,
    sample_telemetry: DroneTelemetry,
) -> None:
    """Disallowed image MIME types raise FrameLoadError."""
    png_path = tmp_path / "frame.png"
    Image.new("RGB", (64, 64), color=(0, 128, 0)).save(png_path, format="PNG")

    loader = FrameLoader(IngestionConfig(allowed_mime_types=["image/jpeg"]))
    with pytest.raises(FrameLoadError, match="Unsupported MIME type"):
        loader.load_frame(png_path, sample_telemetry)


def test_load_telemetry_rejects_invalid_json(tmp_path: Path) -> None:
    """Invalid telemetry JSON raises FrameLoadError."""
    bad_json = tmp_path / "bad.json"
    bad_json.write_text(json.dumps({"drone_id": "only-id"}), encoding="utf-8")

    loader = FrameLoader()
    with pytest.raises(FrameLoadError, match="Invalid telemetry JSON"):
        loader.load_telemetry(bad_json)
