"""Image and drone telemetry loader with validation."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from flytbase_security.config import IngestionConfig
from flytbase_security.models.frame import FrameRecord, ImageMetadata, LoadedFrame
from flytbase_security.models.telemetry import DroneTelemetry

_PIL_FORMAT_TO_MIME: dict[str, str] = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}


class FrameLoadError(ValueError):
    """Raised when an image or telemetry input fails validation."""


class FrameLoader:
    """Loads and validates drone surveillance images and telemetry metadata."""

    def __init__(self, config: IngestionConfig | None = None) -> None:
        self._config = config or IngestionConfig()

    def load_telemetry(self, telemetry_path: str | Path) -> DroneTelemetry:
        """Load and validate a DroneTelemetry JSON file."""
        path = Path(telemetry_path)
        if not path.is_file():
            raise FrameLoadError(f"Telemetry file not found: {path}")

        try:
            raw_text = path.read_text(encoding="utf-8")
            payload = json.loads(raw_text)
            return DroneTelemetry.model_validate(payload)
        except Exception as exc:
            raise FrameLoadError(f"Invalid telemetry JSON at {path}: {exc}") from exc

    def load_frame(
        self,
        image_path: str | Path,
        telemetry: DroneTelemetry | str | Path,
    ) -> LoadedFrame:
        """Load an image file and pair it with validated DroneTelemetry."""
        path = Path(image_path)
        if not path.is_file():
            raise FrameLoadError(f"Image file not found: {path}")

        resolved_telemetry = (
            telemetry
            if isinstance(telemetry, DroneTelemetry)
            else self.load_telemetry(telemetry)
        )

        raw_bytes = path.read_bytes()
        if not raw_bytes:
            raise FrameLoadError(f"Image file is empty: {path}")

        max_bytes = self._config.max_file_size_mb * 1024 * 1024
        if len(raw_bytes) > max_bytes:
            raise FrameLoadError(
                f"Image exceeds max size of {self._config.max_file_size_mb} MB: {path}"
            )

        mime_type, width, height = self._inspect_image(raw_bytes, path)
        if mime_type not in self._config.allowed_mime_types:
            raise FrameLoadError(
                f"Unsupported MIME type '{mime_type}' for {path}. "
                f"Allowed: {self._config.allowed_mime_types}"
            )

        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        image_meta = ImageMetadata(
            file_name=path.name,
            mime_type=mime_type,
            width=width,
            height=height,
            size_bytes=len(raw_bytes),
            sha256=sha256,
        )
        record = FrameRecord(
            frame_id=resolved_telemetry.frame_id,
            source_path=str(path),
            telemetry=resolved_telemetry,
            image=image_meta,
        )
        return LoadedFrame(record=record, image_bytes=raw_bytes)

    @staticmethod
    def _inspect_image(raw_bytes: bytes, path: Path) -> tuple[str, int, int]:
        """Verify image integrity and extract MIME type and dimensions."""
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.verify()
            with Image.open(io.BytesIO(raw_bytes)) as img:
                image_format = (img.format or "").upper()
                width, height = img.size
        except (UnidentifiedImageError, OSError, SyntaxError) as exc:
            raise FrameLoadError(f"Corrupt or unreadable image {path}: {exc}") from exc

        mime_type = _PIL_FORMAT_TO_MIME.get(
            image_format, f"image/{image_format.lower()}" if image_format else ""
        )
        if not mime_type:
            raise FrameLoadError(f"Could not determine image MIME type for {path}")

        return mime_type, width, height
