"""Non-destructive image validation and preprocessing for drone frames."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from flytbase_security.config import ProcessingConfig
from flytbase_security.ingestion.loader import FrameLoader, FrameLoadError
from flytbase_security.models.frame import FrameRecord, ImageMetadata, LoadedFrame
from flytbase_security.models.telemetry import DroneTelemetry
from flytbase_security.processing.models import (
    ExtractedVideoFrame,
    ImagePreprocessingOptions,
    ProcessedFrame,
)


class ImageProcessingError(ValueError):
    """Raised when an image frame fails integrity or preprocessing checks."""


class ImageProcessor:
    """Validates and resizes surveillance images without altering source files."""

    def __init__(
        self,
        *,
        loader: FrameLoader | None = None,
        processing_config: ProcessingConfig | None = None,
    ) -> None:
        self._loader = loader or FrameLoader()
        self._config = processing_config or ProcessingConfig()

    def process_image_file(
        self,
        image_path: str | Path,
        telemetry: DroneTelemetry | str | Path,
        *,
        options: ImagePreprocessingOptions | None = None,
    ) -> ProcessedFrame:
        """Load a JPEG/image frame via FrameLoader and preprocess non-destructively."""
        try:
            loaded = self._loader.load_frame(image_path, telemetry)
        except FrameLoadError as exc:
            raise ImageProcessingError(str(exc)) from exc

        return self.preprocess_loaded_frame(loaded, options=options)

    def preprocess_loaded_frame(
        self,
        loaded_frame: LoadedFrame,
        *,
        options: ImagePreprocessingOptions | None = None,
    ) -> ProcessedFrame:
        """Resize and normalize a LoadedFrame in memory, preserving original metadata."""
        opts = options or self._default_options()
        processed_bytes, processed_meta, applied = self._transform_bytes(
            raw_bytes=loaded_frame.image_bytes,
            file_name=loaded_frame.record.image.file_name,
            options=opts,
        )
        is_synthetic = bool(loaded_frame.telemetry.metadata.get("synthetic", False))

        return ProcessedFrame(
            frame_id=loaded_frame.frame_id,
            source_path=loaded_frame.record.source_path,
            telemetry=loaded_frame.telemetry,
            original_image=loaded_frame.record.image,
            processed_image=processed_meta,
            processed_bytes=processed_bytes,
            is_synthetic=is_synthetic,
            preprocessing_applied=applied,
        )

    def process_extracted_video_frame(
        self,
        extracted: ExtractedVideoFrame,
        telemetry: DroneTelemetry,
        *,
        frame_id: str,
        options: ImagePreprocessingOptions | None = None,
    ) -> ProcessedFrame:
        """Validate and preprocess an ExtractedVideoFrame paired with synced telemetry."""
        opts = options or self._default_options()
        file_name = (
            f"{Path(extracted.source_video_path).stem}"
            f"_f{extracted.frame_index:06d}.jpg"
        )
        original_meta = ImageMetadata(
            file_name=file_name,
            mime_type=extracted.mime_type,
            width=extracted.width,
            height=extracted.height,
            size_bytes=len(extracted.image_bytes),
            sha256=hashlib.sha256(extracted.image_bytes).hexdigest(),
        )
        synced_telemetry = telemetry.model_copy(update={"frame_id": frame_id})
        record = FrameRecord(
            frame_id=frame_id,
            source_path=f"{extracted.source_video_path}#frame={extracted.frame_index}",
            telemetry=synced_telemetry,
            image=original_meta,
        )
        loaded = LoadedFrame(record=record, image_bytes=extracted.image_bytes)
        return self.preprocess_loaded_frame(loaded, options=opts)

    def _default_options(self) -> ImagePreprocessingOptions:
        return ImagePreprocessingOptions(
            target_width=self._config.target_width,
            target_height=self._config.target_height,
            preserve_aspect_ratio=self._config.preserve_aspect_ratio,
            jpeg_quality=self._config.jpeg_quality,
        )

    @staticmethod
    def _transform_bytes(
        *,
        raw_bytes: bytes,
        file_name: str,
        options: ImagePreprocessingOptions,
    ) -> tuple[bytes, ImageMetadata, dict[str, Any]]:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.verify()
            with Image.open(io.BytesIO(raw_bytes)) as img:
                orig_size = img.size
                rgb_img = img.convert("RGB")
        except (UnidentifiedImageError, OSError, SyntaxError) as exc:
            raise ImageProcessingError(f"Unreadable image '{file_name}': {exc}") from exc

        resized = rgb_img
        if options.target_width is not None or options.target_height is not None:
            target_w = options.target_width or orig_size[0]
            target_h = options.target_height or orig_size[1]
            if orig_size != (target_w, target_h):
                if options.preserve_aspect_ratio:
                    resized = rgb_img.copy()
                    resized.thumbnail((target_w, target_h), Image.Resampling.LANCZOS)
                else:
                    resized = rgb_img.resize(
                        (target_w, target_h), Image.Resampling.LANCZOS
                    )

        out_buf = io.BytesIO()
        resized.save(out_buf, format="JPEG", quality=options.jpeg_quality)
        out_bytes = out_buf.getvalue()
        new_w, new_h = resized.size

        processed_meta = ImageMetadata(
            file_name=file_name,
            mime_type="image/jpeg",
            width=new_w,
            height=new_h,
            size_bytes=len(out_bytes),
            sha256=hashlib.sha256(out_bytes).hexdigest(),
        )
        applied = {
            "resized_from": list(orig_size),
            "resized_to": [new_w, new_h],
            "aspect_preserved": options.preserve_aspect_ratio,
            "jpeg_quality": options.jpeg_quality,
        }
        return out_bytes, processed_meta, applied
