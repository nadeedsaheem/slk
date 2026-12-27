"""Safe OpenCV video reader for validating MP4 inputs and reading metadata."""

from __future__ import annotations

import logging
from pathlib import Path
from types import TracebackType

import cv2
import numpy as np

from matchvision.ingestion.models import VideoMetadata

logger = logging.getLogger("matchvision.ingestion.video_reader")

SUPPORTED_EXTENSIONS = {".mp4", ".m4v", ".mov", ".avi", ".mkv"}


class VideoReadError(RuntimeError):
    """Raised when a video file cannot be located, validated, or opened."""


def _decode_fourcc(fourcc_value: float) -> str:
    """Convert OpenCV's numeric FOURCC code into a printable 4-character string."""
    code = int(fourcc_value)
    chars = [chr((code >> (8 * i)) & 0xFF) for i in range(4)]
    text = "".join(c if 32 <= ord(c) <= 126 else "?" for c in chars).strip()
    return text or "unknown"


class VideoReader:
    """Context-managed wrapper around `cv2.VideoCapture` with validation and metadata."""

    def __init__(self, video_path: str | Path, strict_mp4: bool = False) -> None:
        self.path = Path(video_path)
        self.strict_mp4 = strict_mp4
        self._cap: cv2.VideoCapture | None = None
        self._metadata: VideoMetadata | None = None

    def open(self) -> VideoReader:
        """Validate the input path and open the video stream."""
        if not self.path.exists():
            raise VideoReadError(f"Video file not found: {self.path}")
        if not self.path.is_file():
            raise VideoReadError(f"Video path is not a regular file: {self.path}")

        suffix = self.path.suffix.lower()
        if self.strict_mp4 and suffix != ".mp4":
            raise VideoReadError(
                f"Expected an MP4 file, got '{self.path.suffix}' ({self.path.name})."
            )
        if suffix not in SUPPORTED_EXTENSIONS:
            logger.warning(
                "Unusual video extension '%s' for %s; attempting to open anyway.",
                suffix or "<none>",
                self.path.name,
            )

        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            cap.release()
            raise VideoReadError(f"OpenCV could not open video file: {self.path}")

        self._cap = cap
        self._metadata = self._read_metadata(cap)
        logger.info(
            "Opened %s (%dx%d @ %.3f FPS, %d frames, %.2fs, codec=%s)",
            self._metadata.file_name,
            self._metadata.width,
            self._metadata.height,
            self._metadata.fps,
            self._metadata.frame_count,
            self._metadata.duration_sec,
            self._metadata.codec_fourcc,
        )
        return self

    def _read_metadata(self, cap: cv2.VideoCapture) -> VideoMetadata:
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        fourcc = _decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC))

        aspect_ratio = round(width / height, 4) if height > 0 else 0.0
        duration_sec = round(frame_count / fps, 4) if fps > 0 and frame_count > 0 else 0.0

        return VideoMetadata(
            file_path=str(self.path.resolve()),
            file_name=self.path.name,
            file_size_bytes=self.path.stat().st_size,
            width=width,
            height=height,
            aspect_ratio=aspect_ratio,
            fps=round(fps, 4),
            frame_count=frame_count,
            duration_sec=duration_sec,
            codec_fourcc=fourcc,
        )

    @property
    def metadata(self) -> VideoMetadata:
        if self._metadata is None:
            raise VideoReadError("VideoReader must be opened before accessing metadata.")
        return self._metadata

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def read_next(self) -> tuple[bool, np.ndarray | None]:
        """Read the next sequential frame from the stream."""
        if self._cap is None:
            raise VideoReadError("VideoReader is not open.")
        return self._cap.read()

    def read_frame_at(self, frame_index: int) -> tuple[bool, np.ndarray | None]:
        """Seek to a specific 0-based frame index and decode that frame."""
        if self._cap is None:
            raise VideoReadError("VideoReader is not open.")
        if frame_index < 0:
            raise ValueError(f"frame_index must be >= 0, got {frame_index}.")
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        return self._cap.read()

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> VideoReader:
        return self.open()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
