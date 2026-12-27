"""Structured data models for Milestone 1 video ingestion and inspection."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class VideoMetadata:
    """Technical metadata extracted from a video container."""

    file_path: str
    file_name: str
    file_size_bytes: int
    width: int
    height: int
    aspect_ratio: float
    fps: float
    frame_count: int
    duration_sec: float
    codec_fourcc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FrameSample:
    """In-memory representation of a successfully decoded sampled frame."""

    frame_index: int
    timestamp_sec: float
    image: np.ndarray
    mean_brightness: float
    std_brightness: float
    is_suspicious: bool = False
    suspicion_reasons: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class FrameAnomalyRecord:
    """Record describing either a corrupted (failed) frame or a suspicious frame.

    Categories:
      - category="corrupted": Actual decode failure, None frame, empty buffer,
        invalid dtype/NaN, or unexpected shape mismatch.
      - category="suspicious": Validly decoded frame flagged as low-information
        (e.g., very dark fade, overexposed frame, or uniform broadcast slate).
        Suspicious frames are NOT classified as corrupted.
    """

    frame_index: int
    timestamp_sec: float | None
    category: str
    reasons: list[str]
    mean_brightness: float | None = None
    std_brightness: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FrameSegment:
    """Contiguous range of flagged frames (corrupted or suspicious)."""

    start_frame: int
    end_frame: int
    start_sec: float | None
    end_sec: float | None
    frame_count: int
    category: str
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InspectionReport:
    """Full JSON-serializable report produced by the video inspection pipeline."""

    generated_at_utc: str
    processing_time_sec: float
    video_metadata: VideoMetadata
    summary: dict[str, Any]
    sampling: dict[str, Any]
    quality_check_thresholds: dict[str, Any]
    failed_frames: list[FrameAnomalyRecord] = field(default_factory=list)
    suspicious_frames: list[FrameAnomalyRecord] = field(default_factory=list)
    failed_segments: list[FrameSegment] = field(default_factory=list)
    suspicious_segments: list[FrameSegment] = field(default_factory=list)
    output_paths: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at_utc": self.generated_at_utc,
            "processing_time_sec": round(self.processing_time_sec, 4),
            "video_metadata": self.video_metadata.to_dict(),
            "summary": self.summary,
            "sampling": self.sampling,
            "quality_check_thresholds": self.quality_check_thresholds,
            "failed_frames": [item.to_dict() for item in self.failed_frames],
            "suspicious_frames": [item.to_dict() for item in self.suspicious_frames],
            "failed_segments": [item.to_dict() for item in self.failed_segments],
            "suspicious_segments": [item.to_dict() for item in self.suspicious_segments],
            "output_paths": self.output_paths,
            "warnings": self.warnings,
        }
