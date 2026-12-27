"""Structured data models for Milestone 2 pretrained object detection."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Detection:
    """Single detected object bounding box (COCO class label preserved)."""

    xyxy: list[float]
    confidence: float
    class_id: int
    class_name: str  # e.g., "person" or "sports_ball" (do NOT relabel person as player)
    filtered_by_hud: bool = False
    hud_mask_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FrameDetections:
    """Detections and metadata for one video frame."""

    frame_index: int
    timestamp_sec: float
    domain: str
    scene_state: str  # "active_gameplay" | "uncertain" | "non_gameplay" | "unfiltered"
    skipped: bool
    inference_ms: float
    detections: list[Detection] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp_sec": round(self.timestamp_sec, 4),
            "domain": self.domain,
            "scene_state": self.scene_state,
            "skipped": self.skipped,
            "inference_ms": round(self.inference_ms, 3),
            "detections": [d.to_dict() for d in self.detections],
        }


@dataclass
class DetectionSummary:
    """Summary metadata and runtime statistics for a detection run."""

    generated_at_utc: str
    domain: str
    model_name: str
    device: str
    video_path: str
    fps: float
    total_frames_read: int
    frames_processed: int
    frames_skipped_scene_filter: int
    frames_skipped_stride: int
    processing_time_sec: float
    avg_inference_ms: float
    p95_inference_ms: float
    model_fps: float
    effective_fps: float
    kept_detections_by_class: dict[str, int]
    hud_filtered_detections_count: int
    config_snapshot: dict[str, Any]
    output_paths: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
