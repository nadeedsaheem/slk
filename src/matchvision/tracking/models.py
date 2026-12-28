"""Data models for Milestone 3 multi-object tracking."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class TrackRecord:
    """Snapshot of a single track at a given normalized video frame."""

    track_id: int
    scene_segment_id: int
    state: str  # "new" | "active" | "lost" | "terminated"
    class_name: str
    xyxy: list[float]
    center_xy: list[float]
    foot_xy: list[float]
    confidence: float
    age_frames: int
    hits: int
    time_since_update: int
    is_predicted: bool
    frame_index: int
    timestamp_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FrameTracks:
    """Explicit per-frame tracking output (emitted for EVERY input frame)."""

    frame_index: int
    timestamp_sec: float
    domain: str
    tracker: str
    scene_segment_id: int
    scene_state: str
    skipped: bool
    reset_reason: str | None
    tracks: list[TrackRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp_sec": round(self.timestamp_sec, 4),
            "domain": self.domain,
            "tracker": self.tracker,
            "scene_segment_id": self.scene_segment_id,
            "scene_state": self.scene_state,
            "skipped": self.skipped,
            "reset_reason": self.reset_reason,
            "tracks": [t.to_dict() for t in self.tracks],
        }


@dataclass
class TrackingSummary:
    """Run metadata and ground-truth-free tracking diagnostics."""

    generated_at_utc: str
    domain: str
    tracker: str
    fps: float
    max_lost_frames: int
    track_buffer_sec: float
    max_uncertain_duration_sec: float
    uncertain_policy: str
    source_detections_jsonl: str
    total_frames_in_output: int
    frames_tracked: int
    frames_skipped: int
    frames_uncertain: int
    total_unique_track_ids: int
    scene_segments_count: int
    resets_by_reason: dict[str, int]
    processing_time_sec: float
    tracking_fps: float
    active_tracks_per_tracked_frame: dict[str, Any]
    track_duration_frames: dict[str, Any]
    frame_mapping: dict[str, Any] | None
    config_snapshot: dict[str, Any]
    cmc_stats: dict[str, Any] | None = None
    output_paths: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
