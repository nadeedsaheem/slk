"""Data models for Milestone 2 video preprocessing and gameplay scene filtering."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class FrameRateProbeResult:
    """Detailed frame-rate and VFR evidence gathered via ffprobe."""

    r_frame_rate: float | None
    avg_frame_rate: float | None
    header_rate_mismatch: bool
    pts_samples_count: int
    median_pts_delta_sec: float | None
    pts_delta_std_sec: float | None
    pts_jitter_ratio: float | None
    is_vfr_confirmed: bool | None
    probe_method: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PreprocessManifest:
    """Manifest describing a non-destructive CFR normalization run."""

    generated_at_utc: str
    source_video: str
    output_video: str
    conversion_performed: bool
    conversion_reason: str
    target_fps: float
    source_fps: float
    source_frame_count: int
    source_duration_sec: float
    output_fps: float
    output_frame_count: int
    output_duration_sec: float
    duration_delta_sec: float
    processing_time_sec: float
    probe: FrameRateProbeResult
    frame_mapping: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at_utc": self.generated_at_utc,
            "source_video": self.source_video,
            "output_video": self.output_video,
            "conversion_performed": self.conversion_performed,
            "conversion_reason": self.conversion_reason,
            "target_fps": self.target_fps,
            "source_fps": self.source_fps,
            "source_frame_count": self.source_frame_count,
            "source_duration_sec": self.source_duration_sec,
            "output_fps": self.output_fps,
            "output_frame_count": self.output_frame_count,
            "output_duration_sec": self.output_duration_sec,
            "duration_delta_sec": round(self.duration_delta_sec, 4),
            "processing_time_sec": round(self.processing_time_sec, 4),
            "probe": self.probe.to_dict(),
            "frame_mapping": self.frame_mapping,
            "warnings": self.warnings,
        }


@dataclass(frozen=True)
class FrameSceneDecision:
    """Per-frame multi-signal scene classification decision."""

    frame_index: int
    timestamp_sec: float
    state: str  # "active_gameplay" | "uncertain" | "non_gameplay"
    mean_brightness: float
    green_ratio: float
    white_panel_ratio: float
    scene_diff: float | None
    is_scene_cut: bool
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SceneSegment:
    """Contiguous range of frames sharing a scene classification state."""

    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    frame_count: int
    state: str
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GameplayFilterReport:
    """Output report from multi-signal gameplay scene filtering."""

    generated_at_utc: str
    video_path: str
    fps: float
    total_frames: int
    processing_time_sec: float
    summary: dict[str, Any]
    thresholds: dict[str, Any]
    segments: list[SceneSegment] = field(default_factory=list)
    frame_decisions_path: str | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at_utc": self.generated_at_utc,
            "video_path": self.video_path,
            "fps": self.fps,
            "total_frames": self.total_frames,
            "processing_time_sec": round(self.processing_time_sec, 4),
            "summary": self.summary,
            "thresholds": self.thresholds,
            "segments": [seg.to_dict() for seg in self.segments],
            "frame_decisions_path": self.frame_decisions_path,
            "warnings": self.warnings,
        }
