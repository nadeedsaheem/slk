"""Data models for Milestone 4.1: Roster, Tracklets, and Crop Quality Assessment."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class TeamEntry:
    team_id: str
    name: str
    side: str  # "home" | "away"
    primary_kit_color_hex: str | None = None
    gk_kit_color_hex: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PlayerEntry:
    roster_player_id: str
    global_player_id: str
    full_name: str
    jersey_number: int
    team_id: str
    role: str = "outfield"  # "outfield" | "goalkeeper"
    is_starter: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RosterTimelineEvent:
    event_type: str  # "start" | "sub_in" | "sub_out" | "red_card"
    roster_player_id: str
    frame_index: int
    timestamp_sec: float | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MatchRoster:
    match_id: str
    domain: str  # "efootball" | "real_broadcast"
    is_template: bool
    verification_status: str  # "unverified_template" | "verified"
    teams: list[TeamEntry] = field(default_factory=list)
    players: list[PlayerEntry] = field(default_factory=list)
    timeline_events: list[RosterTimelineEvent] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "domain": self.domain,
            "is_template": self.is_template,
            "verification_status": self.verification_status,
            "teams": [t.to_dict() for t in self.teams],
            "players": [p.to_dict() for p in self.players],
            "timeline_events": [e.to_dict() for e in self.timeline_events],
            "notes": self.notes,
        }


@dataclass(frozen=True)
class TrackletObservation:
    """Single active (non-predicted) BoT-SORT observation inside a tracklet."""

    frame_index: int
    timestamp_sec: float
    xyxy: list[float]
    center_xy: list[float]
    foot_xy: list[float]
    confidence: float
    class_name: str
    scene_state: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Tracklet:
    """Immutable short-term tracklet keyed strictly by (scene_segment_id, track_id)."""

    tracklet_id: str  # canonical key: "seg{scene_segment_id:03d}_trk{track_id:06d}"
    scene_segment_id: int
    track_id: int
    domain: str
    tracker: str
    class_name: str
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    duration_sec: float
    active_frame_count: int
    frame_span: int
    internal_gap_count: int
    median_box_height_px: float
    median_box_width_px: float
    mean_confidence: float
    observations: list[TrackletObservation] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "tracklet_id": self.tracklet_id,
            "scene_segment_id": self.scene_segment_id,
            "track_id": self.track_id,
            "domain": self.domain,
            "tracker": self.tracker,
            "class_name": self.class_name,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "start_sec": round(self.start_sec, 4),
            "end_sec": round(self.end_sec, 4),
            "duration_sec": round(self.duration_sec, 4),
            "active_frame_count": self.active_frame_count,
            "frame_span": self.frame_span,
            "internal_gap_count": self.internal_gap_count,
            "median_box_height_px": round(self.median_box_height_px, 2),
            "median_box_width_px": round(self.median_box_width_px, 2),
            "mean_confidence": round(self.mean_confidence, 4),
        }

    def to_dict(self) -> dict[str, Any]:
        data = self.to_summary_dict()
        data["observations"] = [obs.to_dict() for obs in self.observations]
        return data


@dataclass(frozen=True)
class CropQualityConfig:
    min_width_px: int = 16
    min_height_px: int = 36
    min_laplacian_var: float = 25.0
    blur_norm_ref: float = 200.0
    border_margin_px: int = 2
    max_peer_overlap_iou: float = 0.45
    max_hud_ioa: float = 0.35
    crop_padding_ratio: float = 0.05
    max_crops_per_tracklet: int = 12
    temporal_bins: int = 4
    save_crops: bool = True
    jpeg_quality: int = 92


@dataclass(frozen=True)
class CropQualityResult:
    """Image suitability assessment (NOT evidence of player identity)."""

    accepted: bool
    quality_score: float
    width_px: int
    height_px: int
    laplacian_var: float
    sharpness_score: float
    size_score: float
    border_touch: bool
    max_peer_overlap_iou: float
    hud_overlap: bool
    rejection_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CropRecord:
    """Full provenance record for a single candidate/saved player crop."""

    crop_id: str
    tracklet_id: str
    scene_segment_id: int
    track_id: int
    source_frame_index: int
    timestamp_sec: float
    xyxy: list[float]
    crop_xyxy: list[int]
    detection_confidence: float
    temporal_bin: int
    rank_in_tracklet: int | None
    selected_for_tracklet: bool
    saved_path: str | None
    quality: CropQualityResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "crop_id": self.crop_id,
            "tracklet_id": self.tracklet_id,
            "scene_segment_id": self.scene_segment_id,
            "track_id": self.track_id,
            "source_frame_index": self.source_frame_index,
            "timestamp_sec": round(self.timestamp_sec, 4),
            "xyxy": self.xyxy,
            "crop_xyxy": self.crop_xyxy,
            "detection_confidence": round(self.detection_confidence, 4),
            "temporal_bin": self.temporal_bin,
            "rank_in_tracklet": self.rank_in_tracklet,
            "selected_for_tracklet": self.selected_for_tracklet,
            "saved_path": self.saved_path,
            "quality": self.quality.to_dict(),
            "quality_note": "Image suitability score only; NOT evidence of player identity.",
        }
