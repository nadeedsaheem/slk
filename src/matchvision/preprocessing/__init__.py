"""Video preprocessing and multi-signal gameplay scene filtering (Milestone 2)."""

from matchvision.preprocessing.models import (
    FrameRateProbeResult,
    FrameSceneDecision,
    GameplayFilterReport,
    PreprocessManifest,
    SceneSegment,
)
from matchvision.preprocessing.normalizer import (
    PreprocessingError,
    analyze_pts_deltas,
    build_ffmpeg_cfr_command,
    map_processed_to_source_frame,
    normalize_video,
    probe_frame_rate,
    should_normalize_video,
)
from matchvision.preprocessing.scene_filter import (
    analyze_gameplay_scenes,
    classify_frame_signals,
    compute_box_mask_ioa,
    compute_frame_signals,
    group_scene_decisions,
    is_box_in_hud_mask,
    smooth_scene_decisions,
)

__all__ = [
    "FrameRateProbeResult",
    "FrameSceneDecision",
    "GameplayFilterReport",
    "PreprocessManifest",
    "PreprocessingError",
    "SceneSegment",
    "analyze_gameplay_scenes",
    "analyze_pts_deltas",
    "build_ffmpeg_cfr_command",
    "classify_frame_signals",
    "compute_box_mask_ioa",
    "compute_frame_signals",
    "group_scene_decisions",
    "is_box_in_hud_mask",
    "map_processed_to_source_frame",
    "normalize_video",
    "probe_frame_rate",
    "should_normalize_video",
    "smooth_scene_decisions",
]
