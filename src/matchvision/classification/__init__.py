"""Global player identification modules (Milestone 4.1: Roster, Tracklets & Crop QA)."""

from matchvision.classification.crop_extractor import (
    assess_crop_quality,
    compute_padded_crop_box,
    extract_tracklet_crops,
    rank_and_select_diverse_crops,
    select_candidate_observations,
)
from matchvision.classification.models import (
    CropQualityConfig,
    CropQualityResult,
    CropRecord,
    MatchRoster,
    PlayerEntry,
    RosterTimelineEvent,
    TeamEntry,
    Tracklet,
    TrackletObservation,
)
from matchvision.classification.roster import (
    RosterValidationError,
    get_on_pitch_player_ids,
    load_roster,
    validate_roster,
)
from matchvision.classification.tracklets import (
    build_tracklets_from_jsonl,
    make_tracklet_id,
    summarize_tracklets,
)

__all__ = [
    "CropQualityConfig",
    "CropQualityResult",
    "CropRecord",
    "MatchRoster",
    "PlayerEntry",
    "RosterTimelineEvent",
    "RosterValidationError",
    "TeamEntry",
    "Tracklet",
    "TrackletObservation",
    "assess_crop_quality",
    "build_tracklets_from_jsonl",
    "compute_padded_crop_box",
    "extract_tracklet_crops",
    "get_on_pitch_player_ids",
    "load_roster",
    "make_tracklet_id",
    "rank_and_select_diverse_crops",
    "select_candidate_observations",
    "summarize_tracklets",
    "validate_roster",
]
