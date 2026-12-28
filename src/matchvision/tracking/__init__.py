"""Multi-object tracking stage (Milestone 3: ByteTrack baseline & BoT-SORT with CMC)."""

from matchvision.tracking.association import compute_iou_matrix, match_tracks_and_detections
from matchvision.tracking.botsort import BoTSORTTracker
from matchvision.tracking.bytetrack import ByteTracker
from matchvision.tracking.cmc import (
    CMCResult,
    SparseOpticalFlowCMC,
    apply_affine_to_box_xyxy,
    validate_affine_matrix,
)
from matchvision.tracking.comparison import generate_tracker_comparison
from matchvision.tracking.kalman import KalmanBoxTracker
from matchvision.tracking.models import FrameTracks, TrackingSummary, TrackRecord
from matchvision.tracking.runner import load_detections_sorted, run_tracking

__all__ = [
    "BoTSORTTracker",
    "ByteTracker",
    "CMCResult",
    "FrameTracks",
    "KalmanBoxTracker",
    "SparseOpticalFlowCMC",
    "TrackRecord",
    "TrackingSummary",
    "apply_affine_to_box_xyxy",
    "compute_iou_matrix",
    "generate_tracker_comparison",
    "load_detections_sorted",
    "match_tracks_and_detections",
    "run_tracking",
    "validate_affine_matrix",
]
