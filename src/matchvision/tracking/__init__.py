"""Multi-object tracking stage (Milestone 3: ByteTrack baseline)."""

from matchvision.tracking.association import compute_iou_matrix, match_tracks_and_detections
from matchvision.tracking.bytetrack import ByteTracker
from matchvision.tracking.kalman import KalmanBoxTracker
from matchvision.tracking.models import FrameTracks, TrackingSummary, TrackRecord
from matchvision.tracking.runner import load_detections_sorted, run_tracking

__all__ = [
    "ByteTracker",
    "FrameTracks",
    "KalmanBoxTracker",
    "TrackRecord",
    "TrackingSummary",
    "compute_iou_matrix",
    "load_detections_sorted",
    "match_tracks_and_detections",
    "run_tracking",
]
