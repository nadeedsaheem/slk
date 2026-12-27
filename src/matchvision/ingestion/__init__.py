"""Video ingestion, frame extraction, and inspection modules (Milestone 1)."""

from matchvision.ingestion.frame_extractor import (
    FrameExtractionResult,
    assess_frame_integrity,
    assess_frame_quality,
    compute_sample_indices,
    extract_and_check_frames,
)
from matchvision.ingestion.inspector import inspect_video
from matchvision.ingestion.models import (
    FrameAnomalyRecord,
    FrameSample,
    InspectionReport,
    VideoMetadata,
)
from matchvision.ingestion.video_reader import VideoReader, VideoReadError

__all__ = [
    "FrameAnomalyRecord",
    "FrameExtractionResult",
    "FrameSample",
    "InspectionReport",
    "VideoMetadata",
    "VideoReadError",
    "VideoReader",
    "assess_frame_integrity",
    "assess_frame_quality",
    "compute_sample_indices",
    "extract_and_check_frames",
    "inspect_video",
]
