"""Pretrained YOLO object detection stage (Milestone 2.3)."""

from matchvision.detection.detector import DetectionDependencyError, YOLODetector
from matchvision.detection.models import Detection, DetectionSummary, FrameDetections
from matchvision.detection.runner import run_detection

__all__ = [
    "Detection",
    "DetectionDependencyError",
    "DetectionSummary",
    "FrameDetections",
    "YOLODetector",
    "run_detection",
]
