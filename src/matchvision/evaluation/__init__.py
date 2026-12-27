"""Detection evaluation stage (Milestone 2.4)."""

from matchvision.evaluation.evaluator import (
    evaluate_detection_run,
    load_ground_truth_json,
    load_ground_truth_yolo_dir,
)
from matchvision.evaluation.metrics import (
    compute_iou,
    evaluate_class_detections,
    summarize_count_distribution,
)

__all__ = [
    "compute_iou",
    "evaluate_class_detections",
    "evaluate_detection_run",
    "load_ground_truth_json",
    "load_ground_truth_yolo_dir",
    "summarize_count_distribution",
]
