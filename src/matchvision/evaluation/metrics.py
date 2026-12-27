"""Pure-NumPy object detection evaluation metrics (IoU, P/R/F1, AP, mAP, count stats)."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_iou(
    box_a: list[float] | tuple[float, float, float, float],
    box_b: list[float] | tuple[float, float, float, float],
) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def _compute_ap_all_points(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute Average Precision using continuous all-point envelope interpolation."""
    if recalls.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_class_detections(
    gt_by_frame: dict[int, list[list[float]]],
    preds_by_frame: dict[int, list[tuple[list[float], float]]],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute TP, FP, FN, Precision, Recall, F1, and AP for a single class."""
    total_gt = sum(len(boxes) for boxes in gt_by_frame.values())
    all_preds: list[tuple[float, int, list[float]]] = []
    for fidx, items in preds_by_frame.items():
        for xyxy, conf in items:
            all_preds.append((conf, fidx, xyxy))
    all_preds.sort(key=lambda item: item[0], reverse=True)

    matched: dict[int, set[int]] = {fidx: set() for fidx in gt_by_frame}
    tp_flags = np.zeros(len(all_preds), dtype=np.float64)
    fp_flags = np.zeros(len(all_preds), dtype=np.float64)

    for idx, (_, fidx, pred_box) in enumerate(all_preds):
        gt_boxes = gt_by_frame.get(fidx, [])
        best_iou = 0.0
        best_gt_idx = -1
        used = matched.get(fidx, set())
        for g_idx, g_box in enumerate(gt_boxes):
            if g_idx in used:
                continue
            iou = compute_iou(pred_box, g_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = g_idx
        if best_iou >= iou_threshold and best_gt_idx >= 0:
            tp_flags[idx] = 1.0
            matched.setdefault(fidx, set()).add(best_gt_idx)
        else:
            fp_flags[idx] = 1.0

    tp = int(tp_flags.sum())
    fp = int(fp_flags.sum())
    fn = max(0, total_gt - tp)

    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = (tp / total_gt) if total_gt > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    if total_gt > 0 and len(all_preds) > 0:
        cum_tp = np.cumsum(tp_flags)
        cum_fp = np.cumsum(fp_flags)
        rec_curve = cum_tp / float(total_gt)
        prec_curve = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
        ap = _compute_ap_all_points(rec_curve, prec_curve)
    else:
        ap = 0.0

    return {
        "ground_truth_count": total_gt,
        "prediction_count": len(all_preds),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "ap": round(ap, 4),
    }


def summarize_count_distribution(
    counts: list[int],
    expected_min: int | None = None,
    expected_max: int | None = None,
) -> dict[str, Any]:
    """Summarize per-frame detection counts for sanity-checking FP spikes / missed players."""
    if not counts:
        return {
            "frames_measured": 0,
            "min": 0,
            "median": 0.0,
            "mean": 0.0,
            "p95": 0.0,
            "max": 0,
            "below_expected_count": 0,
            "above_expected_count": 0,
        }
    arr = np.asarray(counts, dtype=np.float64)
    below = int(np.sum(arr < expected_min)) if expected_min is not None else 0
    above = int(np.sum(arr > expected_max)) if expected_max is not None else 0
    return {
        "frames_measured": int(arr.size),
        "min": int(arr.min()),
        "median": round(float(np.median(arr)), 2),
        "mean": round(float(arr.mean()), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "max": int(arr.max()),
        "below_expected_count": below,
        "above_expected_count": above,
    }
