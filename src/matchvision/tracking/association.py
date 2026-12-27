"""IoU matrix computation and linear assignment for ByteTrack association."""

from __future__ import annotations

import numpy as np


def compute_iou_matrix(
    boxes_a: list[list[float]] | np.ndarray,
    boxes_b: list[list[float]] | np.ndarray,
) -> np.ndarray:
    """Compute pairwise IoU matrix of shape (len(boxes_a), len(boxes_b))."""
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)

    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def _greedy_match(iou_matrix: np.ndarray, iou_thresh: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Pure-NumPy greedy maximum-IoU matching fallback when SciPy is unavailable."""
    n_rows, n_cols = iou_matrix.shape
    matched: list[tuple[int, int]] = []
    used_rows: set[int] = set()
    used_cols: set[int] = set()

    if n_rows > 0 and n_cols > 0:
        flat_indices = np.argsort(iou_matrix.ravel())[::-1]
        for flat_idx in flat_indices:
            r = int(flat_idx // n_cols)
            c = int(flat_idx % n_cols)
            if r in used_rows or c in used_cols:
                continue
            if iou_matrix[r, c] < iou_thresh:
                break
            matched.append((r, c))
            used_rows.add(r)
            used_cols.add(c)

    unmatched_rows = [r for r in range(n_rows) if r not in used_rows]
    unmatched_cols = [c for c in range(n_cols) if c not in used_cols]
    return matched, unmatched_rows, unmatched_cols


def match_tracks_and_detections(
    track_boxes: list[list[float]],
    det_boxes: list[list[float]],
    iou_thresh: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Associate tracks to detections using Hungarian assignment (SciPy) or greedy fallback."""
    n_tracks = len(track_boxes)
    n_dets = len(det_boxes)
    if n_tracks == 0 or n_dets == 0:
        return [], list(range(n_tracks)), list(range(n_dets))

    iou_matrix = compute_iou_matrix(track_boxes, det_boxes)

    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError:
        return _greedy_match(iou_matrix, iou_thresh)

    row_ind, col_ind = linear_sum_assignment(1.0 - iou_matrix)
    matched: list[tuple[int, int]] = []
    unmatched_tracks = set(range(n_tracks))
    unmatched_dets = set(range(n_dets))

    for r, c in zip(row_ind, col_ind, strict=False):
        if iou_matrix[r, c] >= iou_thresh:
            matched.append((int(r), int(c)))
            unmatched_tracks.discard(int(r))
            unmatched_dets.discard(int(c))

    return matched, sorted(unmatched_tracks), sorted(unmatched_dets)
