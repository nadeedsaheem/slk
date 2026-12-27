"""Unit tests for Kalman box filter and IoU/matching utilities (Stage 1)."""

from __future__ import annotations

import numpy as np
import pytest

from matchvision.tracking.association import compute_iou_matrix, match_tracks_and_detections
from matchvision.tracking.kalman import KalmanBoxTracker


def test_kalman_predict_and_update_tracks_constant_velocity() -> None:
    tracker = KalmanBoxTracker([10.0, 20.0, 30.0, 60.0])
    # Move box right by +5 px/frame
    for step in range(1, 5):
        pred = tracker.predict()
        assert pred.shape == (4,)
        updated = tracker.update([10.0 + step * 5.0, 20.0, 30.0 + step * 5.0, 60.0])
        assert updated[0] > 10.0

    # After moving right consistently, next prediction should continue right.
    next_pred = tracker.predict()
    assert next_pred[0] > 30.0


def test_compute_iou_matrix_exact() -> None:
    iou = compute_iou_matrix([[0, 0, 10, 10], [20, 20, 30, 30]], [[5, 0, 15, 10]])
    assert iou.shape == (2, 1)
    assert iou[0, 0] == pytest.approx(1.0 / 3.0)
    assert iou[1, 0] == pytest.approx(0.0)


def test_match_tracks_and_detections() -> None:
    matched, unmatched_t, unmatched_d = match_tracks_and_detections(
        track_boxes=[[0, 0, 10, 10], [100, 100, 110, 110]],
        det_boxes=[[1, 1, 11, 11], [200, 200, 210, 210]],
        iou_thresh=0.3,
    )
    assert matched == [(0, 0)]
    assert unmatched_t == [1]
    assert unmatched_d == [1]
