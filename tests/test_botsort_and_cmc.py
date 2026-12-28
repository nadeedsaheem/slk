"""CPU-only unit tests for Stage 5 BoT-SORT, CMC reliability checks, and comparison report."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from matchvision.config import HudMaskRegion, MatchVisionConfig, TrackingConfig
from matchvision.tracking.botsort import BoTSORTTracker
from matchvision.tracking.cmc import (
    SparseOpticalFlowCMC,
    apply_affine_to_box_xyxy,
    validate_affine_matrix,
)
from matchvision.tracking.comparison import generate_tracker_comparison
from matchvision.tracking.runner import run_tracking


def _make_textured_bg(width: int = 320, height: int = 180, shift_x: int = 0) -> np.ndarray:
    """Create a rich background pattern with pitch-like markings for reliable optical flow."""
    rng = np.random.default_rng(42)
    base_w = width + 120
    canvas = np.full((height, base_w, 3), (40, 120, 40), dtype=np.uint8)
    # Deterministic background texture corners (simulates stadium lines/grass stripes)
    for _ in range(180):
        x = int(rng.integers(0, base_w - 6))
        y = int(rng.integers(0, height - 6))
        cv2.rectangle(canvas, (x, y), (x + 5, y + 5), (220, 230, 220), -1)
    start = max(0, min(120, 40 - shift_x))
    return canvas[:, start : start + width].copy()


def test_validate_affine_matrix_limits() -> None:
    good = np.array([[1.0, 0.0, 10.0], [0.0, 1.0, -5.0]], dtype=np.float64)
    ok, reason, tx, ty, rot, scale = validate_affine_matrix(good, 100.0, 10.0, 0.85, 1.15)
    assert ok is True and reason == "ok"
    assert tx == pytest.approx(10.0) and ty == pytest.approx(-5.0)
    assert rot == pytest.approx(0.0) and scale == pytest.approx(1.0)

    too_far = np.array([[1.0, 0.0, 250.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    ok, reason, *_ = validate_affine_matrix(too_far, 100.0, 10.0, 0.85, 1.15)
    assert ok is False and reason == "exceeds_max_translation"

    nan_mat = np.array([[np.nan, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    ok, reason, *_ = validate_affine_matrix(nan_mat, 100.0, 10.0, 0.85, 1.15)
    assert ok is False and reason == "non_finite_or_invalid_shape"

    bad_det = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    ok, reason, *_ = validate_affine_matrix(bad_det, 100.0, 10.0, 0.85, 1.15)
    assert ok is False and reason == "degenerate_determinant"


def test_apply_affine_to_box_xyxy() -> None:
    shift = np.array([[1.0, 0.0, 15.0], [0.0, 1.0, -5.0]], dtype=np.float64)
    warped = apply_affine_to_box_xyxy([10.0, 20.0, 30.0, 60.0], shift)
    assert warped == pytest.approx([25.0, 15.0, 45.0, 55.0])


def test_cmc_estimates_pan_and_blocks_non_consecutive_frames() -> None:
    cfg = TrackingConfig(
        cmc_enabled=True,
        cmc_downscale=1.0,
        cmc_min_features=15,
        cmc_min_inliers=10,
        cmc_min_inlier_ratio=0.5,
    )
    hud = [HudMaskRegion(name="joystick", box_norm=(0.0, 0.7, 0.25, 1.0))]
    cmc = SparseOpticalFlowCMC(cfg, hud_masks=hud)

    f0 = _make_textured_bg(shift_x=0)
    f1 = _make_textured_bg(shift_x=16)  # camera panned right -> background moves +16px

    r0 = cmc.estimate(f0, frame_index=100, exclude_boxes_xyxy=[[80, 40, 100, 90]])
    assert r0.applied is False and r0.reason == "first_frame_after_reset"

    r1 = cmc.estimate(f1, frame_index=101, exclude_boxes_xyxy=[[96, 40, 116, 90]])
    assert r1.applied is True
    assert r1.tx_px == pytest.approx(16.0, abs=1.5)

    # Non-consecutive frame MUST fall back and never estimate motion across a gap.
    r_gap = cmc.estimate(f0, frame_index=105)
    assert r_gap.applied is False and r_gap.reason == "non_consecutive_frame"

    # Reset clears previous frame.
    cmc.reset()
    r_after = cmc.estimate(f0, frame_index=106)
    assert r_after.applied is False and r_after.reason == "first_frame_after_reset"


def test_cmc_falls_back_on_blank_frame() -> None:
    cfg = TrackingConfig(cmc_enabled=True, cmc_downscale=1.0, cmc_min_features=10)
    cmc = SparseOpticalFlowCMC(cfg)
    blank = np.zeros((180, 320, 3), dtype=np.uint8)
    cmc.estimate(blank, frame_index=0)
    res = cmc.estimate(blank, frame_index=1)
    assert res.applied is False
    assert res.reason == "too_few_keypoints"


def test_botsort_keeps_track_id_across_large_camera_pan() -> None:
    cfg = TrackingConfig(
        tracker="botsort",
        min_hits=1,
        match_iou_thresh=0.25,
        cmc_enabled=True,
        cmc_downscale=1.0,
        cmc_min_features=15,
        cmc_min_inliers=10,
        cmc_min_inlier_ratio=0.5,
    )
    tracker = BoTSORTTracker(cfg, fps=30.0)

    f0 = _make_textured_bg(shift_x=0)
    f1 = _make_textured_bg(shift_x=24)  # 24px shift > 20px box width -> IoU=0 without CMC!

    out0 = tracker.update(
        [{"xyxy": [100.0, 50.0, 120.0, 110.0], "confidence": 0.9, "class_name": "person"}],
        frame_index=0,
        timestamp_sec=0.0,
        scene_segment_id=0,
        frame=f0,
    )
    tid = out0[0].track_id

    out1 = tracker.update(
        [{"xyxy": [124.0, 50.0, 144.0, 110.0], "confidence": 0.9, "class_name": "person"}],
        frame_index=1,
        timestamp_sec=1 / 30,
        scene_segment_id=0,
        frame=f1,
    )
    assert len(out1) == 1
    assert out1[0].track_id == tid
    assert tracker.total_unique_track_ids == 1


def test_botsort_runner_requires_video_when_cmc_enabled(tmp_path: Path) -> None:
    det_path = tmp_path / "detections.jsonl"
    det_path.write_text(
        json.dumps(
            {
                "frame_index": 0,
                "timestamp_sec": 0.0,
                "scene_state": "active_gameplay",
                "skipped": False,
                "detections": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cfg = MatchVisionConfig()
    cfg.tracking.tracker = "botsort"
    cfg.tracking.cmc_enabled = True
    with pytest.raises(ValueError, match="requires --video"):
        run_tracking(det_path, config=cfg, output_dir=tmp_path / "out", video_path=None)


def test_generate_tracker_comparison_report(tmp_path: Path) -> None:
    bt_tracks = tmp_path / "bt_tracks.jsonl"
    bs_tracks = tmp_path / "bs_tracks.jsonl"
    bt_sum = tmp_path / "bt_sum.json"
    bs_sum = tmp_path / "bs_sum.json"

    bt_rows = [
        {"frame_index": 2131, "reset_reason": None, "tracks": [{"track_id": 1, "state": "active"}]},
        {"frame_index": 2132, "reset_reason": None, "tracks": [{"track_id": 2, "state": "active"}]},
    ]
    bs_rows = [
        {"frame_index": 2131, "reset_reason": None, "tracks": [{"track_id": 1, "state": "active"}]},
        {"frame_index": 2132, "reset_reason": None, "tracks": [{"track_id": 1, "state": "active"}]},
    ]
    bt_tracks.write_text("\n".join(json.dumps(r) for r in bt_rows) + "\n", encoding="utf-8")
    bs_tracks.write_text("\n".join(json.dumps(r) for r in bs_rows) + "\n", encoding="utf-8")
    bt_sum.write_text(json.dumps({"fps": 30.0, "tracking_fps": 400.0, "processing_time_sec": 1.0}))
    bs_sum.write_text(
        json.dumps(
            {
                "fps": 30.0,
                "tracking_fps": 50.0,
                "processing_time_sec": 10.0,
                "cmc_stats": {"applied_count": 1, "fallback_count": 1},
            }
        )
    )

    rep = generate_tracker_comparison(
        bt_tracks, bt_sum, bs_tracks, bs_sum, tmp_path / "cmp.json", start_frame=2130, end_frame=2140
    )
    assert rep["formal_ground_truth_evaluated"] is False
    assert rep["deltas_botsort_minus_bytetrack"]["unique_active_track_ids"] == -1
    assert rep["botsort"]["window_diagnostics"]["burst_windows"]["2131_2155"]["new_active_track_ids"] == 1
