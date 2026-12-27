"""Unit tests for Milestone 2.2 multi-signal gameplay scene filter and HUD masks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from matchvision.config import HudMaskRegion, SceneFilterConfig
from matchvision.preprocessing.models import FrameSceneDecision
from matchvision.preprocessing.scene_filter import (
    analyze_gameplay_scenes,
    classify_frame_signals,
    compute_frame_signals,
    group_scene_decisions,
    is_box_in_hud_mask,
    smooth_scene_decisions,
)


def test_classify_frame_signals_three_states() -> None:
    cfg = SceneFilterConfig(check_popup_panels=True)

    state, reasons = classify_frame_signals(4.0, 0.0, 0.0, False, cfg)
    assert state == "non_gameplay"
    assert "dark_or_loading_screen" in reasons

    state, reasons = classify_frame_signals(120.0, 0.05, 0.0, False, cfg)
    assert state == "non_gameplay"
    assert "low_pitch_green_ratio" in reasons

    # Pitch visible behind white popup panel -> uncertain (never discarded silently)
    state, reasons = classify_frame_signals(120.0, 0.45, 0.15, False, cfg)
    assert state == "uncertain"
    assert "popup_or_menu_panel" in reasons

    # Borderline pitch green -> uncertain
    state, _ = classify_frame_signals(120.0, 0.25, 0.0, False, cfg)
    assert state == "uncertain"

    # Scene cut with pitch visible -> uncertain
    state, reasons = classify_frame_signals(120.0, 0.50, 0.0, True, cfg)
    assert state == "uncertain"
    assert "scene_cut_transition" in reasons

    # Clear lit pitch -> active_gameplay
    state, _ = classify_frame_signals(110.0, 0.65, 0.01, False, cfg)
    assert state == "active_gameplay"


def test_compute_frame_signals_detects_scene_cut() -> None:
    cfg = SceneFilterConfig(analysis_width=160, scene_cut_diff_threshold=30.0)
    dark = np.zeros((90, 160, 3), dtype=np.uint8)
    green = np.full((90, 160, 3), (40, 160, 40), dtype=np.uint8)

    _, _, _, diff1, is_cut1, g1 = compute_frame_signals(dark, None, cfg)
    assert diff1 is None and is_cut1 is False

    _, green_r, _, diff2, is_cut2, _ = compute_frame_signals(green, g1, cfg)
    assert green_r > 0.9
    assert diff2 is not None and diff2 > 30.0
    assert is_cut2 is True


def test_smooth_scene_decisions_does_not_drop_short_dark_to_gameplay() -> None:
    decisions = [
        FrameSceneDecision(i, i * 0.1, "active_gameplay", 100.0, 0.7, 0.0, 1.0, False, [])
        for i in range(10)
    ]
    # Short 2-frame dark blip in the middle
    for idx in (4, 5):
        decisions[idx] = FrameSceneDecision(
            idx, idx * 0.1, "non_gameplay", 3.0, 0.0, 0.0, 80.0, True, ["dark_or_loading_screen"]
        )

    smoothed = smooth_scene_decisions(decisions, min_segment_frames=4)
    assert smoothed[4].state == "uncertain"
    assert smoothed[5].state == "uncertain"
    assert "temporal_smoothing_flicker" in smoothed[4].reasons


def test_hud_mask_filtering() -> None:
    masks = [
        HudMaskRegion(name="left_joystick", box_norm=(0.05, 0.6, 0.25, 0.95)),
    ]
    # Box squarely inside joystick on a 1000x500 frame
    inside, name = is_box_in_hud_mask((70, 320, 200, 450), 1000, 500, masks, ioa_threshold=0.5)
    assert inside is True
    assert name == "left_joystick"

    # Box in center pitch -> NOT masked
    outside, name = is_box_in_hud_mask((450, 200, 490, 280), 1000, 500, masks, ioa_threshold=0.5)
    assert outside is False
    assert name is None


def test_analyze_gameplay_scenes_end_to_end(sample_video_path: Path, tmp_path: Path) -> None:
    cfg = SceneFilterConfig(min_segment_frames=1, check_popup_panels=True)
    report = analyze_gameplay_scenes(sample_video_path, tmp_path / "scene_out", cfg)

    assert report.total_frames == 20
    assert report.summary["counts"]["non_gameplay"] >= 2  # frames 0, 1 are black
    assert (tmp_path / "scene_out" / "gameplay_segments.json").exists()
    decisions_file = tmp_path / "scene_out" / "frame_scene_decisions.jsonl"
    assert decisions_file.exists()

    lines = [json.loads(line) for line in decisions_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 20
    assert len(group_scene_decisions(
        [FrameSceneDecision(**line) for line in lines]
    )) == report.summary["segments_count"]
