"""Multi-signal gameplay scene filtering and configurable HUD mask utilities."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from matchvision.config import HudMaskRegion, SceneFilterConfig
from matchvision.ingestion.video_reader import VideoReader
from matchvision.preprocessing.models import (
    FrameSceneDecision,
    GameplayFilterReport,
    SceneSegment,
)

logger = logging.getLogger("matchvision.preprocessing.scene_filter")


def _downscale(frame: np.ndarray, target_width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= target_width or target_width <= 0:
        return frame
    scale = target_width / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (target_width, new_h), interpolation=cv2.INTER_AREA)


def compute_frame_signals(
    frame: np.ndarray,
    prev_gray: np.ndarray | None,
    config: SceneFilterConfig,
) -> tuple[float, float, float, float | None, bool, np.ndarray]:
    """Compute interpretable visual signals on a downscaled BGR frame.

    Returns (mean_brightness, green_ratio, white_panel_ratio, scene_diff, is_scene_cut, gray).
    """
    small = _downscale(frame, config.analysis_width)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

    mean_brightness = float(gray.mean())

    green_low = np.asarray(config.hsv_green_low, dtype=np.uint8)
    green_high = np.asarray(config.hsv_green_high, dtype=np.uint8)
    green_mask = cv2.inRange(hsv, green_low, green_high)
    green_ratio = float(np.count_nonzero(green_mask)) / float(green_mask.size)

    white_panel_ratio = 0.0
    if config.check_popup_panels:
        # High-value, low-saturation pixels typical of bright UI dialog/menu panels.
        white_mask = (hsv[:, :, 2] >= config.white_pixel_threshold) & (
            hsv[:, :, 1] <= config.white_saturation_max
        )
        white_panel_ratio = float(np.count_nonzero(white_mask)) / float(white_mask.size)

    scene_diff: float | None = None
    is_scene_cut = False
    if prev_gray is not None and prev_gray.shape == gray.shape:
        scene_diff = float(cv2.absdiff(gray, prev_gray).mean())
        is_scene_cut = scene_diff >= config.scene_cut_diff_threshold

    return mean_brightness, green_ratio, white_panel_ratio, scene_diff, is_scene_cut, gray


def classify_frame_signals(
    mean_brightness: float,
    green_ratio: float,
    white_panel_ratio: float,
    is_scene_cut: bool,
    config: SceneFilterConfig,
) -> tuple[str, list[str]]:
    """Classify a frame into active_gameplay, uncertain, or non_gameplay.

    Combines brightness, pitch-green ratio, scene-cut signal, and optional popup
    UI ratio. Ambiguous frames are labeled `uncertain` so downstream stages never
    silently discard them.
    """
    reasons: list[str] = []

    if mean_brightness <= config.dark_brightness_threshold:
        reasons.append("dark_or_loading_screen")
        return "non_gameplay", reasons

    if green_ratio < config.min_green_ratio_uncertain:
        reasons.append("low_pitch_green_ratio")
        if config.check_popup_panels and white_panel_ratio > config.max_white_panel_ratio_gameplay:
            reasons.append("popup_or_menu_panel")
        return "non_gameplay", reasons

    if config.check_popup_panels and white_panel_ratio > config.max_white_panel_ratio_gameplay:
        reasons.append("popup_or_menu_panel")
        # Pitch is still visible behind set-piece/pause menus -> mark uncertain, not deleted.
        return "uncertain", reasons

    if is_scene_cut:
        reasons.append("scene_cut_transition")
        return "uncertain", reasons

    if green_ratio < config.min_green_ratio_gameplay:
        reasons.append("borderline_pitch_green_ratio")
        return "uncertain", reasons

    return "active_gameplay", ["pitch_visible_and_lit"]


def group_scene_decisions(decisions: list[FrameSceneDecision]) -> list[SceneSegment]:
    """Group consecutive frame scene decisions sharing the same state into segments."""
    if not decisions:
        return []

    segments: list[SceneSegment] = []
    start = decisions[0]
    end = decisions[0]
    reasons: set[str] = set(start.reasons)

    for dec in decisions[1:]:
        if dec.frame_index == end.frame_index + 1 and dec.state == start.state:
            end = dec
            reasons.update(dec.reasons)
        else:
            segments.append(
                SceneSegment(
                    start_frame=start.frame_index,
                    end_frame=end.frame_index,
                    start_sec=start.timestamp_sec,
                    end_sec=end.timestamp_sec,
                    frame_count=end.frame_index - start.frame_index + 1,
                    state=start.state,
                    reasons=sorted(reasons),
                )
            )
            start = dec
            end = dec
            reasons = set(dec.reasons)

    segments.append(
        SceneSegment(
            start_frame=start.frame_index,
            end_frame=end.frame_index,
            start_sec=start.timestamp_sec,
            end_sec=end.timestamp_sec,
            frame_count=end.frame_index - start.frame_index + 1,
            state=start.state,
            reasons=sorted(reasons),
        )
    )
    return segments


def smooth_scene_decisions(
    decisions: list[FrameSceneDecision],
    min_segment_frames: int,
) -> list[FrameSceneDecision]:
    """Apply conservative temporal hysteresis to short isolated flickers.

    Short `non_gameplay` or `active_gameplay` blips sandwiched between identical
    neighboring states are relabeled as `uncertain` (or the neighbor state for
    brief scene-cut flickers) rather than silently discarded.
    """
    if min_segment_frames <= 1 or len(decisions) < 3:
        return decisions

    segments = group_scene_decisions(decisions)
    if len(segments) < 3:
        return decisions

    updated = list(decisions)
    for i in range(1, len(segments) - 1):
        seg = segments[i]
        if seg.frame_count >= min_segment_frames:
            continue
        prev_state = segments[i - 1].state
        next_state = segments[i + 1].state
        if prev_state == next_state and seg.state != prev_state:
            # Never auto-promote a dark/loading screen straight to active_gameplay;
            # keep brief anomalies visible as uncertain.
            new_state = (
                "uncertain"
                if (seg.state == "non_gameplay" and prev_state == "active_gameplay")
                else prev_state
            )
            for idx in range(seg.start_frame, seg.end_frame + 1):
                if 0 <= idx < len(updated):
                    old = updated[idx]
                    extra_reason = "temporal_smoothing_flicker"
                    merged_reasons = (
                        old.reasons
                        if extra_reason in old.reasons
                        else [*old.reasons, extra_reason]
                    )
                    updated[idx] = FrameSceneDecision(
                        frame_index=old.frame_index,
                        timestamp_sec=old.timestamp_sec,
                        state=new_state,
                        mean_brightness=old.mean_brightness,
                        green_ratio=old.green_ratio,
                        white_panel_ratio=old.white_panel_ratio,
                        scene_diff=old.scene_diff,
                        is_scene_cut=old.is_scene_cut,
                        reasons=merged_reasons,
                    )
    return updated


def compute_box_mask_ioa(
    box_xyxy: tuple[float, float, float, float],
    mask_xyxy: tuple[float, float, float, float],
) -> float:
    """Compute Intersection-over-Box-Area between a detection box and a HUD mask."""
    bx1, by1, bx2, by2 = box_xyxy
    mx1, my1, mx2, my2 = mask_xyxy
    ix1 = max(bx1, mx1)
    iy1 = max(by1, my1)
    ix2 = min(bx2, mx2)
    iy2 = min(by2, my2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    box_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if box_area <= 0.0:
        return 0.0
    return inter / box_area


def is_box_in_hud_mask(
    box_xyxy: tuple[float, float, float, float],
    frame_width: int,
    frame_height: int,
    hud_masks: list[HudMaskRegion],
    ioa_threshold: float = 0.5,
) -> tuple[bool, str | None]:
    """Check whether a detection box overlaps any configured normalized HUD mask."""
    for mask in hud_masks:
        mx1, my1, mx2, my2 = mask.box_norm
        pixel_mask = (
            mx1 * frame_width,
            my1 * frame_height,
            mx2 * frame_width,
            my2 * frame_height,
        )
        if compute_box_mask_ioa(box_xyxy, pixel_mask) >= ioa_threshold:
            return True, mask.name
    return False, None


def analyze_gameplay_scenes(
    video_path: str | Path,
    output_dir: str | Path,
    config: SceneFilterConfig,
) -> GameplayFilterReport:
    """Analyze a video and classify every frame into gameplay / uncertain / non_gameplay."""
    start_time = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    decisions: list[FrameSceneDecision] = []
    warnings: list[str] = []

    with VideoReader(video_path) as reader:
        meta = reader.metadata
        fps = meta.fps if meta.fps > 0 else 0.0
        prev_gray: np.ndarray | None = None
        frame_idx = 0

        while True:
            ret, frame = reader.read_next()
            if not ret or frame is None:
                break

            ts = round(frame_idx / fps, 4) if fps > 0 else 0.0
            mean_b, green_r, white_r, diff, is_cut, gray = compute_frame_signals(
                frame, prev_gray, config
            )
            state, reasons = classify_frame_signals(
                mean_brightness=mean_b,
                green_ratio=green_r,
                white_panel_ratio=white_r,
                is_scene_cut=is_cut,
                config=config,
            )
            decisions.append(
                FrameSceneDecision(
                    frame_index=frame_idx,
                    timestamp_sec=ts,
                    state=state,
                    mean_brightness=round(mean_b, 3),
                    green_ratio=round(green_r, 4),
                    white_panel_ratio=round(white_r, 4),
                    scene_diff=round(diff, 3) if diff is not None else None,
                    is_scene_cut=is_cut,
                    reasons=reasons,
                )
            )
            prev_gray = gray
            frame_idx += 1

    if not decisions:
        warnings.append("No frames could be decoded during gameplay scene filtering.")

    smoothed = smooth_scene_decisions(decisions, min_segment_frames=config.min_segment_frames)
    segments = group_scene_decisions(smoothed)

    decisions_path = out_dir / "frame_scene_decisions.jsonl"
    with decisions_path.open("w", encoding="utf-8") as fh:
        for dec in smoothed:
            fh.write(json.dumps(dec.to_dict()) + "\n")

    total = len(smoothed)
    counts = {
        "active_gameplay": sum(1 for d in smoothed if d.state == "active_gameplay"),
        "uncertain": sum(1 for d in smoothed if d.state == "uncertain"),
        "non_gameplay": sum(1 for d in smoothed if d.state == "non_gameplay"),
    }
    pcts = {
        k: round((v / total) * 100.0, 2) if total > 0 else 0.0
        for k, v in counts.items()
    }

    report = GameplayFilterReport(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        video_path=str(Path(video_path).resolve()),
        fps=fps,
        total_frames=total,
        processing_time_sec=time.perf_counter() - start_time,
        summary={
            "counts": counts,
            "percentages": pcts,
            "segments_count": len(segments),
            "scene_cuts_detected": sum(1 for d in smoothed if d.is_scene_cut),
        },
        thresholds={
            "analysis_width": config.analysis_width,
            "dark_brightness_threshold": config.dark_brightness_threshold,
            "min_green_ratio_gameplay": config.min_green_ratio_gameplay,
            "min_green_ratio_uncertain": config.min_green_ratio_uncertain,
            "scene_cut_diff_threshold": config.scene_cut_diff_threshold,
            "check_popup_panels": config.check_popup_panels,
            "max_white_panel_ratio_gameplay": config.max_white_panel_ratio_gameplay,
            "min_segment_frames": config.min_segment_frames,
            "hud_masks_count": len(config.hud_masks),
        },
        segments=segments,
        frame_decisions_path=str(decisions_path),
        warnings=warnings,
    )

    report_path = out_dir / "gameplay_segments.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report.to_dict(), fh, indent=2)

    logger.info(
        "Scene filter complete | active=%d (%.1f%%) | uncertain=%d (%.1f%%) | "
        "non_gameplay=%d (%.1f%%) | segments=%d",
        counts["active_gameplay"],
        pcts["active_gameplay"],
        counts["uncertain"],
        pcts["uncertain"],
        counts["non_gameplay"],
        pcts["non_gameplay"],
        len(segments),
    )
    return report
