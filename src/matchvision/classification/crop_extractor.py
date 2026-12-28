"""Player crop extraction and image suitability QA (Phase M4.1).

Quality scores measure *image suitability* only (size, sharpness, border truncation,
peer overlap, HUD overlap) — NEVER evidence of player identity.

Preserves multiple quality-ranked crops per tracklet across temporal bins to retain
diverse viewpoints for downstream OCR and ReID phases.
"""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from matchvision.classification.models import (
    CropQualityConfig,
    CropQualityResult,
    CropRecord,
    Tracklet,
    TrackletObservation,
)
from matchvision.config import HudMaskRegion
from matchvision.ingestion.video_reader import VideoReader
from matchvision.preprocessing.scene_filter import is_box_in_hud_mask

logger = logging.getLogger("matchvision.classification.crop_extractor")


def _box_iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def compute_padded_crop_box(
    xyxy: list[float],
    frame_width: int,
    frame_height: int,
    padding_ratio: float = 0.05,
) -> list[int]:
    """Expand bounding box slightly and clamp inside image bounds."""
    x1, y1, x2, y2 = xyxy
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = bw * padding_ratio
    py = bh * padding_ratio
    cx1 = max(0, int(round(x1 - px)))
    cy1 = max(0, int(round(y1 - py)))
    cx2 = min(frame_width, int(round(x2 + px)))
    cy2 = min(frame_height, int(round(y2 + py)))
    return [cx1, cy1, max(cx1 + 1, cx2), max(cy1 + 1, cy2)]


def assess_crop_quality(
    crop_bgr: np.ndarray,
    box_xyxy: list[float],
    frame_width: int,
    frame_height: int,
    peer_boxes: list[list[float]],
    hud_masks: list[HudMaskRegion],
    config: CropQualityConfig,
) -> CropQualityResult:
    """Assess image suitability of a single player crop."""
    ch, cw = crop_bgr.shape[:2]
    bw = max(0.0, box_xyxy[2] - box_xyxy[0])
    bh = max(0.0, box_xyxy[3] - box_xyxy[1])
    reasons: list[str] = []

    if cw < config.min_width_px or bw < config.min_width_px:
        reasons.append("too_narrow")
    if ch < config.min_height_px or bh < config.min_height_px:
        reasons.append("too_short")

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var()) if gray.size > 0 else 0.0
    if lap_var < config.min_laplacian_var:
        reasons.append("too_blurry")

    margin = config.border_margin_px
    border_touch = (
        box_xyxy[0] <= margin
        or box_xyxy[1] <= margin
        or box_xyxy[2] >= (frame_width - margin)
        or box_xyxy[3] >= (frame_height - margin)
    )
    if border_touch:
        reasons.append("border_truncated")

    max_peer_iou = 0.0
    for peer in peer_boxes:
        iou = _box_iou(box_xyxy, peer)
        # Skip self (exact match ~1.0).
        if iou >= 0.999:
            continue
        if iou > max_peer_iou:
            max_peer_iou = iou
    if max_peer_iou > config.max_peer_overlap_iou:
        reasons.append("high_peer_overlap")

    hud_overlap = False
    if hud_masks:
        hud_overlap, _ = is_box_in_hud_mask(
            (box_xyxy[0], box_xyxy[1], box_xyxy[2], box_xyxy[3]),
            frame_width=frame_width,
            frame_height=frame_height,
            hud_masks=hud_masks,
            ioa_threshold=config.max_hud_ioa,
        )
        if hud_overlap:
            reasons.append("hud_overlap")

    # Image suitability score in [0, 1] (NOT identity confidence!).
    size_score = float(min(1.0, (bw * bh) / (45.0 * 110.0)))
    sharpness_score = float(min(1.0, lap_var / max(1.0, config.blur_norm_ref)))
    overlap_penalty = min(1.0, max_peer_iou)
    border_penalty = 0.25 if border_touch else 0.0
    quality_score = max(
        0.0,
        min(1.0, 0.45 * sharpness_score + 0.45 * size_score + 0.10 * (1.0 - overlap_penalty) - border_penalty),
    )

    accepted = len(reasons) == 0
    return CropQualityResult(
        accepted=accepted,
        quality_score=round(quality_score, 4),
        width_px=int(cw),
        height_px=int(ch),
        laplacian_var=round(lap_var, 2),
        sharpness_score=round(sharpness_score, 4),
        size_score=round(size_score, 4),
        border_touch=border_touch,
        max_peer_overlap_iou=round(max_peer_iou, 4),
        hud_overlap=hud_overlap,
        rejection_reasons=reasons,
    )


def select_candidate_observations(
    tracklet: Tracklet,
    max_candidates: int = 24,
) -> list[tuple[int, TrackletObservation]]:
    """Sample evenly across the tracklet timeline, returning (temporal_bin, observation)."""
    obs = tracklet.observations
    n = len(obs)
    if n == 0:
        return []
    if n <= max_candidates:
        return [(0 if n == 1 else int(i * 4 / n), o) for i, o in enumerate(obs)]
    indices = np.linspace(0, n - 1, num=max_candidates, dtype=int)
    seen: set[int] = set()
    picked: list[tuple[int, TrackletObservation]] = []
    for pos in indices:
        idx = int(pos)
        if idx in seen:
            continue
        seen.add(idx)
        t_bin = min(3, int(idx * 4 / n))
        picked.append((t_bin, obs[idx]))
    return picked


def rank_and_select_diverse_crops(
    candidates: list[CropRecord],
    max_crops: int,
    temporal_bins: int = 4,
) -> list[CropRecord]:
    """Select multiple quality-ranked crops spanning different temporal viewpoints.

    Picks the best accepted crop from each temporal bin first, then fills remaining
    slots with the highest-quality remaining accepted crops.
    """
    accepted = [c for c in candidates if c.quality.accepted]
    if not accepted:
        return candidates

    accepted_sorted = sorted(accepted, key=lambda c: c.quality.quality_score, reverse=True)
    selected_ids: set[str] = set()
    ordered_selected: list[CropRecord] = []

    # 1. Best crop from each temporal bin (viewpoint diversity).
    for b in range(temporal_bins):
        for c in accepted_sorted:
            if c.temporal_bin == b and c.crop_id not in selected_ids:
                selected_ids.add(c.crop_id)
                ordered_selected.append(c)
                break
        if len(ordered_selected) >= max_crops:
            break

    # 2. Fill remaining slots by quality score.
    for c in accepted_sorted:
        if len(ordered_selected) >= max_crops:
            break
        if c.crop_id not in selected_ids:
            selected_ids.add(c.crop_id)
            ordered_selected.append(c)

    # Re-sort selected crops by quality rank (1 = highest suitability).
    ordered_selected.sort(key=lambda c: c.quality.quality_score, reverse=True)
    rank_map = {c.crop_id: idx + 1 for idx, c in enumerate(ordered_selected)}

    updated: list[CropRecord] = []
    for c in candidates:
        if c.crop_id in rank_map:
            updated.append(
                CropRecord(
                    crop_id=c.crop_id,
                    tracklet_id=c.tracklet_id,
                    scene_segment_id=c.scene_segment_id,
                    track_id=c.track_id,
                    source_frame_index=c.source_frame_index,
                    timestamp_sec=c.timestamp_sec,
                    xyxy=c.xyxy,
                    crop_xyxy=c.crop_xyxy,
                    detection_confidence=c.detection_confidence,
                    temporal_bin=c.temporal_bin,
                    rank_in_tracklet=rank_map[c.crop_id],
                    selected_for_tracklet=True,
                    saved_path=c.saved_path,
                    quality=c.quality,
                )
            )
        else:
            updated.append(c)
    return updated


def extract_tracklet_crops(
    video_path: str | Path,
    tracklets: list[Tracklet],
    peer_boxes_by_frame: dict[int, list[list[float]]],
    output_dir: str | Path,
    config: CropQualityConfig,
    hud_masks: list[HudMaskRegion] | None = None,
    candidates_per_tracklet: int = 24,
) -> dict[str, Any]:
    """Extract, score, rank, and save multiple player crops per tracklet with full provenance.

    Must ONLY be called with the original normalized video (e.g., SLK_30fps_cfr.mp4),
    never with an annotated tracking preview.
    """
    out_dir = Path(output_dir)
    crops_dir = out_dir / "crops"
    if config.save_crops:
        crops_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    masks = hud_masks or []

    # Map frame_index -> list of (tracklet, temporal_bin, obs) so we read each frame only ONCE!
    requests_by_frame: dict[int, list[tuple[Tracklet, int, TrackletObservation]]] = defaultdict(list)
    for trk in tracklets:
        for t_bin, obs in select_candidate_observations(trk, max_candidates=candidates_per_tracklet):
            requests_by_frame[obs.frame_index].append((trk, t_bin, obs))

    raw_by_tracklet: dict[str, list[tuple[CropRecord, np.ndarray | None]]] = defaultdict(list)
    rejection_reasons_counter: Counter[str] = Counter()
    total_evaluated = 0
    total_accepted = 0
    total_rejected = 0

    with VideoReader(video_path) as reader:
        meta = reader.metadata
        sorted_frames = sorted(requests_by_frame.keys())
        next_expected: int | None = None

        for fidx in sorted_frames:
            if next_expected == fidx:
                ret, frame = reader.read_next()
            else:
                ret, frame = reader.read_frame_at(fidx)
            if not ret or frame is None:
                next_expected = None
                continue
            next_expected = fidx + 1

            peers = peer_boxes_by_frame.get(fidx, [])
            for trk, t_bin, obs in requests_by_frame[fidx]:
                crop_box = compute_padded_crop_box(
                    obs.xyxy, meta.width, meta.height, padding_ratio=config.crop_padding_ratio
                )
                cx1, cy1, cx2, cy2 = crop_box
                crop_img = frame[cy1:cy2, cx1:cx2]
                quality = assess_crop_quality(
                    crop_bgr=crop_img,
                    box_xyxy=obs.xyxy,
                    frame_width=meta.width,
                    frame_height=meta.height,
                    peer_boxes=peers,
                    hud_masks=masks,
                    config=config,
                )

                total_evaluated += 1
                if quality.accepted:
                    total_accepted += 1
                else:
                    total_rejected += 1
                    for r in quality.rejection_reasons:
                        rejection_reasons_counter[r] += 1

                crop_id = f"{trk.tracklet_id}_f{fidx:06d}"
                record = CropRecord(
                    crop_id=crop_id,
                    tracklet_id=trk.tracklet_id,
                    scene_segment_id=trk.scene_segment_id,
                    track_id=trk.track_id,
                    source_frame_index=fidx,
                    timestamp_sec=obs.timestamp_sec,
                    xyxy=obs.xyxy,
                    crop_xyxy=crop_box,
                    detection_confidence=obs.confidence,
                    temporal_bin=t_bin,
                    rank_in_tracklet=None,
                    selected_for_tracklet=False,
                    saved_path=None,
                    quality=quality,
                )
                raw_by_tracklet[trk.tracklet_id].append((record, crop_img if quality.accepted else None))

    # Rank, select diverse viewpoints per tracklet, and write selected crops + provenance JSONL.
    provenance_path = out_dir / "crops_provenance.jsonl"
    saved_count = 0
    tracklets_with_crops = 0
    tracklets_without_accepted_crops = 0

    with provenance_path.open("w", encoding="utf-8") as fh:
        for trk in tracklets:
            pairs = raw_by_tracklet.get(trk.tracklet_id, [])
            if not pairs:
                tracklets_without_accepted_crops += 1
                continue
            img_map = {rec.crop_id: img for rec, img in pairs if img is not None}
            ranked = rank_and_select_diverse_crops(
                [rec for rec, _ in pairs],
                max_crops=config.max_crops_per_tracklet,
                temporal_bins=config.temporal_bins,
            )

            has_selected = False
            for rec in ranked:
                saved_path_str: str | None = None
                if rec.selected_for_tracklet:
                    has_selected = True
                    if config.save_crops and rec.crop_id in img_map:
                        trk_dir = crops_dir / trk.tracklet_id
                        trk_dir.mkdir(parents=True, exist_ok=True)
                        target = trk_dir / f"rank{rec.rank_in_tracklet:02d}_f{rec.source_frame_index:06d}.jpg"
                        cv2.imwrite(
                            str(target),
                            img_map[rec.crop_id],
                            [cv2.IMWRITE_JPEG_QUALITY, int(config.jpeg_quality)],
                        )
                        saved_path_str = str(target)
                        saved_count += 1

                final_rec = CropRecord(
                    crop_id=rec.crop_id,
                    tracklet_id=rec.tracklet_id,
                    scene_segment_id=rec.scene_segment_id,
                    track_id=rec.track_id,
                    source_frame_index=rec.source_frame_index,
                    timestamp_sec=rec.timestamp_sec,
                    xyxy=rec.xyxy,
                    crop_xyxy=rec.crop_xyxy,
                    detection_confidence=rec.detection_confidence,
                    temporal_bin=rec.temporal_bin,
                    rank_in_tracklet=rec.rank_in_tracklet,
                    selected_for_tracklet=rec.selected_for_tracklet,
                    saved_path=saved_path_str,
                    quality=rec.quality,
                )
                fh.write(json.dumps(final_rec.to_dict()) + "\n")

            if has_selected:
                tracklets_with_crops += 1
            else:
                tracklets_without_accepted_crops += 1

    summary = {
        "video_path": str(Path(video_path).resolve()),
        "total_candidates_evaluated": total_evaluated,
        "accepted_candidates": total_accepted,
        "rejected_candidates": total_rejected,
        "rejection_reasons": dict(rejection_reasons_counter),
        "selected_crops_saved": saved_count,
        "tracklets_with_accepted_crops": tracklets_with_crops,
        "tracklets_without_accepted_crops": tracklets_without_accepted_crops,
        "provenance_jsonl": str(provenance_path),
        "crops_dir": str(crops_dir) if config.save_crops else None,
        "quality_note": "Crop quality scores measure image suitability only, NOT identity evidence.",
    }
    (out_dir / "crops_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Crop QA complete | evaluated=%d | accepted=%d | rejected=%d | saved=%d | reasons=%s",
        total_evaluated,
        total_accepted,
        total_rejected,
        saved_count,
        dict(rejection_reasons_counter),
    )
    return summary
