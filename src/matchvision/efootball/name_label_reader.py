"""Isolated eFootball floating player-name label reader & GT evidence helper (Phase M4.2).

IMPORTANT ARCHITECTURAL BOUNDARY:
  - This module is ONLY for eFootball development/assisted ground-truth annotation.
  - The core `matchvision.classification` broadcast identity engine MUST have zero
    dependency on this module.
  - Floating labels are evidence ONLY for the visible controlled player; never assume
    every visible player has a name label.
  - All generated annotations explicitly carry `requires_human_verification: True`.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from matchvision.classification.models import MatchRoster, Tracklet
from matchvision.classification.ocr_backend import OCRBackend, OCRResult
from matchvision.config import HudMaskRegion
from matchvision.ingestion.video_reader import VideoReader
from matchvision.preprocessing.scene_filter import is_box_in_hud_mask

logger = logging.getLogger("matchvision.efootball.name_label_reader")

# Known eFootball UI/button/menu words that must never be mistaken for player names.
IGNORED_UI_TOKENS = {
    "pass",
    "shoot",
    "through",
    "dash",
    "tackle",
    "match-up",
    "matchup",
    "switch",
    "pressure",
    "cancel",
    "position",
    "shift",
    "select",
    "kicker",
    "corner",
    "tactics",
    "int",
    "ind",
    "sui",
    "bra",
    "arg",
    "eng",
    "fra",
    "ger",
    "esp",
    "por",
    "ita",
    "ned",
}


@dataclass(frozen=True)
class NameLabelConfig:
    sample_stride: int = 5
    min_ocr_confidence: float = 0.55
    min_name_length: int = 4
    # Ignore scoreboard top strip & bottom center minimap strip
    top_ignore_ratio: float = 0.11
    bottom_minimap_y_ratio: float = 0.80
    bottom_minimap_x_range: tuple[float, float] = (0.38, 0.62)
    # Tracklet geometric association bounds (pixels on full-resolution 1600x720)
    max_horizontal_offset_px: float = 90.0
    max_vertical_gap_px: float = 110.0
    vertical_overlap_tolerance_px: float = 28.0
    # Score weights (horizontal alignment + vertical proximity + temporal consistency)
    weight_horizontal: float = 0.45
    weight_vertical: float = 0.35
    weight_temporal: float = 0.20
    # Ambiguity & acceptance gates (precision-first!)
    min_association_confidence: float = 0.45
    ambiguity_margin: float = 0.12
    temporal_window_frames: int = 30
    # Optional roster fuzzy validation (validation signal ONLY, not proof of identity)
    roster_fuzzy_threshold: float = 0.72
    # Visual verification snapshots
    save_debug_frames: bool = True
    max_debug_frames: int = 12


@dataclass(frozen=True)
class CandidateAssociation:
    tracklet_id: str
    scene_segment_id: int
    track_id: int
    horizontal_offset_px: float
    vertical_gap_px: float
    score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LabelReadRecord:
    frame_index: int
    timestamp_sec: float
    ocr_text: str
    ocr_confidence: float
    label_bbox_xyxy: list[float]
    status: str  # "associated" | "ambiguous" | "unmatched"
    associated_tracklet_id: str | None
    associated_track_id: int | None
    association_confidence: float
    ambiguity_flag: bool
    candidates: list[CandidateAssociation] = field(default_factory=list)
    roster_match: dict[str, Any] | None = None
    requires_human_verification: bool = True

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["candidates"] = [c.to_dict() for c in self.candidates]
        return data


def normalize_player_text(text: str) -> str:
    """Normalize OCR string for comparison (keep letters, spaces, dots, hyphens)."""
    cleaned = re.sub(r"[^A-Za-zÀ-ÿ .'-]", " ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def is_plausible_name_label(
    result: OCRResult,
    frame_width: int,
    frame_height: int,
    hud_masks: list[HudMaskRegion],
    config: NameLabelConfig,
) -> bool:
    """Filter out scoreboard, minimap, HUD buttons, and non-name OCR noise."""
    if result.confidence < config.min_ocr_confidence:
        return False

    norm = normalize_player_text(result.text)
    alpha_only = re.sub(r"[^A-Za-zÀ-ÿ]", "", norm)
    if len(alpha_only) < config.min_name_length:
        return False
    if norm.lower() in IGNORED_UI_TOKENS:
        return False
    # Reject strings containing only 1-2 short uppercase scoreboard tokens or digits.
    tokens = [t.lower() for t in norm.split()]
    if tokens and all(t in IGNORED_UI_TOKENS for t in tokens):
        return False
    if any(ch.isdigit() for ch in result.text) and len(alpha_only) < 6:
        return False

    x1, y1, x2, y2 = result.bbox_xyxy
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5

    # Ignore top scoreboard bar.
    if cy < config.top_ignore_ratio * frame_height:
        return False
    # Ignore bottom center minimap/radar.
    mx1, mx2 = config.bottom_minimap_x_range
    if cy > config.bottom_minimap_y_ratio * frame_height and (mx1 * frame_width <= cx <= mx2 * frame_width):
        return False
    # Ignore HUD touch buttons.
    if hud_masks:
        in_hud, _ = is_box_in_hud_mask((x1, y1, x2, y2), frame_width, frame_height, hud_masks, ioa_threshold=0.35)
        if in_hud:
            return False

    return True


def fuzzy_match_roster_name(
    ocr_text: str,
    roster: MatchRoster | None,
    threshold: float = 0.72,
) -> dict[str, Any] | None:
    """Optional roster fuzzy match (validation signal ONLY, NOT proof of identity)."""
    if roster is None or not roster.players:
        return None
    query = normalize_player_text(ocr_text).lower()
    if not query:
        return None

    best_score = 0.0
    best_player = None
    for player in roster.players:
        target = normalize_player_text(player.full_name).lower()
        score = SequenceMatcher(None, query, target).ratio()
        if score > best_score:
            best_score = score
            best_player = player

    if best_player is None or best_score < threshold:
        return None

    return {
        "roster_player_id": best_player.roster_player_id,
        "full_name": best_player.full_name,
        "jersey_number": best_player.jersey_number,
        "similarity": round(best_score, 4),
        "note": "Fuzzy roster match is a validation signal only, NOT proof of identity.",
    }


def associate_label_to_tracklets(
    label_bbox_xyxy: list[float],
    ocr_text: str,
    frame_index: int,
    active_boxes: list[tuple[str, int, int, list[float]]],
    recent_associations: dict[str, tuple[int, str]],
    config: NameLabelConfig,
) -> tuple[str, str | None, int | None, float, bool, list[CandidateAssociation]]:
    """Associate a floating name label with a tracklet below it.

    Uses horizontal alignment, vertical distance, box geometry, AND temporal consistency.
    Marks the association `ambiguous` when two or more tracklets are plausible.
    """
    lx1, ly1, lx2, ly2 = label_bbox_xyxy
    label_cx = (lx1 + lx2) * 0.5
    label_bottom = ly2
    norm_text = normalize_player_text(ocr_text).lower()

    candidates: list[CandidateAssociation] = []
    for trk_id, seg_id, tid, box in active_boxes:
        bx1, by1, bx2, by2 = box
        trk_cx = (bx1 + bx2) * 0.5
        h_offset = abs(label_cx - trk_cx)
        v_gap = by1 - label_bottom  # positive means tracklet is strictly below label

        if h_offset > config.max_horizontal_offset_px:
            continue
        if v_gap < -config.vertical_overlap_tolerance_px or v_gap > config.max_vertical_gap_px:
            continue

        h_score = max(0.0, 1.0 - (h_offset / config.max_horizontal_offset_px))
        # Prefer tracklets just below the label (v_gap >= 0).
        eff_v_gap = abs(v_gap) if v_gap >= 0 else abs(v_gap) * 1.5
        v_score = max(0.0, 1.0 - (eff_v_gap / config.max_vertical_gap_px))

        # Temporal consistency bonus: same tracklet recently associated with similar label text.
        t_score = 0.0
        prev = recent_associations.get(trk_id)
        if prev is not None:
            prev_frame, prev_text = prev
            if 0 < (frame_index - prev_frame) <= config.temporal_window_frames:
                sim = SequenceMatcher(None, norm_text, prev_text).ratio()
                if sim >= 0.65:
                    t_score = sim

        total = (
            config.weight_horizontal * h_score
            + config.weight_vertical * v_score
            + config.weight_temporal * t_score
        )
        candidates.append(
            CandidateAssociation(
                tracklet_id=trk_id,
                scene_segment_id=seg_id,
                track_id=tid,
                horizontal_offset_px=round(h_offset, 2),
                vertical_gap_px=round(v_gap, 2),
                score=round(total, 4),
            )
        )

    candidates.sort(key=lambda c: c.score, reverse=True)
    if not candidates:
        return "unmatched", None, None, 0.0, False, []

    best = candidates[0]
    if best.score < config.min_association_confidence:
        return "unmatched", None, None, best.score, False, candidates[:3]

    # Ambiguity check: do NOT blindly pick nearest player when two tracklets compete!
    if len(candidates) >= 2 and (best.score - candidates[1].score) < config.ambiguity_margin:
        return "ambiguous", None, None, best.score, True, candidates[:3]

    return "associated", best.tracklet_id, best.track_id, best.score, False, candidates[:3]


def _draw_debug_frame(
    frame_bgr: np.ndarray,
    frame_index: int,
    timestamp_sec: float,
    labels: list[LabelReadRecord],
    active_box_map: dict[str, list[float]],
) -> np.ndarray:
    canvas = frame_bgr.copy()
    for lbl in labels:
        lx1, ly1, lx2, ly2 = (int(round(v)) for v in lbl.label_bbox_xyxy)
        color = (
            (0, 220, 0)
            if lbl.status == "associated"
            else ((0, 165, 255) if lbl.status == "ambiguous" else (0, 0, 255))
        )
        cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), color, 2)
        tag = f"{lbl.ocr_text} ({lbl.ocr_confidence:.2f}) [{lbl.status}]"
        cv2.putText(canvas, tag, (lx1, max(16, ly1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        if lbl.associated_tracklet_id and lbl.associated_tracklet_id in active_box_map:
            bx1, by1, bx2, by2 = (int(round(v)) for v in active_box_map[lbl.associated_tracklet_id])
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), color, 2)
            lcx, lby = (lx1 + lx2) // 2, ly2
            bcx, bty = (bx1 + bx2) // 2, by1
            cv2.line(canvas, (lcx, lby), (bcx, bty), color, 2)
            cv2.putText(
                canvas,
                f"ID:{lbl.associated_track_id}",
                (bx1, max(16, by2 + 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )

    banner = f"eFootball Labels | #{frame_index} | {timestamp_sec:06.2f}s | labels={len(labels)}"
    cv2.rectangle(canvas, (0, 0), (540, 26), (0, 0, 0), -1)
    cv2.putText(canvas, banner, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def read_efootball_name_labels(
    video_path: str | Path,
    tracklets: list[Tracklet],
    ocr_backend: OCRBackend,
    output_dir: str | Path,
    config: NameLabelConfig,
    roster: MatchRoster | None = None,
    hud_masks: list[HudMaskRegion] | None = None,
    start_frame: int | None = None,
    end_frame: int | None = None,
) -> dict[str, Any]:
    """Scan sampled full-resolution normalized frames for floating eFootball name labels."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = out_dir / "debug_frames"
    if config.save_debug_frames:
        debug_dir.mkdir(parents=True, exist_ok=True)
    masks = hud_masks or []

    # Build frame_index -> list of (tracklet_id, seg_id, track_id, xyxy)
    active_by_frame: dict[int, list[tuple[str, int, int, list[float]]]] = defaultdict(list)
    for trk in tracklets:
        for obs in trk.observations:
            if start_frame is not None and obs.frame_index < start_frame:
                continue
            if end_frame is not None and obs.frame_index > end_frame:
                continue
            active_by_frame[obs.frame_index].append(
                (trk.tracklet_id, trk.scene_segment_id, trk.track_id, obs.xyxy)
            )

    target_frames = sorted(active_by_frame.keys())[:: max(1, config.sample_stride)]
    recent_assoc: dict[str, tuple[int, str]] = {}
    all_records: list[LabelReadRecord] = []
    status_counter: Counter[str] = Counter()
    frames_with_labels = 0
    debug_saved = 0

    labels_jsonl_path = out_dir / "efootball_name_labels.jsonl"
    with VideoReader(video_path) as reader, labels_jsonl_path.open("w", encoding="utf-8") as fh:
        meta = reader.metadata
        fps = meta.fps if meta.fps > 0 else 30.0
        next_expected: int | None = None

        for fidx in target_frames:
            if next_expected == fidx:
                ret, frame = reader.read_next()
            else:
                ret, frame = reader.read_frame_at(fidx)
            if not ret or frame is None:
                next_expected = None
                continue
            next_expected = fidx + 1
            ts = round(fidx / fps, 4)

            ocr_results = ocr_backend.read_text(frame)
            plausible = [
                r for r in ocr_results if is_plausible_name_label(r, meta.width, meta.height, masks, config)
            ]
            if not plausible:
                continue

            frames_with_labels += 1
            frame_records: list[LabelReadRecord] = []
            active_boxes = active_by_frame[fidx]

            for res in plausible:
                status, trk_id, tid, assoc_conf, ambig, cands = associate_label_to_tracklets(
                    label_bbox_xyxy=res.bbox_xyxy,
                    ocr_text=res.text,
                    frame_index=fidx,
                    active_boxes=active_boxes,
                    recent_associations=recent_assoc,
                    config=config,
                )
                roster_hit = fuzzy_match_roster_name(res.text, roster, config.roster_fuzzy_threshold)
                rec = LabelReadRecord(
                    frame_index=fidx,
                    timestamp_sec=ts,
                    ocr_text=normalize_player_text(res.text),
                    ocr_confidence=res.confidence,
                    label_bbox_xyxy=res.bbox_xyxy,
                    status=status,
                    associated_tracklet_id=trk_id,
                    associated_track_id=tid,
                    association_confidence=assoc_conf,
                    ambiguity_flag=ambig,
                    candidates=cands,
                    roster_match=roster_hit,
                    requires_human_verification=True,
                )
                all_records.append(rec)
                frame_records.append(rec)
                status_counter[status] += 1
                fh.write(json.dumps(rec.to_dict()) + "\n")

                if status == "associated" and trk_id is not None:
                    recent_assoc[trk_id] = (fidx, rec.ocr_text.lower())

            if config.save_debug_frames and debug_saved < config.max_debug_frames and frame_records:
                box_map = {t_id: b for t_id, _, _, b in active_boxes}
                dbg_img = _draw_debug_frame(frame, fidx, ts, frame_records, box_map)
                cv2.imwrite(str(debug_dir / f"labels_f{fidx:06d}.png"), dbg_img)
                debug_saved += 1

    # Aggregate assisted tracklet GT evidence (strictly marked requires_human_verification=True!)
    per_tracklet: dict[str, list[LabelReadRecord]] = defaultdict(list)
    for rec in all_records:
        if rec.status == "associated" and rec.associated_tracklet_id is not None:
            per_tracklet[rec.associated_tracklet_id].append(rec)

    gt_entries: list[dict[str, Any]] = []
    for trk_id, recs in sorted(per_tracklet.items()):
        text_votes: Counter[str] = Counter(r.ocr_text for r in recs)
        consensus_name, top_votes = text_votes.most_common(1)[0]
        roster_hit = fuzzy_match_roster_name(consensus_name, roster, config.roster_fuzzy_threshold)
        gt_entries.append(
            {
                "tracklet_id": trk_id,
                "track_id": recs[0].associated_track_id,
                "consensus_ocr_name": consensus_name,
                "label_observations_count": len(recs),
                "consensus_vote_ratio": round(top_votes / len(recs), 4),
                "mean_ocr_confidence": round(float(np.mean([r.ocr_confidence for r in recs])), 4),
                "mean_association_confidence": round(
                    float(np.mean([r.association_confidence for r in recs])), 4
                ),
                "annotated_frames": [r.frame_index for r in recs],
                "roster_match": roster_hit,
                "annotation_source": "efootball_name_label_ocr",
                "requires_human_verification": True,
                "verified_by_human": False,
            }
        )

    assisted_gt = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "domain": "efootball",
        "annotation_source": "efootball_name_label_ocr",
        "requires_human_verification": True,
        "note": (
            "Assisted ground-truth evidence from floating eFootball controlled-player labels ONLY. "
            "Not every player has a label. All entries MUST be human-verified before being used "
            "as formal ground truth."
        ),
        "tracklets_with_label_evidence": len(gt_entries),
        "entries": gt_entries,
    }
    assisted_gt_path = out_dir / "assisted_tracklet_gt.json"
    assisted_gt_path.write_text(json.dumps(assisted_gt, indent=2), encoding="utf-8")

    summary = {
        "domain": "efootball",
        "ocr_backend": ocr_backend.name,
        "frames_scanned": len(target_frames),
        "frames_with_plausible_labels": frames_with_labels,
        "total_label_reads": len(all_records),
        "status_counts": dict(status_counter),
        "tracklets_with_assisted_gt_evidence": len(gt_entries),
        "debug_frames_saved": debug_saved,
        "output_paths": {
            "efootball_name_labels_jsonl": str(labels_jsonl_path),
            "assisted_tracklet_gt_json": str(assisted_gt_path),
            "debug_frames_dir": str(debug_dir) if config.save_debug_frames else None,
        },
    }
    (out_dir / "efootball_labels_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "eFootball label reader complete | scanned=%d | labels=%d | status=%s | tracklets=%d",
        len(target_frames),
        len(all_records),
        dict(status_counter),
        len(gt_entries),
    )
    return summary
