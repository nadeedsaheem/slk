"""General broadcast-ready jersey number recognition (Phase M4.4).

Design guarantees:
  - Reuses the existing modular `OCRBackend` protocol (zero duplicate OCR init,
    zero dependency on game-specific floating name labels).
  - Never forces a jersey number when crops are too small, blurry, or conflicting;
    emits explicit `resolved`, `ambiguous`, or `unresolved` statuses.
  - Bicubic upscaling is strictly preprocessing for OCR legibility — original torso
    dimensions are preserved and upscaled pixels are never treated as extra evidence.
  - Enforces minimum frame-gap spacing across votes so nearly identical consecutive
    frames cannot dominate a tracklet's consensus.
  - Keeps `ocr_confidence` strictly separate from player identity confidence.
  - Supports team-aware roster constraints (jersey #10 on Team A != #10 on Team B).
  - Preserves every raw/conflicting OCR reading with its source frame reference.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from matchvision.classification.models import MatchRoster
from matchvision.classification.ocr_backend import OCRBackend
from matchvision.classification.team_classifier import TrackletTeamResult

logger = logging.getLogger("matchvision.classification.jersey_ocr")


@dataclass(frozen=True)
class JerseyOCRConfig:
    # Torso / back-number ROI relative to full player crop [0..1]
    torso_y_range: tuple[float, float] = (0.14, 0.58)
    torso_x_range: tuple[float, float] = (0.16, 0.84)
    # Gate on ORIGINAL un-upscaled torso dimensions
    min_torso_width_px: int = 12
    min_torso_height_px: int = 16
    min_torso_laplacian_var: float = 15.0
    # Preprocessing (bicubic upscale is NOT counted as extra visual evidence!)
    upscale_target_height_px: int = 96
    apply_clahe: bool = True
    # Digit & OCR filtering
    min_jersey_number: int = 1
    max_jersey_number: int = 99
    min_read_ocr_confidence: float = 0.40
    # Multi-frame diversity & voting gates
    max_crops_per_tracklet: int = 10
    min_vote_frame_gap: int = 5
    min_consensus_reads: int = 2
    min_consensus_vote_ratio: float = 0.60
    min_consensus_ocr_confidence: float = 0.55
    ambiguity_margin: float = 0.15
    # Contact sheet
    save_contact_sheet: bool = True
    max_sheet_examples_per_status: int = 6


@dataclass(frozen=True)
class SingleJerseyRead:
    crop_id: str
    source_frame_index: int
    timestamp_sec: float
    crop_quality: float
    original_torso_wh: list[int]
    ocr_input_wh: list[int]
    upscale_factor: float
    laplacian_var: float
    skipped_reason: str | None
    raw_ocr_text: str | None
    parsed_number: int | None
    ocr_confidence: float  # Strictly OCR confidence, NOT player identity confidence!
    valid_for_team_roster: bool
    counted_in_vote: bool
    vote_weight: float
    exclude_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TrackletJerseyResult:
    tracklet_id: str
    scene_segment_id: int
    track_id: int
    team_label: str  # "team_a" | "team_b" | "outlier" | "unknown"
    status: str  # "resolved" | "ambiguous" | "unresolved"
    consensus_number: int | None
    consensus_vote_ratio: float
    consensus_ocr_confidence: float  # Strictly OCR confidence, NOT identity confidence!
    vote_count_used: int
    roster_candidates: list[dict[str, Any]]
    vote_breakdown_by_number: dict[str, dict[str, Any]]
    conflicting_numbers: list[int]
    all_reads: list[SingleJerseyRead] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["all_reads"] = [r.to_dict() for r in self.all_reads]
        data["confidence_note"] = (
            "OCR confidence reflects digit legibility only and is separate from player identity confidence."
        )
        return data


def parse_jersey_digits(
    raw_text: str,
    min_number: int = 1,
    max_number: int = 99,
) -> int | None:
    """Extract a valid jersey number (1-99) from OCR text; reject noisy/mixed strings."""
    cleaned = raw_text.strip()
    if not cleaned:
        return None
    # Strip spaces and common harmless punctuation around digits, reject alpha words.
    stripped = re.sub(r"[\s#.\-:]+", "", cleaned)
    if not stripped.isdigit():
        return None
    if len(stripped) > 2:
        return None
    val = int(stripped)
    if min_number <= val <= max_number:
        return val
    return None


def extract_and_preprocess_torso(
    crop_bgr: np.ndarray,
    config: JerseyOCRConfig,
) -> tuple[np.ndarray, np.ndarray, list[int], list[int], float, float, str | None]:
    """Crop torso ROI and apply optional bicubic upscale + CLAHE for OCR legibility.

    Returns:
      (orig_torso_bgr, ocr_input_bgr, orig_wh, input_wh, upscale_factor, lap_var, skip_reason)
    """
    h, w = crop_bgr.shape[:2]
    y1 = int(round(config.torso_y_range[0] * h))
    y2 = max(y1 + 1, int(round(config.torso_y_range[1] * h)))
    x1 = int(round(config.torso_x_range[0] * w))
    x2 = max(x1 + 1, int(round(config.torso_x_range[1] * w)))
    orig_torso = crop_bgr[y1:y2, x1:x2]
    oh, ow = orig_torso.shape[:2]
    orig_wh = [int(ow), int(oh)]

    if ow < config.min_torso_width_px or oh < config.min_torso_height_px:
        return orig_torso, orig_torso, orig_wh, orig_wh, 1.0, 0.0, "torso_too_small"

    gray = cv2.cvtColor(orig_torso, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if lap_var < config.min_torso_laplacian_var:
        return orig_torso, orig_torso, orig_wh, orig_wh, 1.0, round(lap_var, 2), "torso_too_blurry"

    # Bicubic upscale ONLY for OCR preprocessing (never recorded as original resolution).
    scale = 1.0
    processed = orig_torso
    if oh < config.upscale_target_height_px:
        scale = config.upscale_target_height_px / float(oh)
        new_w = max(1, int(round(ow * scale)))
        new_h = max(1, int(round(oh * scale)))
        processed = cv2.resize(orig_torso, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    if config.apply_clahe:
        lab = cv2.cvtColor(processed, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        l_eq = clahe.apply(l_ch)
        processed = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    ph, pw = processed.shape[:2]
    return orig_torso, processed, orig_wh, [int(pw), int(ph)], round(scale, 3), round(lap_var, 2), None


def _lookup_team_roster_candidates(
    number: int,
    team_label: str,
    roster: MatchRoster | None,
    team_label_to_id: dict[str, str] | None,
) -> tuple[bool, list[dict[str, Any]]]:
    """Check roster validity for a jersey number in a team-aware manner.

    The same jersey number on opposing teams maps to DIFFERENT roster candidates.
    When roster has no players (template), returns (True, []) so readings are still tracked.
    """
    if roster is None or not roster.players:
        return True, []

    mapped_team_id = team_label_to_id.get(team_label) if team_label_to_id else None
    candidates: list[dict[str, Any]] = []
    for player in roster.players:
        if player.jersey_number != number:
            continue
        if mapped_team_id is not None and player.team_id != mapped_team_id:
            continue
        candidates.append(
            {
                "roster_player_id": player.roster_player_id,
                "global_player_id": player.global_player_id,
                "full_name": player.full_name,
                "team_id": player.team_id,
                "jersey_number": player.jersey_number,
            }
        )

    return len(candidates) > 0, candidates


def select_temporally_spaced_crops(
    crops: list[dict[str, Any]],
    max_crops: int,
    min_frame_gap: int,
) -> list[dict[str, Any]]:
    """Pick quality-ranked crops spaced in time so consecutive clones don't dominate voting."""
    ordered = sorted(
        crops,
        key=lambda r: float(r["quality"]["quality_score"]),
        reverse=True,
    )
    selected: list[dict[str, Any]] = []
    used_frames: list[int] = []

    for rec in ordered:
        if len(selected) >= max_crops:
            break
        fidx = int(rec["source_frame_index"])
        if any(abs(fidx - prev) < min_frame_gap for prev in used_frames):
            continue
        selected.append(rec)
        used_frames.append(fidx)

    # Sort chronologically for clean audit logs.
    selected.sort(key=lambda r: int(r["source_frame_index"]))
    return selected


def aggregate_jersey_votes(
    tracklet_id: str,
    scene_segment_id: int,
    track_id: int,
    team_label: str,
    reads: list[SingleJerseyRead],
    config: JerseyOCRConfig,
    roster: MatchRoster | None = None,
    team_label_to_id: dict[str, str] | None = None,
) -> TrackletJerseyResult:
    """Aggregate OCR reads into resolved / ambiguous / unresolved without forcing guesses."""
    counted = [r for r in reads if r.counted_in_vote and r.parsed_number is not None]
    if not counted:
        return TrackletJerseyResult(
            tracklet_id=tracklet_id,
            scene_segment_id=scene_segment_id,
            track_id=track_id,
            team_label=team_label,
            status="unresolved",
            consensus_number=None,
            consensus_vote_ratio=0.0,
            consensus_ocr_confidence=0.0,
            vote_count_used=0,
            roster_candidates=[],
            vote_breakdown_by_number={},
            conflicting_numbers=[],
            all_reads=reads,
            reasons=["no_valid_digit_reads"],
        )

    weight_by_num: dict[int, float] = defaultdict(float)
    confs_by_num: dict[int, list[float]] = defaultdict(list)
    frames_by_num: dict[int, list[int]] = defaultdict(list)
    for r in counted:
        num = int(r.parsed_number)  # type: ignore[arg-type]
        weight_by_num[num] += r.vote_weight
        confs_by_num[num].append(r.ocr_confidence)
        frames_by_num[num].append(r.source_frame_index)

    total_weight = sum(weight_by_num.values())
    ranked = sorted(weight_by_num.items(), key=lambda kv: kv[1], reverse=True)
    breakdown = {
        str(num): {
            "vote_count": len(frames_by_num[num]),
            "weighted_vote": round(w, 4),
            "vote_ratio": round(w / max(1e-9, total_weight), 4),
            "mean_ocr_confidence": round(float(np.mean(confs_by_num[num])), 4),
            "frame_indices": frames_by_num[num],
        }
        for num, w in ranked
    }
    conflicting = [num for num, _ in ranked[1:]]

    top_num, top_w = ranked[0]
    top_ratio = top_w / max(1e-9, total_weight)
    top_conf = float(np.mean(confs_by_num[top_num]))
    top_votes = len(frames_by_num[top_num])
    second_ratio = (ranked[1][1] / max(1e-9, total_weight)) if len(ranked) >= 2 else 0.0

    _, roster_cands = _lookup_team_roster_candidates(top_num, team_label, roster, team_label_to_id)
    reasons: list[str] = []

    if len(ranked) >= 2 and (top_ratio - second_ratio) < config.ambiguity_margin:
        status = "ambiguous"
        consensus_num: int | None = None
        reasons.append("conflicting_ocr_readings_within_margin")
    elif top_votes < config.min_consensus_reads:
        status = "unresolved"
        consensus_num = None
        reasons.append(f"fewer_than_{config.min_consensus_reads}_independent_reads")
    elif top_ratio < config.min_consensus_vote_ratio:
        status = "ambiguous"
        consensus_num = None
        reasons.append("low_consensus_vote_ratio")
    elif top_conf < config.min_consensus_ocr_confidence:
        status = "unresolved"
        consensus_num = None
        reasons.append("low_mean_ocr_confidence")
    else:
        status = "resolved"
        consensus_num = top_num
        reasons.append("consensus_reached")

    return TrackletJerseyResult(
        tracklet_id=tracklet_id,
        scene_segment_id=scene_segment_id,
        track_id=track_id,
        team_label=team_label,
        status=status,
        consensus_number=consensus_num,
        consensus_vote_ratio=round(top_ratio, 4),
        consensus_ocr_confidence=round(top_conf, 4),
        vote_count_used=len(counted),
        roster_candidates=roster_cands,
        vote_breakdown_by_number=breakdown,
        conflicting_numbers=conflicting,
        all_reads=reads,
        reasons=reasons,
    )


def _render_jersey_contact_sheet(
    examples: list[tuple[TrackletJerseyResult, np.ndarray, np.ndarray, SingleJerseyRead]],
    output_path: Path,
    max_per_status: int = 6,
) -> Path | None:
    """Render side-by-side original torso | OCR input | predicted number & OCR conf."""
    by_status: dict[str, list] = defaultdict(list)
    for item in examples:
        by_status[item[0].status].append(item)

    if not any(by_status.values()):
        return None

    tile_w, tile_h = 220, 120
    pad = 8
    header_h = 30
    cols = 3
    sheet_w = cols * tile_w + (cols + 1) * pad
    sections: list[np.ndarray] = []
    colors = {"resolved": (60, 220, 60), "ambiguous": (0, 165, 255), "unresolved": (160, 160, 220)}

    for status in ("resolved", "ambiguous", "unresolved"):
        items = by_status.get(status, [])[:max_per_status]
        if not items:
            continue
        rows = math.ceil(len(items) / cols)
        sec_h = header_h + rows * tile_h + (rows + 1) * pad
        sec = np.full((sec_h, sheet_w, 3), 24, dtype=np.uint8)
        col = colors[status]
        cv2.putText(
            sec,
            f"{status.upper()}  (showing {len(items)} / {len(by_status[status])})",
            (10, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            col,
            2,
            cv2.LINE_AA,
        )
        for idx, (res, orig_t, proc_t, rep_read) in enumerate(items):
            r_i, c_i = divmod(idx, cols)
            x = pad + c_i * (tile_w + pad)
            y = header_h + pad + r_i * (tile_h + pad)
            cv2.rectangle(sec, (x, y), (x + tile_w, y + tile_h), col, 1)
            if orig_t.size > 0:
                o_img = cv2.resize(orig_t, (92, 82), interpolation=cv2.INTER_NEAREST)
                sec[y + 4 : y + 86, x + 6 : x + 98] = o_img
            if proc_t.size > 0:
                p_img = cv2.resize(proc_t, (92, 82), interpolation=cv2.INTER_AREA)
                sec[y + 4 : y + 86, x + 114 : x + 206] = p_img
            num_txt = f"#{res.consensus_number}" if res.consensus_number is not None else "NONE"
            label1 = f"T{res.track_id} [{res.team_label}] -> {num_txt}"
            label2 = f"ocr={res.consensus_ocr_confidence:.2f} votes={res.vote_count_used} {res.reasons[0][:14]}"
            cv2.putText(sec, label1, (x + 6, y + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
            cv2.putText(sec, label2, (x + 6, y + 114), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (220, 220, 220), 1, cv2.LINE_AA)
        sections.append(sec)

    sheet = np.vstack(sections)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return output_path


def run_jersey_ocr(
    crops_provenance_jsonl: str | Path,
    ocr_backend: OCRBackend,
    output_dir: str | Path,
    config: JerseyOCRConfig,
    team_classifications_jsonl: str | Path | None = None,
    roster: MatchRoster | None = None,
    team_label_to_id: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run team-aware jersey number OCR over saved M4.1 crops (all inputs read-only)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    team_map: dict[str, str] = {}
    if team_classifications_jsonl is not None and Path(team_classifications_jsonl).exists():
        with Path(team_classifications_jsonl).open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                item = json.loads(line)
                team_map[str(item["tracklet_id"])] = str(item["team_label"])

    crops_by_tracklet: dict[str, list[dict[str, Any]]] = defaultdict(list)
    meta_by_tracklet: dict[str, tuple[int, int]] = {}
    with Path(crops_provenance_jsonl).open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            tid = str(rec["tracklet_id"])
            meta_by_tracklet.setdefault(tid, (int(rec["scene_segment_id"]), int(rec["track_id"])))
            if rec.get("selected_for_tracklet") and rec.get("saved_path"):
                crops_by_tracklet[tid].append(rec)

    results: list[TrackletJerseyResult] = []
    sheet_examples: list[tuple[TrackletJerseyResult, np.ndarray, np.ndarray, SingleJerseyRead]] = []
    status_counter: Counter[str] = Counter()
    all_read_confs: list[float] = []
    total_crops_ocr = 0
    total_skipped_small_blur = 0

    for tid in sorted(meta_by_tracklet.keys()):
        seg_id, trk_id = meta_by_tracklet[tid]
        team_label = team_map.get(tid, "unknown")
        spaced_crops = select_temporally_spaced_crops(
            crops_by_tracklet.get(tid, []),
            max_crops=config.max_crops_per_tracklet,
            min_frame_gap=config.min_vote_frame_gap,
        )

        reads: list[SingleJerseyRead] = []
        best_visual: tuple[np.ndarray, np.ndarray, SingleJerseyRead] | None = None

        for rec in spaced_crops:
            img = cv2.imread(str(rec["saved_path"]))
            if img is None:
                continue
            orig_t, proc_t, orig_wh, input_wh, scale, lap_var, skip_reason = (
                extract_and_preprocess_torso(img, config)
            )
            fidx = int(rec["source_frame_index"])
            ts = float(rec["timestamp_sec"])
            q_score = float(rec["quality"]["quality_score"])

            if skip_reason is not None:
                total_skipped_small_blur += 1
                sread = SingleJerseyRead(
                    crop_id=str(rec["crop_id"]),
                    source_frame_index=fidx,
                    timestamp_sec=ts,
                    crop_quality=q_score,
                    original_torso_wh=orig_wh,
                    ocr_input_wh=input_wh,
                    upscale_factor=scale,
                    laplacian_var=lap_var,
                    skipped_reason=skip_reason,
                    raw_ocr_text=None,
                    parsed_number=None,
                    ocr_confidence=0.0,
                    valid_for_team_roster=False,
                    counted_in_vote=False,
                    vote_weight=0.0,
                    exclude_reason=skip_reason,
                )
                reads.append(sread)
                if best_visual is None:
                    best_visual = (orig_t, proc_t, sread)
                continue

            total_crops_ocr += 1
            ocr_hits = ocr_backend.read_text(proc_t)
            best_text = None
            best_num = None
            best_conf = 0.0
            for hit in ocr_hits:
                num = parse_jersey_digits(hit.text, config.min_jersey_number, config.max_jersey_number)
                if num is not None and hit.confidence > best_conf:
                    best_text = hit.text
                    best_num = num
                    best_conf = hit.confidence
            if best_text is None and ocr_hits:
                top_raw = max(ocr_hits, key=lambda h: h.confidence)
                best_text = top_raw.text
                best_conf = top_raw.confidence

            valid_roster = False
            counted = False
            exclude_reason: str | None = None
            vote_w = 0.0
            if best_num is None:
                exclude_reason = "no_valid_digits"
            elif best_conf < config.min_read_ocr_confidence:
                exclude_reason = "low_ocr_confidence"
            else:
                valid_roster, _ = _lookup_team_roster_candidates(
                    best_num, team_label, roster, team_label_to_id
                )
                if not valid_roster:
                    exclude_reason = "not_in_team_roster"
                else:
                    counted = True
                    vote_w = max(0.05, q_score) * best_conf
                    all_read_confs.append(best_conf)

            sread = SingleJerseyRead(
                crop_id=str(rec["crop_id"]),
                source_frame_index=fidx,
                timestamp_sec=ts,
                crop_quality=q_score,
                original_torso_wh=orig_wh,
                ocr_input_wh=input_wh,
                upscale_factor=scale,
                laplacian_var=lap_var,
                skipped_reason=None,
                raw_ocr_text=best_text,
                parsed_number=best_num,
                ocr_confidence=round(best_conf, 4),
                valid_for_team_roster=valid_roster,
                counted_in_vote=counted,
                vote_weight=round(vote_w, 4),
                exclude_reason=exclude_reason,
            )
            reads.append(sread)
            if best_visual is None or (counted and not best_visual[2].counted_in_vote) or (
                counted and best_visual[2].ocr_confidence < best_conf
            ):
                best_visual = (orig_t, proc_t, sread)

        result = aggregate_jersey_votes(
            tracklet_id=tid,
            scene_segment_id=seg_id,
            track_id=trk_id,
            team_label=team_label,
            reads=reads,
            config=config,
            roster=roster,
            team_label_to_id=team_label_to_id,
        )
        results.append(result)
        status_counter[result.status] += 1
        if best_visual is not None:
            sheet_examples.append((result, best_visual[0], best_visual[1], best_visual[2]))

    jsonl_path = out_dir / "jersey_reads.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r.to_dict()) + "\n")

    cs_path: Path | None = None
    if config.save_contact_sheet:
        cs_path = _render_jersey_contact_sheet(
            sheet_examples,
            out_dir / "jersey_contact_sheet.jpg",
            max_per_status=config.max_sheet_examples_per_status,
        )

    conf_dist = {}
    if all_read_confs:
        arr = np.asarray(all_read_confs, dtype=np.float64)
        conf_dist = {
            "count": int(arr.size),
            "min": round(float(arr.min()), 4),
            "median": round(float(np.median(arr)), 4),
            "mean": round(float(arr.mean()), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "max": round(float(arr.max()), 4),
        }

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ocr_backend": ocr_backend.name,
        "total_tracklets": len(results),
        "status_counts": dict(status_counter),
        "total_crops_sent_to_ocr": total_crops_ocr,
        "total_crops_skipped_small_or_blurry": total_skipped_small_blur,
        "ocr_confidence_distribution": conf_dist,
        "tracklets_with_conflicting_reads": sum(1 for r in results if r.conflicting_numbers),
        "output_paths": {
            "jersey_reads_jsonl": str(jsonl_path),
            "jersey_contact_sheet": str(cs_path) if cs_path else None,
        },
        "note": (
            "OCR confidence reflects digit legibility only and is separate from player identity confidence."
        ),
    }
    (out_dir / "jersey_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Jersey OCR complete | tracklets=%d | status=%s | ocr_crops=%d | skipped=%d",
        len(results),
        dict(status_counter),
        total_crops_ocr,
        total_skipped_small_blur,
    )
    return summary
