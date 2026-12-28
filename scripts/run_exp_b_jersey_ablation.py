"""Experiment B (Stage 1): Target & control jersey OCR preprocessing ablation.

Strict isolation guarantees:
  - Read-only over all M2-M4.7 baseline and Experiment A files (SHA-256 verified).
  - Reuses existing M4.4 `parse_jersey_digits`, `select_temporally_spaced_crops`,
    `_lookup_team_roster_candidates`, and `aggregate_jersey_votes` UNCHANGED.
  - S0_baseline MUST reproduce frozen M4.4 decisions on the target+control set;
    otherwise stops immediately before comparing S1-S4.
  - Reports 5 OCR stages separately: text detection, text recognition, digit parsing,
    roster compatibility, and final accepted jersey vote.
  - EasyOCR recognition-only probe is strictly diagnostic and NEVER enters voting.
  - Stops after target+control review before running any full 101-tracklet sweep.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from matchvision.classification.jersey_ocr import (  # noqa: E402
    JerseyOCRConfig,
    SingleJerseyRead,
    _lookup_team_roster_candidates,
    aggregate_jersey_votes,
    extract_and_preprocess_torso,
    parse_jersey_digits,
    select_temporally_spaced_crops,
)
from matchvision.classification.ocr_backend import OCRBackend, create_ocr_backend  # noqa: E402
from matchvision.classification.roster import load_roster  # noqa: E402
from matchvision.utils.logging_config import setup_logging  # noqa: E402

TARGET_TRACK_IDS: tuple[int, ...] = (1, 7, 2, 5, 74, 97, 19, 80)
CONTROL_TRACK_IDS: tuple[int, ...] = (4, 12, 6, 88, 16)
EXPECTED_NUMBERS_FOR_REVIEW: dict[int, int | None] = {
    1: 21,
    7: 7,
    2: 5,
    5: 8,
    74: 4,
    97: 15,
    19: 7,
    80: 7,
    4: 16,
    12: 4,
    6: None,
    88: None,
    16: None,
}
DEFAULT_TEAM_LABEL_TO_ID = {"team_a": "team_a", "team_b": "team_b"}


@dataclass(frozen=True)
class PreprocessStrategy:
    name: str
    torso_y_range: tuple[float, float]
    torso_x_range: tuple[float, float]
    upscale_target_height_px: int
    mode: str  # "baseline_clahe" | "cubic_only" | "pad_sharpen" | "gray_stretch_pad" | "mild_clahe_pad"
    pad_px: int = 0
    clahe_clip: float = 2.0


STRATEGIES: tuple[PreprocessStrategy, ...] = (
    PreprocessStrategy("S0_baseline", (0.14, 0.58), (0.16, 0.84), 96, "baseline_clahe", pad_px=0, clahe_clip=2.0),
    PreprocessStrategy("S1_upscale_no_clahe", (0.14, 0.58), (0.16, 0.84), 160, "cubic_only", pad_px=0),
    PreprocessStrategy("S2_wide_pad_sharpen", (0.12, 0.60), (0.10, 0.90), 160, "pad_sharpen", pad_px=24),
    PreprocessStrategy("S3_gray_contrast", (0.12, 0.60), (0.10, 0.90), 160, "gray_stretch_pad", pad_px=24),
    PreprocessStrategy("S4_pad_2x_clahe_mild", (0.12, 0.60), (0.10, 0.90), 192, "mild_clahe_pad", pad_px=24, clahe_clip=1.2),
)


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def apply_strategy_preprocess(
    crop_bgr: np.ndarray,
    strategy: PreprocessStrategy,
    base_cfg: JerseyOCRConfig,
) -> tuple[np.ndarray, np.ndarray, list[int], list[int], float, float, str | None]:
    """Apply a named preprocessing strategy without altering M4.4 baseline code."""
    if strategy.mode == "baseline_clahe":
        return extract_and_preprocess_torso(crop_bgr, base_cfg)

    h, w = crop_bgr.shape[:2]
    y1 = int(round(strategy.torso_y_range[0] * h))
    y2 = max(y1 + 1, int(round(strategy.torso_y_range[1] * h)))
    x1 = int(round(strategy.torso_x_range[0] * w))
    x2 = max(x1 + 1, int(round(strategy.torso_x_range[1] * w)))
    orig_torso = crop_bgr[y1:y2, x1:x2]
    oh, ow = orig_torso.shape[:2]
    orig_wh = [int(ow), int(oh)]

    if ow < base_cfg.min_torso_width_px or oh < base_cfg.min_torso_height_px:
        return orig_torso, orig_torso, orig_wh, orig_wh, 1.0, 0.0, "torso_too_small"

    gray0 = cv2.cvtColor(orig_torso, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray0, cv2.CV_64F).var())
    if lap_var < base_cfg.min_torso_laplacian_var:
        return orig_torso, orig_torso, orig_wh, orig_wh, 1.0, round(lap_var, 2), "torso_too_blurry"

    scale = 1.0
    proc = orig_torso.copy()
    if oh < strategy.upscale_target_height_px:
        scale = strategy.upscale_target_height_px / float(oh)
        nw = max(1, int(round(ow * scale)))
        nh = max(1, int(round(oh * scale)))
        proc = cv2.resize(proc, (nw, nh), interpolation=cv2.INTER_CUBIC)

    if strategy.mode == "pad_sharpen":
        blur = cv2.GaussianBlur(proc, (0, 0), sigmaX=1.2)
        proc = cv2.addWeighted(proc, 1.5, blur, -0.5, 0)
    elif strategy.mode == "gray_stretch_pad":
        g = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY).astype(np.float32)
        p2, p98 = np.percentile(g, [2, 98])
        if p98 > p2 + 1.0:
            g = np.clip((g - p2) * (255.0 / (p98 - p2)), 0, 255)
        proc = cv2.cvtColor(g.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    elif strategy.mode == "mild_clahe_pad":
        lab = cv2.cvtColor(proc, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=strategy.clahe_clip, tileGridSize=(4, 4))
        proc = cv2.cvtColor(cv2.merge([clahe.apply(l_ch), a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    if strategy.pad_px > 0:
        proc = cv2.copyMakeBorder(
            proc,
            strategy.pad_px,
            strategy.pad_px,
            strategy.pad_px,
            strategy.pad_px,
            borderType=cv2.BORDER_REPLICATE,
        )

    ph, pw = proc.shape[:2]
    return orig_torso, proc, orig_wh, [int(pw), int(ph)], round(scale, 3), round(lap_var, 2), None


def _classify_existing_read_failure(read: dict[str, Any]) -> str:
    if read.get("skipped_reason"):
        return f"skipped:{read['skipped_reason']}"
    raw = read.get("raw_ocr_text")
    if raw is None or not str(raw).strip():
        return "no_ocr_detection_or_empty"
    if read.get("parsed_number") is None:
        return "rejected_non_digit"
    if read.get("exclude_reason"):
        return f"excluded:{read['exclude_reason']}"
    if read.get("counted_in_vote"):
        return "counted_valid_digit"
    return "other"


def extract_target_diagnostics(
    jersey_reads_jsonl: Path,
    track_ids: Sequence[int],
) -> dict[str, Any]:
    rows = _read_jsonl(jersey_reads_jsonl)
    by_num = {int(r["track_id"]): r for r in rows}
    out: dict[str, Any] = {}
    for num in track_ids:
        rec = by_num.get(num)
        if not rec:
            out[f"T{num}"] = {"found": False}
            continue
        stage_counts = Counter(_classify_existing_read_failure(rd) for rd in rec.get("all_reads", []))
        out[f"T{num}"] = {
            "found": True,
            "tracklet_id": rec["tracklet_id"],
            "team_label": rec.get("team_label"),
            "status": rec.get("status"),
            "consensus_number": rec.get("consensus_number"),
            "consensus_ocr_confidence": rec.get("consensus_ocr_confidence"),
            "vote_count_used": rec.get("vote_count_used"),
            "reasons": rec.get("reasons", []),
            "total_reads": len(rec.get("all_reads", [])),
            "read_stage_counts": dict(stage_counts),
            "non_empty_raw_reads": [
                {
                    "crop_id": rd.get("crop_id"),
                    "frame": rd.get("source_frame_index"),
                    "raw_ocr_text": rd.get("raw_ocr_text"),
                    "parsed_number": rd.get("parsed_number"),
                    "ocr_confidence": rd.get("ocr_confidence"),
                    "exclude_reason": rd.get("exclude_reason"),
                }
                for rd in rec.get("all_reads", [])
                if rd.get("raw_ocr_text")
            ],
        }
    return out


def _evaluate_strategy_on_tracklets(
    strategy: PreprocessStrategy,
    tracklet_ids_to_run: Sequence[str],
    crops_by_tid: dict[str, list[dict[str, Any]]],
    team_map: dict[str, str],
    ocr_backend: OCRBackend,
    base_cfg: JerseyOCRConfig,
    roster: Any,
) -> tuple[dict[str, dict[str, Any]], dict[str, int], list[dict[str, Any]]]:
    """Run one preprocessing strategy and report all 5 OCR stages separately."""
    stage_totals = Counter()
    results_by_tid: dict[str, dict[str, Any]] = {}
    visual_samples: list[dict[str, Any]] = []

    for tid in tracklet_ids_to_run:
        crops = crops_by_tid.get(tid, [])
        if not crops:
            continue
        first = crops[0]
        scene_seg_id = int(first.get("scene_segment_id", 0))
        track_id = int(first.get("track_id", 0))
        team_label = team_map.get(tid, "unknown")

        selected = select_temporally_spaced_crops(
            crops,
            max_crops=base_cfg.max_crops_per_tracklet,
            min_frame_gap=base_cfg.min_vote_frame_gap,
        )
        reads: list[SingleJerseyRead] = []
        best_sample: dict[str, Any] | None = None

        for rec in selected:
            saved_path = rec.get("saved_path")
            if not saved_path or not Path(saved_path).exists():
                continue
            crop_bgr = cv2.imread(str(saved_path), cv2.IMREAD_COLOR)
            if crop_bgr is None or crop_bgr.size == 0:
                continue

            orig_torso, processed, orig_wh, input_wh, scale, lap_var, skip_reason = apply_strategy_preprocess(
                crop_bgr, strategy, base_cfg
            )
            stage_totals["crops_evaluated"] += 1
            if skip_reason is not None:
                stage_totals["crops_skipped_size_or_blur"] += 1
                reads.append(
                    SingleJerseyRead(
                        crop_id=str(rec["crop_id"]),
                        source_frame_index=int(rec["source_frame_index"]),
                        timestamp_sec=float(rec["timestamp_sec"]),
                        crop_quality=round(float(rec["quality"]["quality_score"]), 4),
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
                )
                continue

            ocr_hits = ocr_backend.read_text(processed)
            if ocr_hits:
                stage_totals["stage1_text_detection_hits"] += 1
            non_empty = [h for h in ocr_hits if str(h.text).strip()]
            if non_empty:
                stage_totals["stage2_text_recognition_nonempty"] += 1

            best_hit = max(non_empty, key=lambda h: float(h.confidence)) if non_empty else None
            raw_text = best_hit.text if best_hit else None
            ocr_conf = float(best_hit.confidence) if best_hit else 0.0
            parsed = (
                parse_jersey_digits(raw_text, base_cfg.min_jersey_number, base_cfg.max_jersey_number)
                if raw_text
                else None
            )
            if parsed is not None:
                stage_totals["stage3_digit_parse_valid"] += 1

            valid_roster = False
            counted = False
            vote_weight = 0.0
            exclude_reason: str | None = None
            if parsed is None:
                exclude_reason = "no_valid_digits"
            else:
                valid_roster, _ = _lookup_team_roster_candidates(
                    parsed, team_label, roster, DEFAULT_TEAM_LABEL_TO_ID
                )
                if valid_roster:
                    stage_totals["stage4_roster_compatible"] += 1
                if ocr_conf < base_cfg.min_read_ocr_confidence:
                    exclude_reason = "low_ocr_confidence"
                elif not valid_roster:
                    exclude_reason = "not_in_team_roster"
                else:
                    counted = True
                    vote_weight = round(float(rec["quality"]["quality_score"]) * ocr_conf, 4)

            if counted and (best_sample is None or ocr_conf > best_sample["ocr_conf"]):
                best_sample = {
                    "strategy": strategy.name,
                    "track_id": track_id,
                    "tracklet_id": tid,
                    "team_label": team_label,
                    "frame": int(rec["source_frame_index"]),
                    "parsed_number": parsed,
                    "ocr_conf": round(ocr_conf, 4),
                    "orig_torso": orig_torso.copy(),
                    "processed": processed.copy(),
                }

            reads.append(
                SingleJerseyRead(
                    crop_id=str(rec["crop_id"]),
                    source_frame_index=int(rec["source_frame_index"]),
                    timestamp_sec=float(rec["timestamp_sec"]),
                    crop_quality=round(float(rec["quality"]["quality_score"]), 4),
                    original_torso_wh=orig_wh,
                    ocr_input_wh=input_wh,
                    upscale_factor=scale,
                    laplacian_var=lap_var,
                    skipped_reason=None,
                    raw_ocr_text=raw_text,
                    parsed_number=parsed,
                    ocr_confidence=round(ocr_conf, 4),
                    valid_for_team_roster=valid_roster,
                    counted_in_vote=counted,
                    vote_weight=vote_weight,
                    exclude_reason=exclude_reason,
                )
            )

        agg = aggregate_jersey_votes(
            tracklet_id=tid,
            scene_segment_id=scene_seg_id,
            track_id=track_id,
            team_label=team_label,
            reads=reads,
            config=base_cfg,
            roster=roster,
            team_label_to_id=DEFAULT_TEAM_LABEL_TO_ID,
        )
        if agg.status == "resolved":
            stage_totals["stage5_final_resolved_tracklets"] += 1
        elif agg.status == "ambiguous":
            stage_totals["stage5_final_ambiguous_tracklets"] += 1
        else:
            stage_totals["stage5_final_unresolved_tracklets"] += 1

        results_by_tid[tid] = agg.to_dict()
        if best_sample is not None and agg.status == "resolved":
            best_sample["final_status"] = agg.status
            best_sample["consensus_number"] = agg.consensus_number
            best_sample["votes"] = agg.vote_count_used
            visual_samples.append(best_sample)

    return results_by_tid, dict(stage_totals), visual_samples


def _render_review_sheet(samples: list[dict[str, Any]], out_path: Path) -> Path | None:
    if not samples:
        return None
    tw, th = 110, 110
    row_h = th + 42
    w_total = 260 + 2 * (tw + 10) + 20
    h_total = 44 + len(samples) * row_h
    canvas = np.full((h_total, w_total, 3), 24, dtype=np.uint8)
    cv2.putText(
        canvas,
        "EXP B REVIEW: RESOLVED JERSEY READS (ORIG | PROCESSED)",
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 220, 90),
        1,
        cv2.LINE_AA,
    )
    y = 44
    for s in samples:
        exp = EXPECTED_NUMBERS_FOR_REVIEW.get(int(s["track_id"]))
        match_tag = "OK" if exp == s["consensus_number"] else f"CHECK(exp={exp})"
        color = (90, 230, 120) if exp == s["consensus_number"] else (90, 140, 255)
        cv2.putText(canvas, f"{s['strategy']}", (12, y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 235, 235), 1)
        cv2.putText(canvas, f"T{s['track_id']} [{s['team_label']}] -> #{s['consensus_number']}", (12, y + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1)
        cv2.putText(canvas, f"ocr={s['ocr_conf']:.2f} votes={s['votes']} f{s['frame']}", (12, y + 76), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (185, 195, 205), 1)
        cv2.putText(canvas, match_tag, (12, y + 98), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

        for col, key in enumerate(("orig_torso", "processed")):
            x = 260 + col * (tw + 10)
            tile = np.full((th, tw, 3), 40, dtype=np.uint8)
            img = s[key]
            if img is not None and img.size > 0:
                ih, iw = img.shape[:2]
                sc = min(tw / max(iw, 1), th / max(ih, 1))
                nw, nh = max(1, int(iw * sc)), max(1, int(ih * sc))
                rz = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
                tile[(th - nh) // 2:(th - nh) // 2 + nh, (tw - nw) // 2:(tw - nw) // 2 + nw] = rz
            canvas[y:y + th, x:x + tw] = tile
            cv2.rectangle(canvas, (x, y), (x + tw, y + th), color, 1)
        y += row_h
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return out_path


def run_exp_b_stage1(
    crops_provenance_jsonl: str | Path,
    team_classifications_jsonl: str | Path,
    frozen_jersey_reads_jsonl: str | Path,
    roster_json: str | Path,
    output_dir: str | Path,
    ocr_backend: OCRBackend,
    diagnostic_rec_only: bool = False,
) -> dict[str, Any]:
    """Execute Experiment B Stage 1 ablation with strict S0 reproducibility gate."""
    prov_p = Path(crops_provenance_jsonl)
    team_p = Path(team_classifications_jsonl)
    jer_p = Path(frozen_jersey_reads_jsonl)
    ros_p = Path(roster_json)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frozen_files = [prov_p, team_p, jer_p, ros_p]
    hashes_before = {str(p): _sha256(p) for p in frozen_files}

    roster = load_roster(ros_p, require_verified=False)
    base_cfg = JerseyOCRConfig()

    # Step 1: Extract existing frozen M4.4 reads for targets + controls
    all_ids = list(TARGET_TRACK_IDS) + list(CONTROL_TRACK_IDS)
    target_diag = extract_target_diagnostics(jer_p, all_ids)
    (out_dir / "target_diagnostics.json").write_text(json.dumps(target_diag, indent=2), encoding="utf-8")

    # Index crops and teams for selected 13 tracklets
    crops_by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    tid_by_num: dict[int, str] = {}
    for row in _read_jsonl(prov_p):
        if row.get("selected_for_tracklet") and int(row.get("track_id", -1)) in all_ids:
            tid = str(row["tracklet_id"])
            crops_by_tid[tid].append(row)
            tid_by_num[int(row["track_id"])] = tid
    team_map = {str(r["tracklet_id"]): str(r.get("team_label", "unknown")) for r in _read_jsonl(team_p)}
    selected_tids = [tid_by_num[n] for n in all_ids if n in tid_by_num]

    # Step 2: S0 reproducibility gate (MUST match frozen M4.4 exactly!)
    frozen_by_tid = {str(r["tracklet_id"]): r for r in _read_jsonl(jer_p)}
    s0_res, s0_stages, s0_samples = _evaluate_strategy_on_tracklets(
        STRATEGIES[0], selected_tids, crops_by_tid, team_map, ocr_backend, base_cfg, roster
    )
    s0_mismatches = []
    for tid in selected_tids:
        f = frozen_by_tid.get(tid, {})
        s = s0_res.get(tid, {})
        if (f.get("status"), f.get("consensus_number")) != (s.get("status"), s.get("consensus_number")):
            s0_mismatches.append(
                {
                    "tracklet_id": tid,
                    "frozen": {"status": f.get("status"), "consensus_number": f.get("consensus_number")},
                    "s0": {"status": s.get("status"), "consensus_number": s.get("consensus_number")},
                }
            )

    if s0_mismatches:
        report = {
            "phase": "Experiment_B_Stage_1",
            "status": "STOPPED_S0_REPRODUCIBILITY_MISMATCH",
            "s0_mismatches": s0_mismatches,
            "s0_stage_counts": s0_stages,
            "checksums_unchanged": hashes_before == {str(p): _sha256(p) for p in frozen_files},
        }
        (out_dir / "ablation_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    # Step 3: Run S1-S4 only AFTER S0 gate passes!
    strategy_reports: dict[str, Any] = {}
    all_visual_samples: list[dict[str, Any]] = list(s0_samples)

    def _summarize_one(name: str, res_map: dict[str, dict[str, Any]], stages: dict[str, int]) -> dict[str, Any]:
        target_outcomes = {}
        control_outcomes = {}
        target_correct = target_wrong = control_false_pos = 0
        for num in TARGET_TRACK_IDS:
            tid = tid_by_num.get(num)
            if not tid:
                continue
            r = res_map.get(tid, {})
            exp = EXPECTED_NUMBERS_FOR_REVIEW.get(num)
            got = r.get("consensus_number")
            if r.get("status") == "resolved":
                if got == exp:
                    target_correct += 1
                else:
                    target_wrong += 1
            target_outcomes[f"T{num}"] = {
                "expected": exp,
                "status": r.get("status"),
                "consensus_number": got,
                "ocr_conf": r.get("consensus_ocr_confidence"),
                "votes": r.get("vote_count_used"),
            }
        for num in CONTROL_TRACK_IDS:
            tid = tid_by_num.get(num)
            if not tid:
                continue
            r = res_map.get(tid, {})
            exp = EXPECTED_NUMBERS_FOR_REVIEW.get(num)
            if exp is None and r.get("status") == "resolved":
                control_false_pos += 1
            elif exp is not None and r.get("status") == "resolved" and r.get("consensus_number") != exp:
                control_false_pos += 1
            control_outcomes[f"T{num}"] = {
                "expected": exp,
                "status": r.get("status"),
                "consensus_number": r.get("consensus_number"),
                "ocr_conf": r.get("consensus_ocr_confidence"),
                "votes": r.get("vote_count_used"),
            }
        return {
            "strategy": name,
            "stage_counts": stages,
            "targets_resolved_correct": target_correct,
            "targets_resolved_wrong": target_wrong,
            "control_false_positives": control_false_pos,
            "target_outcomes": target_outcomes,
            "control_outcomes": control_outcomes,
        }

    strategy_reports["S0_baseline"] = _summarize_one("S0_baseline", s0_res, s0_stages)
    for strat in STRATEGIES[1:]:
        res_map, stages, samples = _evaluate_strategy_on_tracklets(
            strat, selected_tids, crops_by_tid, team_map, ocr_backend, base_cfg, roster
        )
        strategy_reports[strat.name] = _summarize_one(strat.name, res_map, stages)
        all_visual_samples.extend(samples)

    sheet_path = _render_review_sheet(all_visual_samples, out_dir / "exp_b_review_sheet.jpg")

    # Optional strictly diagnostic recognition-only probe (NEVER fed into voting!)
    diag_rec_path: str | None = None
    if diagnostic_rec_only:
        engine = getattr(ocr_backend, "_engine", None)
        rec_notes = []
        if engine is not None and hasattr(engine, "recognize"):
            for num in TARGET_TRACK_IDS:
                tid = tid_by_num.get(num)
                if not tid:
                    continue
                for rec in select_temporally_spaced_crops(crops_by_tid[tid], 3, 5):
                    img = cv2.imread(str(rec["saved_path"]), cv2.IMREAD_COLOR)
                    if img is None:
                        continue
                    _, proc, *_ = apply_strategy_preprocess(img, STRATEGIES[2], base_cfg)
                    try:
                        raw = engine.recognize(proc, allowlist="0123456789")
                        rec_notes.append({"track_id": num, "frame": rec["source_frame_index"], "raw_recognize": str(raw)})
                    except Exception as exc:
                        rec_notes.append({"track_id": num, "frame": rec["source_frame_index"], "error": str(exc)})
        diag_p = out_dir / "diagnostic_rec_only.json"
        diag_p.write_text(
            json.dumps({"diagnostic_only_never_in_voting": True, "probes": rec_notes}, indent=2),
            encoding="utf-8",
        )
        diag_rec_path = str(diag_p)

    hashes_after = {str(p): _sha256(p) for p in frozen_files}
    checksums_unchanged = hashes_before == hashes_after
    summary = {
        "phase": "Experiment_B_Stage_1",
        "status": "COMPLETED_STOPPED_FOR_REVIEW",
        "s0_reproduces_frozen_m4_4": True,
        "s0_mismatches": [],
        "auto_promoted": False,
        "strategies": strategy_reports,
        "checksums_unchanged": checksums_unchanged,
        "output_paths": {
            "target_diagnostics_json": str(out_dir / "target_diagnostics.json"),
            "ablation_summary_json": str(out_dir / "ablation_summary.json"),
            "review_sheet_jpg": str(sheet_path) if sheet_path else None,
            "diagnostic_rec_only_json": diag_rec_path,
        },
    }
    (out_dir / "ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "checksum_verification.json").write_text(
        json.dumps({"unchanged": checksums_unchanged, "before": hashes_before, "after": hashes_after}, indent=2),
        encoding="utf-8",
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="run_exp_b_jersey_ablation")
    p.add_argument("--crops-provenance", required=True)
    p.add_argument("--teams", required=True)
    p.add_argument("--frozen-jersey-reads", required=True)
    p.add_argument("--roster", default="configs/rosters/wc2018_portugal_vs_spain_verified_roster.json")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--backend", default="easyocr")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--diagnostic-rec-only", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(level="INFO")
    ocr = create_ocr_backend(backend_name=args.backend, lang="en", use_gpu=not args.cpu, min_confidence=0.25)
    summary = run_exp_b_stage1(
        crops_provenance_jsonl=args.crops_provenance,
        team_classifications_jsonl=args.teams,
        frozen_jersey_reads_jsonl=args.frozen_jersey_reads,
        roster_json=args.roster,
        output_dir=args.output_dir,
        ocr_backend=ocr,
        diagnostic_rec_only=args.diagnostic_rec_only,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary.get("checksums_unchanged", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
