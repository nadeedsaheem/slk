"""Phase M4.6: Constrained multi-cue global player identity matcher.

Design guarantees:
  - Uses team compatibility, temporal exclusivity, substitution/on-pitch timelines,
    jersey-number evidence, relative within-team OSNet ranking/margins, multi-crop
    similarity, and contamination/outlier guards.
  - Never uses OSNet cosine similarity as standalone identity proof or with a
    universal absolute cutoff.
  - Provides explicit unmatched options (`unresolved` / `ambiguous`) so uncertain
    tracklets are never forced into an identity.
  - Keeps game-specific floating name-label annotations completely isolated from
    this general matcher.
  - Never modifies M2, M3, or M4.1-M4.5 input files.
"""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from matchvision.classification.identity_store import LocalFileIdentityStore
from matchvision.classification.models import MatchRoster
from matchvision.classification.roster import get_on_pitch_player_ids

logger = logging.getLogger(__name__)

VALID_TEAMS = frozenset({"team_a", "team_b"})

DEFAULT_INVESTIGATED_PAIRS: tuple[tuple[int, int, str], ...] = (
    (5, 158, "T5 <-> T158 (jersey #27, team_b)"),
    (22, 118, "T22 <-> T118 (team_b)"),
    (20, 70, "T20 <-> T70 (team_a)"),
    (11, 45, "T11 <-> T45 (team_a)"),
    (149, 164, "T149 <-> T164 (jersey #23, team_b)"),
    (70, 154, "T70 <-> T154 (chain check, team_a)"),
    (154, 197, "T154 <-> T197 (chain check, team_a)"),
    (70, 197, "T70 <-> T197 (chain check, team_a)"),
    (35, 160, "T35 <-> T160 (sideline/background FP check, team_a)"),
)


@dataclass(frozen=True)
class GlobalMatcherConfig:
    """Thresholds for conservative constrained multi-cue identity matching."""

    # Temporal exclusivity: tracklets separated by fewer than this many frames conflict.
    min_temporal_gap_frames: int = 1
    # Relative within-team OSNet evidence (NOT a universal raw cosine cutoff!)
    min_within_team_z_score: float = 1.25
    min_rank_margin: float = 0.008
    min_max_crop_sim_for_auto: float = 0.80
    # When jersey numbers match identically on both tracklets (same team, non-overlapping)
    min_z_score_with_jersey_match: float = -0.25
    # Border/contamination guards (to block sideline FPs like T35 <-> T160)
    max_border_touch_fraction: float = 0.50
    max_green_fallback_fraction: float = 0.50
    min_team_confidence: float = 0.65
    min_tracklet_active_frames: int = 6
    # Opt-in neutral-color guard mode: "legacy_rgb" (frozen baseline default) | "kit_aware"
    neutral_guard_mode: str = "legacy_rgb"
    # Review queue priority limits
    review_queue_limit: int = 100


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def tracklets_temporally_overlap(
    start_a: int,
    end_a: int,
    start_b: int,
    end_b: int,
    min_gap_frames: int = 1,
) -> bool:
    """Return True if two frame intervals overlap or are closer than min_gap_frames."""
    gap = max(0, int(min_gap_frames) - 1)
    return max(start_a, start_b) <= min(end_a, end_b) + gap


def _load_crop_contamination_stats(
    crops_provenance_jsonl: str | Path | None,
) -> dict[str, dict[str, Any]]:
    """Optional read-only scan of M4.1 crop QA to flag border/overlap/blur contamination."""
    if not crops_provenance_jsonl:
        return {}
    path = Path(crops_provenance_jsonl)
    if not path.exists():
        return {}

    per_trk: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "border": 0, "hud": 0, "peer_overlap": 0, "selected": 0}
    )
    for row in _read_jsonl(path):
        tid = str(row.get("tracklet_id", ""))
        stats = per_trk[tid]
        stats["total"] += 1
        if row.get("selected_for_tracklet") or row.get("selected"):
            stats["selected"] += 1
        qual = row.get("quality") if isinstance(row.get("quality"), dict) else row
        reasons = set(qual.get("rejection_reasons", []))
        if qual.get("border_touch") or "border_truncated" in reasons:
            stats["border"] += 1
        if qual.get("hud_overlap") or "hud_overlap" in reasons:
            stats["hud"] += 1
        if "high_peer_overlap" in reasons:
            stats["peer_overlap"] += 1

    out: dict[str, dict[str, Any]] = {}
    for tid, s in per_trk.items():
        denom = max(s["total"], 1)
        out[tid] = {
            "candidates_total": s["total"],
            "selected_crops": s["selected"],
            "border_touch_fraction": round(s["border"] / denom, 4),
            "hud_overlap_fraction": round(s["hud"] / denom, 4),
            "peer_overlap_fraction": round(s["peer_overlap"] / denom, 4),
        }
    return out


VALID_NEUTRAL_GUARD_MODES = frozenset({"legacy_rgb", "kit_aware"})


def _is_neutral_bright_bgr(b: float, g: float, r: float) -> bool:
    return abs(r - b) < 20.0 and abs(r - g) < 20.0 and r > 150.0


def _hex_is_neutral_bright(hex_color: str | None) -> bool:
    if not hex_color or not isinstance(hex_color, str):
        return False
    h = hex_color.strip().lstrip("#")
    if len(h) != 6:
        return False
    try:
        r = float(int(h[0:2], 16))
        g = float(int(h[2:4], 16))
        b = float(int(h[4:6], 16))
    except ValueError:
        return False
    return _is_neutral_bright_bgr(b, g, r)


def _detect_contamination_flags(
    tracklet: dict[str, Any],
    team_info: dict[str, Any],
    crop_stats: dict[str, Any],
    cfg: GlobalMatcherConfig,
    explicit_flags: Sequence[str] = (),
    roster: MatchRoster | None = None,
) -> list[str]:
    if cfg.neutral_guard_mode not in VALID_NEUTRAL_GUARD_MODES:
        raise ValueError(
            f"Invalid neutral_guard_mode '{cfg.neutral_guard_mode}'; expected one of {sorted(VALID_NEUTRAL_GUARD_MODES)}."
        )
    flags: list[str] = list(explicit_flags)
    team_label = str(team_info.get("team_label", "unknown"))
    team_conf = float(team_info.get("confidence", 0.0))

    if team_label not in VALID_TEAMS:
        flags.append(f"non_team_label:{team_label}")
    elif team_conf < cfg.min_team_confidence:
        flags.append("low_team_confidence")

    crops_used = max(int(team_info.get("crops_used", 0)), 1)
    green_fb = int(team_info.get("green_fallback_crops", 0))
    if green_fb / crops_used > cfg.max_green_fallback_fraction:
        flags.append("high_green_fallback_gk_or_ref_risk")

    if int(tracklet.get("active_frame_count", 0)) < cfg.min_tracklet_active_frames:
        flags.append("very_short_tracklet")

    if crop_stats:
        if crop_stats.get("border_touch_fraction", 0.0) >= cfg.max_border_touch_fraction:
            flags.append("frequent_border_truncation_sideline_risk")
        if crop_stats.get("peer_overlap_fraction", 0.0) >= 0.25:
            flags.append("frequent_multi_player_overlap")
        if crop_stats.get("hud_overlap_fraction", 0.0) >= 0.25:
            flags.append("frequent_hud_overlap")

    # Heuristic check for neutral bright shirts (suppressed ONLY in kit_aware mode when all 4 checks pass)
    rep_bgr = team_info.get("representative_bgr")
    if isinstance(rep_bgr, list) and len(rep_bgr) == 3:
        b, g, r = float(rep_bgr[0]), float(rep_bgr[1]), float(rep_bgr[2])
        if _is_neutral_bright_bgr(b, g, r):
            exempt_neutral_kit = False
            if cfg.neutral_guard_mode == "kit_aware" and roster is not None:
                is_verified_roster = (not roster.is_template) and (roster.verification_status == "verified")
                team_entry = next((t for t in roster.teams if t.team_id == team_label), None)
                team_expects_neutral = (
                    team_entry is not None and _hex_is_neutral_bright(team_entry.primary_kit_color_hex)
                )
                exempt_neutral_kit = (
                    is_verified_roster
                    and team_label in VALID_TEAMS
                    and team_conf >= cfg.min_team_confidence
                    and team_expects_neutral
                )
            if not exempt_neutral_kit:
                flags.append("neutral_non_kit_appearance_risk")

    return sorted(set(flags))


def _extract_jersey_candidate_numbers(record: dict[str, Any] | None) -> tuple[set[int], set[int], int | None]:
    """Return (all_candidate_numbers, conflicting_numbers, winning_number) from an M4.4 record."""
    if not record or not isinstance(record, dict):
        return set(), set(), None

    def _safe_int(val: Any) -> int | None:
        try:
            if val is None or isinstance(val, bool):
                return None
            return int(str(val).strip())
        except (ValueError, TypeError):
            return None

    conflicting: set[int] = set()
    raw_conf = record.get("conflicting_numbers")
    if isinstance(raw_conf, (list, tuple, set)):
        for item in raw_conf:
            parsed = _safe_int(item)
            if parsed is not None:
                conflicting.add(parsed)

    vote_numbers: dict[int, float] = {}
    breakdown = record.get("vote_breakdown_by_number")
    if isinstance(breakdown, dict):
        for k, meta in breakdown.items():
            parsed = _safe_int(k)
            if parsed is None:
                continue
            score = 0.0
            if isinstance(meta, dict):
                raw_score = meta.get("weighted_vote", meta.get("vote_count", 0.0))
                try:
                    score = float(raw_score)
                except (ValueError, TypeError):
                    score = 0.0
            vote_numbers[parsed] = score

    consensus_num = _safe_int(record.get("consensus_number"))
    all_candidates = set(conflicting) | set(vote_numbers.keys())
    if consensus_num is not None:
        all_candidates.add(consensus_num)

    winning_num = consensus_num
    if winning_num is None and vote_numbers:
        winning_num = max(vote_numbers.items(), key=lambda kv: (kv[1], kv[0]))[0]

    return all_candidates, conflicting, winning_num


def _jersey_relation(
    j_a: dict[str, Any] | None,
    j_b: dict[str, Any] | None,
) -> tuple[str, dict[str, Any]]:
    """Compare two M4.4 jersey records using both conflicting_numbers and vote_breakdown_by_number."""
    if not j_a or not j_b:
        return "no_jersey_data", {
            "status_a": None,
            "status_b": None,
            "candidate_numbers_a": [],
            "candidate_numbers_b": [],
            "shared_candidates": [],
        }

    st_a = str(j_a.get("status", "unresolved"))
    st_b = str(j_b.get("status", "unresolved"))
    cands_a, conf_a, win_a = _extract_jersey_candidate_numbers(j_a)
    cands_b, conf_b, win_b = _extract_jersey_candidate_numbers(j_b)
    num_a = j_a.get("consensus_number")
    num_b = j_b.get("consensus_number")
    shared = sorted(cands_a & cands_b)

    info = {
        "status_a": st_a,
        "status_b": st_b,
        "number_a": num_a,
        "number_b": num_b,
        "winning_number_a": win_a,
        "winning_number_b": win_b,
        "conflicting_a": sorted(conf_a),
        "conflicting_b": sorted(conf_b),
        "candidate_numbers_a": sorted(cands_a),
        "candidate_numbers_b": sorted(cands_b),
        "shared_candidates": shared,
        "ocr_conf_a": j_a.get("consensus_ocr_confidence", 0.0),
        "ocr_conf_b": j_b.get("consensus_ocr_confidence", 0.0),
    }

    if st_a == "resolved" and st_b == "resolved":
        if win_a is not None and win_b is not None:
            if win_a == win_b:
                return "resolved_match", info
            return "resolved_conflict", info

    # One resolved, one ambiguous whose vote breakdown or conflicting digits share the winning number
    if st_a == "resolved" and st_b == "ambiguous" and win_a is not None and win_a in cands_b:
        return "ambiguous_candidate_support", info
    if st_b == "resolved" and st_a == "ambiguous" and win_b is not None and win_b in cands_a:
        return "ambiguous_candidate_support", info

    if st_a == "ambiguous" or st_b == "ambiguous":
        return "ambiguous_unresolved", info
    return "unresolved_both", info


def _load_embeddings_npz(
    npz_path: str | Path,
) -> tuple[dict[str, np.ndarray], dict[str, list[np.ndarray]]]:
    """Return (centroid_by_tracklet, list_of_crop_embs_by_tracklet)."""
    data = np.load(Path(npz_path), allow_pickle=False)
    centroids: dict[str, np.ndarray] = {}
    for tid, vec in zip(data["tracklet_ids"].tolist(), data["tracklet_centroids"]):
        centroids[str(tid)] = np.asarray(vec, dtype=np.float32)

    crop_embs: dict[str, list[np.ndarray]] = defaultdict(list)
    for tid, vec in zip(data["crop_tracklet_ids"].tolist(), data["crop_embeddings"]):
        crop_embs[str(tid)].append(np.asarray(vec, dtype=np.float32))
    return centroids, crop_embs


def _compute_max_and_topk_crop_sim(
    embs_a: list[np.ndarray],
    embs_b: list[np.ndarray],
    top_k: int = 3,
) -> tuple[float, float]:
    if not embs_a or not embs_b:
        return 0.0, 0.0
    mat_a = np.vstack(embs_a)
    mat_b = np.vstack(embs_b)
    sim_mat = mat_a @ mat_b.T
    flat = sim_mat.ravel()
    max_sim = float(np.max(flat))
    k = min(max(int(top_k), 1), flat.size)
    top_k_mean = float(np.mean(np.partition(flat, -k)[-k:]))
    return max_sim, top_k_mean


def _build_within_team_stats(
    team_tracklet_ids: dict[str, list[str]],
    centroids: dict[str, np.ndarray],
) -> tuple[
    dict[str, dict[str, Any]],
    dict[tuple[str, str], dict[str, Any]],
]:
    """Compute per-tracklet relative similarity stats & pairwise ranks inside each team."""
    per_trk_stats: dict[str, dict[str, Any]] = {}
    pair_rel: dict[tuple[str, str], dict[str, Any]] = {}

    for team, tids in team_tracklet_ids.items():
        if team not in VALID_TEAMS:
            continue
        valid_tids = [t for t in tids if t in centroids]
        if len(valid_tids) < 2:
            continue

        # Compute full within-team centroid similarity matrix
        mat = np.vstack([centroids[t] for t in valid_tids])
        sim_mat = mat @ mat.T

        rankings: dict[str, list[tuple[float, str]]] = {}
        for i, tid_a in enumerate(valid_tids):
            others = [(float(sim_mat[i, j]), valid_tids[j]) for j in range(len(valid_tids)) if j != i]
            others.sort(key=lambda x: x[0], reverse=True)
            rankings[tid_a] = others
            vals = np.asarray([s for s, _ in others], dtype=np.float32)
            mean_s = float(np.mean(vals))
            std_s = float(np.std(vals))
            top1_s = others[0][0]
            top2_s = others[1][0] if len(others) > 1 else top1_s
            per_trk_stats[tid_a] = {
                "team": team,
                "pool_size": len(others),
                "mean_sim": round(mean_s, 4),
                "std_sim": round(std_s, 4),
                "top1_sim": round(top1_s, 4),
                "top1_partner": others[0][1],
                "top2_sim": round(top2_s, 4),
                "top1_margin": round(top1_s - top2_s, 4),
            }

        rank_index: dict[tuple[str, str], tuple[int, float]] = {}
        for tid_a, others in rankings.items():
            for rank_1idx, (s, tid_b) in enumerate(others, start=1):
                rank_index[(tid_a, tid_b)] = (rank_1idx, s)

        for i in range(len(valid_tids)):
            for j in range(i + 1, len(valid_tids)):
                tid_a, tid_b = valid_tids[i], valid_tids[j]
                rank_ab, sim_ab = rank_index[(tid_a, tid_b)]
                rank_ba, _ = rank_index[(tid_b, tid_a)]
                st_a = per_trk_stats[tid_a]
                st_b = per_trk_stats[tid_b]
                z_ab = (sim_ab - st_a["mean_sim"]) / max(st_a["std_sim"], 1e-4)
                z_ba = (sim_ab - st_b["mean_sim"]) / max(st_b["std_sim"], 1e-4)
                entry = {
                    "centroid_sim": round(sim_ab, 4),
                    "rank_a_to_b": rank_ab,
                    "rank_b_to_a": rank_ba,
                    "pool_size": st_a["pool_size"],
                    "z_score_a": round(float(z_ab), 3),
                    "z_score_b": round(float(z_ba), 3),
                    "min_z_score": round(float(min(z_ab, z_ba)), 3),
                    "is_mutual_top1": (rank_ab == 1 and rank_ba == 1),
                    "is_mutual_top3": (rank_ab <= 3 and rank_ba <= 3),
                    "margin_a": st_a["top1_margin"] if rank_ab == 1 else 0.0,
                    "margin_b": st_b["top1_margin"] if rank_ba == 1 else 0.0,
                }
                pair_rel[(tid_a, tid_b)] = entry
                pair_rel[(tid_b, tid_a)] = {
                    **entry,
                    "rank_a_to_b": rank_ba,
                    "rank_b_to_a": rank_ab,
                    "z_score_a": round(float(z_ba), 3),
                    "z_score_b": round(float(z_ab), 3),
                    "margin_a": entry["margin_b"],
                    "margin_b": entry["margin_a"],
                }

    return per_trk_stats, pair_rel


def _evaluate_pair_evidence(
    tid_a: str,
    tid_b: str,
    tracklet_map: dict[str, dict[str, Any]],
    team_map: dict[str, dict[str, Any]],
    jersey_map: dict[str, dict[str, Any]],
    contamination_map: dict[str, list[str]],
    pair_rel_map: dict[tuple[str, str], dict[str, Any]],
    crop_embs: dict[str, list[np.ndarray]],
    cfg: GlobalMatcherConfig,
) -> dict[str, Any]:
    """Evaluate all constraints & cues for linking tracklet A and tracklet B."""
    t_a, t_b = tracklet_map[tid_a], tracklet_map[tid_b]
    team_a = str(team_map.get(tid_a, {}).get("team_label", "unknown"))
    team_b = str(team_map.get(tid_b, {}).get("team_label", "unknown"))
    overlap = tracklets_temporally_overlap(
        int(t_a["start_frame"]),
        int(t_a["end_frame"]),
        int(t_b["start_frame"]),
        int(t_b["end_frame"]),
        min_gap_frames=cfg.min_temporal_gap_frames,
    )
    frame_gap = max(
        int(t_b["start_frame"]) - int(t_a["end_frame"]),
        int(t_a["start_frame"]) - int(t_b["end_frame"]),
    )
    same_segment = int(t_a.get("scene_segment_id", 0)) == int(t_b.get("scene_segment_id", 0))
    j_rel, j_info = _jersey_relation(jersey_map.get(tid_a), jersey_map.get(tid_b))
    contam_a = contamination_map.get(tid_a, [])
    contam_b = contamination_map.get(tid_b, [])

    rel = pair_rel_map.get((tid_a, tid_b), {})
    max_crop_sim, top_k_sim = _compute_max_and_topk_crop_sim(crop_embs.get(tid_a, []), crop_embs.get(tid_b, []))

    blocking_reasons: list[str] = []
    if team_a not in VALID_TEAMS or team_b not in VALID_TEAMS:
        blocking_reasons.append("non_team_tracklet")
    elif team_a != team_b:
        blocking_reasons.append("cross_team_mismatch")
    if overlap:
        blocking_reasons.append("temporal_overlap")
    if j_rel == "resolved_conflict":
        blocking_reasons.append("jersey_number_conflict")
    if contam_a or contam_b:
        blocking_reasons.append("contamination_or_quality_risk")

    decision = "weak_no_match"
    confidence = 0.0
    rationale = "insufficient_multi_cue_evidence"

    if blocking_reasons:
        decision = "blocked"
        rationale = ",".join(blocking_reasons)
    else:
        min_z = float(rel.get("min_z_score", -99.0))
        is_m1 = bool(rel.get("is_mutual_top1", False))
        is_m3 = bool(rel.get("is_mutual_top3", False))
        min_margin = min(float(rel.get("margin_a", 0.0)), float(rel.get("margin_b", 0.0)))

        # Path A: Confirmed same jersey number + compatible team + non-overlapping + non-contradictory ReID
        if j_rel == "resolved_match" and min_z >= cfg.min_z_score_with_jersey_match:
            decision = "safe_merge"
            confidence = round(min(0.96, 0.80 + 0.05 * max(0.0, min_z)), 4)
            rationale = "same_team_non_overlapping_jersey_match_with_appearance_support"
        # Path B: Shared jersey candidate with conflicting secondary reading -> ALWAYS human review (never auto-merge)
        elif j_rel == "ambiguous_candidate_support" and is_m3 and min_z >= cfg.min_z_score_with_jersey_match:
            decision = "ambiguous_review"
            confidence = round(min(0.82, 0.58 + 0.06 * max(0.0, min_z)), 4)
            rationale = "shared_jersey_candidate_with_conflicting_read_requires_review"
        # Path C: Pure relative ReID (no jersey conflict) — strict mutual top-1 + z-score + margin + multi-crop
        elif (
            is_m1
            and min_z >= cfg.min_within_team_z_score
            and min_margin >= cfg.min_rank_margin
            and max_crop_sim >= cfg.min_max_crop_sim_for_auto
        ):
            decision = "safe_merge"
            confidence = round(min(0.86, 0.65 + 0.05 * max(0.0, min_z)), 4)
            rationale = "mutual_top1_high_relative_margin_no_conflict"
        # Path D: Mutual top-3 or strong z-score without top-1 margin -> ambiguous review, NOT auto-merged
        elif is_m3 and min_z >= cfg.min_within_team_z_score:
            decision = "ambiguous_review"
            confidence = round(min(0.68, 0.45 + 0.05 * max(0.0, min_z)), 4)
            rationale = "mutual_top3_appearance_only_insufficient_margin_or_jersey"
        else:
            decision = "weak_no_match"
            confidence = round(max(0.0, min(0.40, 0.20 + 0.05 * min_z)), 4)
            rationale = "relative_rank_or_margin_insufficient"

    return {
        "tracklet_a": tid_a,
        "tracklet_b": tid_b,
        "track_id_a": int(t_a["track_id"]),
        "track_id_b": int(t_b["track_id"]),
        "team_a": team_a,
        "team_b": team_b,
        "same_scene_segment": same_segment,
        "frames_a": [int(t_a["start_frame"]), int(t_a["end_frame"])],
        "frames_b": [int(t_b["start_frame"]), int(t_b["end_frame"])],
        "temporal_overlap": overlap,
        "frame_gap": frame_gap,
        "jersey_relation": j_rel,
        "jersey_evidence": j_info,
        "appearance_relative": rel,
        "max_crop_cosine_sim": round(max_crop_sim, 4),
        "top_k_mean_crop_sim": round(top_k_sim, 4),
        "contamination_flags_a": contam_a,
        "contamination_flags_b": contam_b,
        "blocking_reasons": blocking_reasons,
        "decision": decision,
        "confidence": confidence,
        "rationale": rationale,
    }


def verify_no_simultaneous_duplicates(
    assignments: Sequence[dict[str, Any]],
    tracklet_map: dict[str, dict[str, Any]],
    min_gap_frames: int = 1,
) -> dict[str, Any]:
    """Post-assignment hard check asserting zero simultaneous duplicate global player IDs."""
    by_gid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in assignments:
        gid = item.get("global_player_id")
        if gid and item.get("status") == "matched":
            by_gid[str(gid)].append(item)

    violations: list[dict[str, Any]] = []
    for gid, items in sorted(by_gid.items()):
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                tid_a = str(items[i]["tracklet_id"])
                tid_b = str(items[j]["tracklet_id"])
                t_a, t_b = tracklet_map[tid_a], tracklet_map[tid_b]
                if tracklets_temporally_overlap(
                    int(t_a["start_frame"]),
                    int(t_a["end_frame"]),
                    int(t_b["start_frame"]),
                    int(t_b["end_frame"]),
                    min_gap_frames=min_gap_frames,
                ):
                    violations.append(
                        {
                            "global_player_id": gid,
                            "tracklet_a": tid_a,
                            "tracklet_b": tid_b,
                            "frames_a": [t_a["start_frame"], t_a["end_frame"]],
                            "frames_b": [t_b["start_frame"], t_b["end_frame"]],
                        }
                    )
    return {
        "passed": len(violations) == 0,
        "violation_count": len(violations),
        "violations": violations,
    }


def _group_can_accept(
    group_tids: list[str],
    candidate_tid: str,
    tracklet_map: dict[str, dict[str, Any]],
    jersey_map: dict[str, dict[str, Any]],
    min_gap_frames: int,
) -> tuple[bool, str]:
    t_c = tracklet_map[candidate_tid]
    for g_tid in group_tids:
        t_g = tracklet_map[g_tid]
        if tracklets_temporally_overlap(
            int(t_c["start_frame"]),
            int(t_c["end_frame"]),
            int(t_g["start_frame"]),
            int(t_g["end_frame"]),
            min_gap_frames=min_gap_frames,
        ):
            return False, "temporal_overlap_with_group_member"
        j_rel, _ = _jersey_relation(jersey_map.get(candidate_tid), jersey_map.get(g_tid))
        if j_rel == "resolved_conflict":
            return False, "jersey_conflict_with_group_member"
    return True, "ok"


def _assign_with_verified_roster(
    tracklets: list[dict[str, Any]],
    team_map: dict[str, dict[str, Any]],
    jersey_map: dict[str, dict[str, Any]],
    contamination_map: dict[str, list[str]],
    roster: MatchRoster,
    cfg: GlobalMatcherConfig,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Assign tracklets to verified roster players respecting team, substitutions, and overlap."""
    assignments: list[dict[str, Any]] = []
    # Map roster global_player_id -> assigned tracklet_ids (for temporal exclusivity)
    held_by_gid: dict[str, list[str]] = defaultdict(list)

    # Sort deterministically by resolved jersey first, then frame order
    def _sort_key(t: dict[str, Any]) -> tuple[int, int, str]:
        tid = str(t["tracklet_id"])
        j_st = jersey_map.get(tid, {}).get("status")
        return (0 if j_st == "resolved" else 1, int(t["start_frame"]), tid)

    players_by_team_jersey: dict[tuple[str, int], list[Any]] = defaultdict(list)
    for p in roster.players:
        players_by_team_jersey[(p.team_id, int(p.jersey_number))].append(p)

    tracklet_map = {str(t["tracklet_id"]): t for t in tracklets}

    for t in sorted(tracklets, key=_sort_key):
        tid = str(t["tracklet_id"])
        t_info = team_map.get(tid, {})
        team_label = str(t_info.get("team_label", "unknown"))
        j_info = jersey_map.get(tid, {})
        contam = contamination_map.get(tid, [])

        # On-pitch eligibility check using substitution/red-card timeline
        on_pitch_start = get_on_pitch_player_ids(roster, int(t["start_frame"]))
        on_pitch_end = get_on_pitch_player_ids(roster, int(t["end_frame"]))
        on_pitch_both = on_pitch_start & on_pitch_end

        status = "unresolved"
        gid: str | None = None
        conf = 0.0
        reason = "unmatched_insufficient_evidence"
        rejected: list[dict[str, Any]] = []

        if contam:
            status = "unresolved"
            reason = f"blocked_contamination:{','.join(contam)}"
        elif j_info.get("status") == "resolved" and j_info.get("consensus_number") is not None:
            num = int(j_info["consensus_number"])
            cands = players_by_team_jersey.get((team_label, num), [])
            if not cands:
                reason = f"no_roster_player_for_{team_label}_#{num}"
            else:
                for p in cands:
                    if p.roster_player_id not in on_pitch_both:
                        rejected.append(
                            {
                                "candidate_global_player_id": p.global_player_id,
                                "reason": "player_not_on_pitch_substitution_or_red_card",
                            }
                        )
                        continue
                    ok, grp_reason = _group_can_accept(
                        held_by_gid[p.global_player_id],
                        tid,
                        tracklet_map,
                        jersey_map,
                        cfg.min_temporal_gap_frames,
                    )
                    if not ok:
                        rejected.append(
                            {
                                "candidate_global_player_id": p.global_player_id,
                                "reason": grp_reason,
                            }
                        )
                        continue
                    gid = p.global_player_id
                    status = "matched"
                    conf = round(float(j_info.get("consensus_ocr_confidence", 0.75)), 4)
                    reason = "verified_roster_team_jersey_and_timeline_match"
                    held_by_gid[gid].append(tid)
                    break
                if status != "matched":
                    status = "ambiguous" if rejected else "unresolved"
                    reason = "jersey_candidate_blocked_by_timeline_or_overlap"
        elif j_info.get("status") == "ambiguous":
            status = "ambiguous"
            reason = "ambiguous_jersey_reads_not_forced"
        else:
            status = "unresolved"
            reason = "unmatched_no_verified_jersey_evidence"

        assignments.append(
            {
                "tracklet_id": tid,
                "scene_segment_id": int(t.get("scene_segment_id", 0)),
                "track_id": int(t["track_id"]),
                "team_label": team_label,
                "frames": [int(t["start_frame"]), int(t["end_frame"])],
                "timestamps_sec": [round(float(t.get("start_sec", 0.0)), 4), round(float(t.get("end_sec", 0.0)), 4)],
                "global_player_id": gid,
                "identity_scope": "verified_roster",
                "status": status,
                "confidence": conf,
                "decision_reason": reason,
                "evidence": {
                    "team_confidence": t_info.get("confidence", 0.0),
                    "jersey_status": j_info.get("status"),
                    "jersey_number": j_info.get("consensus_number"),
                    "jersey_conflicting": j_info.get("conflicting_numbers", []),
                    "contamination_flags": contam,
                },
                "rejected_alternatives": rejected,
                "requires_human_review": status != "matched",
            }
        )
    return assignments, held_by_gid


def run_global_identity_matching(
    tracklets_jsonl: str | Path,
    team_classifications_jsonl: str | Path,
    jersey_reads_jsonl: str | Path,
    reid_embeddings_npz: str | Path,
    output_dir: str | Path,
    config: GlobalMatcherConfig | None = None,
    roster: MatchRoster | None = None,
    crops_provenance_jsonl: str | Path | None = None,
    explicit_contamination_flags: dict[str, list[str]] | None = None,
    investigated_pairs: Sequence[tuple[int, int, str]] = DEFAULT_INVESTIGATED_PAIRS,
) -> dict[str, Any]:
    """Run M4.6 constrained global identity matching and persist to LocalFileIdentityStore."""
    cfg = config or GlobalMatcherConfig()
    trk_path = Path(tracklets_jsonl)
    team_path = Path(team_classifications_jsonl)
    jersey_path = Path(jersey_reads_jsonl)
    npz_path = Path(reid_embeddings_npz)

    for p in (trk_path, team_path, jersey_path, npz_path):
        if not p.exists():
            raise FileNotFoundError(f"Required M4.6 input not found: {p}")

    tracklets = _read_jsonl(trk_path)
    tracklet_map = {str(t["tracklet_id"]): t for t in tracklets}
    team_map = {str(r["tracklet_id"]): r for r in _read_jsonl(team_path)}
    jersey_map = {str(r["tracklet_id"]): r for r in _read_jsonl(jersey_path)}
    centroids, crop_embs = _load_embeddings_npz(npz_path)
    crop_stats_map = _load_crop_contamination_stats(crops_provenance_jsonl)

    contamination_map: dict[str, list[str]] = {}
    team_tracklet_ids: dict[str, list[str]] = defaultdict(list)
    for t in tracklets:
        tid = str(t["tracklet_id"])
        t_info = team_map.get(tid, {})
        team_label = str(t_info.get("team_label", "unknown"))
        team_tracklet_ids[team_label].append(tid)
        exp_flags = (explicit_contamination_flags or {}).get(tid, [])
        contamination_map[tid] = _detect_contamination_flags(
            t, t_info, crop_stats_map.get(tid, {}), cfg, explicit_flags=exp_flags, roster=roster
        )

    per_trk_rel_stats, pair_rel_map = _build_within_team_stats(team_tracklet_ids, centroids)

    # Investigate requested pairs explicitly (read-only diagnostics, never forced merges!)
    by_track_num: dict[int, list[str]] = defaultdict(list)
    for t in tracklets:
        by_track_num[int(t["track_id"])].append(str(t["tracklet_id"]))

    investigated_reports: list[dict[str, Any]] = []
    for num_a, num_b, label in investigated_pairs:
        cands_a = sorted(by_track_num.get(num_a, []))
        cands_b = sorted(by_track_num.get(num_b, []))
        if not cands_a or not cands_b:
            investigated_reports.append(
                {
                    "label": label,
                    "track_id_a": num_a,
                    "track_id_b": num_b,
                    "decision": "missing_tracklet",
                    "found_a": cands_a,
                    "found_b": cands_b,
                }
            )
            continue
        ev = _evaluate_pair_evidence(
            cands_a[0],
            cands_b[0],
            tracklet_map,
            team_map,
            jersey_map,
            contamination_map,
            pair_rel_map,
            crop_embs,
            cfg,
        )
        investigated_reports.append({"label": label, **ev})

    # Choose assignment mode: verified roster vs provisional template equivalence groups
    use_verified_roster = bool(roster is not None and not roster.is_template and roster.players)
    if use_verified_roster and roster is not None:
        assignments, _ = _assign_with_verified_roster(
            tracklets, team_map, jersey_map, contamination_map, roster, cfg
        )
        identity_scope = "verified_roster"
        merged_pairs_count = 0
        ambiguous_pairs_count = sum(1 for a in assignments if a["status"] == "ambiguous")
    else:
        identity_scope = "provisional_unverified_roster"
        # Evaluate all same-team non-overlapping candidate pairs
        candidate_edges: list[dict[str, Any]] = []
        ambiguous_for_trk: dict[str, list[dict[str, Any]]] = defaultdict(list)
        rejected_for_trk: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for team in sorted(VALID_TEAMS):
            tids = sorted(team_tracklet_ids.get(team, []))
            for i in range(len(tids)):
                for j in range(i + 1, len(tids)):
                    ev = _evaluate_pair_evidence(
                        tids[i],
                        tids[j],
                        tracklet_map,
                        team_map,
                        jersey_map,
                        contamination_map,
                        pair_rel_map,
                        crop_embs,
                        cfg,
                    )
                    if ev["decision"] == "safe_merge":
                        candidate_edges.append(ev)
                    elif ev["decision"] == "ambiguous_review":
                        ambiguous_for_trk[tids[i]].append(ev)
                        ambiguous_for_trk[tids[j]].append(ev)
                    elif ev["decision"] == "blocked" and (
                        "jersey_number_conflict" in ev["blocking_reasons"]
                        or "contamination_or_quality_risk" in ev["blocking_reasons"]
                    ):
                        rejected_for_trk[tids[i]].append(
                            {"partner": tids[j], "reasons": ev["blocking_reasons"]}
                        )
                        rejected_for_trk[tids[j]].append(
                            {"partner": tids[i], "reasons": ev["blocking_reasons"]}
                        )

        # Greedy highest-confidence merging respecting temporal & jersey group exclusivity
        candidate_edges.sort(key=lambda e: (e["confidence"], e["appearance_relative"].get("centroid_sim", 0.0)), reverse=True)
        group_of: dict[str, str] = {}
        groups: dict[str, list[str]] = {}
        group_counter: dict[str, int] = defaultdict(int)
        group_evidence: dict[str, list[dict[str, Any]]] = defaultdict(list)
        merged_pairs_count = 0

        for ev in candidate_edges:
            tid_a, tid_b = ev["tracklet_a"], ev["tracklet_b"]
            team = ev["team_a"]
            g_a = group_of.get(tid_a)
            g_b = group_of.get(tid_b)

            if g_a is None and g_b is None:
                group_counter[team] += 1
                new_gid = f"prov_{team}_{group_counter[team]:03d}"
                groups[new_gid] = [tid_a, tid_b]
                group_of[tid_a] = new_gid
                group_of[tid_b] = new_gid
                group_evidence[new_gid].append(ev)
                merged_pairs_count += 1
            elif g_a is not None and g_b is None:
                ok, why = _group_can_accept(groups[g_a], tid_b, tracklet_map, jersey_map, cfg.min_temporal_gap_frames)
                if ok:
                    groups[g_a].append(tid_b)
                    group_of[tid_b] = g_a
                    group_evidence[g_a].append(ev)
                    merged_pairs_count += 1
                else:
                    rejected_for_trk[tid_b].append({"partner": g_a, "reasons": [why]})
            elif g_b is not None and g_a is None:
                ok, why = _group_can_accept(groups[g_b], tid_a, tracklet_map, jersey_map, cfg.min_temporal_gap_frames)
                if ok:
                    groups[g_b].append(tid_a)
                    group_of[tid_a] = g_b
                    group_evidence[g_b].append(ev)
                    merged_pairs_count += 1
                else:
                    rejected_for_trk[tid_a].append({"partner": g_b, "reasons": [why]})
            elif g_a != g_b:
                # Merge two existing provisional groups only if ALL pairs stay conflict-free
                can_merge = True
                for m_a in groups[g_a]:
                    ok, _ = _group_can_accept(groups[g_b], m_a, tracklet_map, jersey_map, cfg.min_temporal_gap_frames)
                    if not ok:
                        can_merge = False
                        break
                if can_merge:
                    groups[g_a].extend(groups[g_b])
                    for m_b in groups[g_b]:
                        group_of[m_b] = g_a
                    group_evidence[g_a].extend(group_evidence[g_b])
                    group_evidence[g_a].append(ev)
                    del groups[g_b]
                    merged_pairs_count += 1

        assignments = []
        ambiguous_pairs_count = sum(len(v) for v in ambiguous_for_trk.values()) // 2
        for t in sorted(tracklets, key=lambda r: str(r["tracklet_id"])):
            tid = str(t["tracklet_id"])
            t_info = team_map.get(tid, {})
            j_info = jersey_map.get(tid, {})
            contam = contamination_map.get(tid, [])
            gid = group_of.get(tid)
            amb_list = ambiguous_for_trk.get(tid, [])
            rej_list = rejected_for_trk.get(tid, [])

            if gid is not None:
                status = "matched"
                best_ev = max(group_evidence[gid], key=lambda e: e["confidence"])
                conf = float(best_ev["confidence"])
                reason = best_ev["rationale"]
                ev_payload = {
                    "group_members": sorted(groups[gid]),
                    "team_confidence": t_info.get("confidence", 0.0),
                    "jersey_status": j_info.get("status"),
                    "jersey_number": j_info.get("consensus_number"),
                    "within_team_stats": per_trk_rel_stats.get(tid, {}),
                    "contamination_flags": contam,
                }
            elif amb_list or j_info.get("status") == "ambiguous":
                status = "ambiguous"
                conf = round(max((e["confidence"] for e in amb_list), default=0.35), 4)
                reason = (
                    "ambiguous_jersey_reads"
                    if j_info.get("status") == "ambiguous"
                    else "ambiguous_appearance_candidates_require_review"
                )
                ev_payload = {
                    "team_confidence": t_info.get("confidence", 0.0),
                    "jersey_status": j_info.get("status"),
                    "jersey_conflicting": j_info.get("conflicting_numbers", []),
                    "ambiguous_partners": [
                        {
                            "partner": e["tracklet_b"] if e["tracklet_a"] == tid else e["tracklet_a"],
                            "centroid_sim": e["appearance_relative"].get("centroid_sim"),
                            "rationale": e["rationale"],
                        }
                        for e in amb_list[:5]
                    ],
                    "contamination_flags": contam,
                }
            else:
                status = "unresolved"
                conf = 0.0
                reason = (
                    f"blocked_contamination:{','.join(contam)}"
                    if contam
                    else "unmatched_insufficient_evidence"
                )
                ev_payload = {
                    "team_confidence": t_info.get("confidence", 0.0),
                    "jersey_status": j_info.get("status"),
                    "jersey_number": j_info.get("consensus_number"),
                    "within_team_stats": per_trk_rel_stats.get(tid, {}),
                    "contamination_flags": contam,
                }

            assignments.append(
                {
                    "tracklet_id": tid,
                    "scene_segment_id": int(t.get("scene_segment_id", 0)),
                    "track_id": int(t["track_id"]),
                    "team_label": str(t_info.get("team_label", "unknown")),
                    "frames": [int(t["start_frame"]), int(t["end_frame"])],
                    "timestamps_sec": [round(float(t.get("start_sec", 0.0)), 4), round(float(t.get("end_sec", 0.0)), 4)],
                    "global_player_id": gid,
                    "identity_scope": identity_scope,
                    "status": status,
                    "confidence": conf,
                    "decision_reason": reason,
                    "evidence": ev_payload,
                    "rejected_alternatives": rej_list[:8],
                    "requires_human_review": status != "matched" or bool(amb_list),
                }
            )

    # Hard post-assignment invariant check
    exclusivity_check = verify_no_simultaneous_duplicates(
        assignments, tracklet_map, min_gap_frames=cfg.min_temporal_gap_frames
    )

    # Build prioritized review queue (ambiguous & jersey-flagged first, then contamination/unresolved)
    def _review_priority(item: dict[str, Any]) -> tuple[int, float, str]:
        if item["status"] == "ambiguous":
            return (0, -float(item["confidence"]), item["tracklet_id"])
        if item.get("evidence", {}).get("jersey_status") == "resolved":
            return (1, -float(item["confidence"]), item["tracklet_id"])
        if item.get("evidence", {}).get("contamination_flags"):
            return (2, 0.0, item["tracklet_id"])
        return (3, 0.0, item["tracklet_id"])

    review_queue = [
        {
            "tracklet_id": a["tracklet_id"],
            "team_label": a["team_label"],
            "status": a["status"],
            "current_global_player_id": a["global_player_id"],
            "confidence": a["confidence"],
            "reason": a["decision_reason"],
            "evidence": a["evidence"],
        }
        for a in sorted(assignments, key=_review_priority)
        if a.get("requires_human_review")
    ][: cfg.review_queue_limit]

    status_counts = Counter(a["status"] for a in assignments)
    unique_global_ids = sorted({a["global_player_id"] for a in assignments if a["global_player_id"]})

    summary = {
        "phase": "M4.6",
        "neutral_guard_mode": cfg.neutral_guard_mode,
        "identity_scope": identity_scope,
        "core_isolation_note": (
            "General global identity matcher uses only team, temporal exclusivity, substitution timeline, "
            "jersey OCR, relative OSNet appearance, and contamination guards. Floating name-label "
            "annotations are NOT used in core matching."
        ),
        "counts": {
            "tracklets_total": len(assignments),
            "matched_tracklets": int(status_counts.get("matched", 0)),
            "ambiguous_tracklets": int(status_counts.get("ambiguous", 0)),
            "unresolved_tracklets": int(status_counts.get("unresolved", 0)),
            "unique_global_player_ids": len(unique_global_ids),
            "merged_pairs": merged_pairs_count,
            "ambiguous_pairs": ambiguous_pairs_count,
            "review_queue_size": len(review_queue),
        },
        "temporal_exclusivity_check": exclusivity_check,
        "investigated_pairs": investigated_reports,
        "output_paths": {
            "global_identities_jsonl": str(Path(output_dir) / "global_identities.jsonl"),
            "identity_audit_log_jsonl": str(Path(output_dir) / "identity_audit_log.jsonl"),
            "review_queue_jsonl": str(Path(output_dir) / "review_queue.jsonl"),
            "identity_summary_json": str(Path(output_dir) / "identity_summary.json"),
        },
    }

    store = LocalFileIdentityStore(output_dir)
    store.write_initial_run(assignments=assignments, review_queue=review_queue, summary=summary)

    logger.info(
        "M4.6 global matching complete | scope=%s | total=%d | matched=%d | ambiguous=%d | unresolved=%d | violations=%d",
        identity_scope,
        len(assignments),
        summary["counts"]["matched_tracklets"],
        summary["counts"]["ambiguous_tracklets"],
        summary["counts"]["unresolved_tracklets"],
        exclusivity_check["violation_count"],
    )
    return summary
