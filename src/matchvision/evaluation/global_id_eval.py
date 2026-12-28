"""Phase M4.7: Global identity evaluation metrics, strict GT validation, and report writers.

Design guarantees:
  - Strictly read-only over all M2, M3, and M4.1-M4.6 inputs.
  - Zero automatic promotion of assisted/unverified labels to human_verified GT.
  - Unresolved and ambiguous tracklets are NEVER counted as false merges (FP).
  - False-negative (FN) positive pairs are partitioned into mutually exclusive
    categories with explicit precedence:
        1. fn_unresolved          (at least one tracklet is unresolved)
        2. fn_ambiguous           (neither is unresolved; at least one is ambiguous)
        3. fn_split_different_id  (both are matched but hold different global IDs)
  - Overlapping human_verified tracklets sharing the same gt_player_id are flagged
    as validation WARNINGS requiring human review (not silently ignored).
  - Roster-to-GT assignment precision uses explicit ID mappings ONLY — never
    player-name string matching.
  - Frame-level and tracklet-level IDF1 are computed independently with explicit
    frame-index timeline consistency checks.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)

VALID_GT_STATUSES = frozenset({"human_verified", "ambiguous", "unverified_assisted", "unverified"})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: str | Path | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def _linear_sum_assignment_max(weight_matrix: np.ndarray) -> float:
    """Zero-dependency maximum-weight bipartite matching (exact Hungarian / Kuhn-Munkres).

    Handles rectangular matrices (n_rows, n_cols) cleanly and returns the optimal total weight.
    """
    if weight_matrix.size == 0:
        return 0.0
    mat = np.asarray(weight_matrix, dtype=np.float64)
    n_rows, n_cols = mat.shape
    transposed = False
    if n_rows > n_cols:
        mat = mat.T
        n_rows, n_cols = mat.shape
        transposed = True
    _ = transposed  # total optimal sum is symmetric

    # Convert max-weight to min-cost non-negative matrix
    cost = np.max(mat) - mat
    # Standard 1-indexed potentials Hungarian algorithm (O(n_rows^2 * n_cols))
    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(0, n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    total = 0.0
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            total += float(mat[int(p[j]) - 1, j - 1])
    return total


def validate_eval_gt(
    gt_payload: dict[str, Any],
    tracklet_map: dict[str, dict[str, Any]],
    expected_frame_index_space: str | None = None,
    strict_gt: bool = True,
) -> dict[str, Any]:
    """Validate evaluation ground-truth JSON strictly before computing formal metrics.

    Hard errors block formal evaluation. Overlapping human_verified tracklets sharing the
    same gt_player_id are flagged as WARNINGS requiring human review (not auto-rejected as
    guaranteed errors, because duplicate detections/replays/annotations can all cause them).
    """
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    gt_frame_space = gt_payload.get("frame_index_space")
    if expected_frame_index_space and gt_frame_space and gt_frame_space != expected_frame_index_space:
        errors.append(
            {
                "type": "frame_index_space_mismatch",
                "gt_frame_index_space": gt_frame_space,
                "expected_frame_index_space": expected_frame_index_space,
                "detail": "GT and prediction/tracklet frame indices must share the same normalized timeline.",
            }
        )

    entries = gt_payload.get("annotations", [])
    if not isinstance(entries, list):
        errors.append({"type": "invalid_schema", "detail": "'annotations' must be a list."})
        return {
            "valid": False,
            "ready_for_formal_eval": False,
            "errors": errors,
            "warnings": warnings,
            "verified_annotations": [],
            "excluded_by_status": {},
        }

    seen_tids: dict[str, list[dict[str, Any]]] = defaultdict(list)
    excluded_by_status: Counter[str] = Counter()
    verified_annotations: list[dict[str, Any]] = []
    team_by_gt_player: dict[str, set[str]] = defaultdict(set)

    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append({"type": "invalid_entry", "index": idx, "detail": "Annotation entry must be a dict."})
            continue
        tid = str(entry.get("tracklet_id", "")).strip()
        if not tid:
            errors.append({"type": "missing_tracklet_id", "index": idx, "detail": "Empty tracklet_id."})
            continue
        seen_tids[tid].append(entry)

        status = str(entry.get("verification_status", "unverified")).strip()
        if status not in VALID_GT_STATUSES:
            errors.append(
                {
                    "type": "invalid_verification_status",
                    "tracklet_id": tid,
                    "status": status,
                }
            )
            continue

        if status != "human_verified":
            excluded_by_status[status] += 1
            if strict_gt and entry.get("include_in_formal_eval") is True:
                errors.append(
                    {
                        "type": "unverified_flagged_for_formal_eval",
                        "tracklet_id": tid,
                        "status": status,
                        "detail": "Only human_verified annotations may enter formal evaluation.",
                    }
                )
            continue

        gt_pid = entry.get("gt_player_id")
        if not gt_pid or not str(gt_pid).strip():
            errors.append(
                {
                    "type": "missing_gt_player_id",
                    "tracklet_id": tid,
                    "detail": "human_verified annotation must carry a non-empty gt_player_id.",
                }
            )
            continue
        gt_pid_str = str(gt_pid).strip()

        team = entry.get("team_label")
        if team:
            team_by_gt_player[gt_pid_str].add(str(team).strip())

        if tid not in tracklet_map:
            warnings.append(
                {
                    "type": "tracklet_not_in_tracklets_file",
                    "tracklet_id": tid,
                    "detail": "Verified GT tracklet ID not found in tracklets.jsonl.",
                }
            )

        # Frame-index consistency check when annotation embeds start_frame/end_frame
        if tid in tracklet_map:
            t_ref = tracklet_map[tid]
            if "start_frame" in entry and int(entry["start_frame"]) != int(t_ref["start_frame"]):
                errors.append(
                    {
                        "type": "frame_index_mismatch",
                        "tracklet_id": tid,
                        "gt_start_frame": int(entry["start_frame"]),
                        "tracklet_start_frame": int(t_ref["start_frame"]),
                    }
                )
            if "end_frame" in entry and int(entry["end_frame"]) != int(t_ref["end_frame"]):
                errors.append(
                    {
                        "type": "frame_index_mismatch",
                        "tracklet_id": tid,
                        "gt_end_frame": int(entry["end_frame"]),
                        "tracklet_end_frame": int(t_ref["end_frame"]),
                    }
                )

        verified_annotations.append({**entry, "tracklet_id": tid, "gt_player_id": gt_pid_str})

    # Duplicate tracklet references
    for tid, dupes in sorted(seen_tids.items()):
        if len(dupes) > 1:
            errors.append(
                {
                    "type": "duplicate_tracklet_reference",
                    "tracklet_id": tid,
                    "count": len(dupes),
                    "detail": "Each tracklet_id may appear at most once in an evaluation GT file.",
                }
            )

    # Conflicting team labels for the same gt_player_id
    for gt_pid_str, teams in sorted(team_by_gt_player.items()):
        if len(teams) > 1:
            errors.append(
                {
                    "type": "conflicting_team_label",
                    "gt_player_id": gt_pid_str,
                    "teams": sorted(teams),
                    "detail": "A single gt_player_id cannot belong to multiple teams in one match.",
                }
            )

    # Overlapping simultaneous appearances for the same gt_player_id -> WARNING requiring review
    by_gt_player: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ann in verified_annotations:
        if ann["tracklet_id"] in tracklet_map:
            by_gt_player[ann["gt_player_id"]].append(ann)

    for gt_pid_str, anns in sorted(by_gt_player.items()):
        for i in range(len(anns)):
            for j in range(i + 1, len(anns)):
                tid_a, tid_b = anns[i]["tracklet_id"], anns[j]["tracklet_id"]
                t_a, t_b = tracklet_map[tid_a], tracklet_map[tid_b]
                sa, ea = int(t_a["start_frame"]), int(t_a["end_frame"])
                sb, eb = int(t_b["start_frame"]), int(t_b["end_frame"])
                if max(sa, sb) <= min(ea, eb):
                    warnings.append(
                        {
                            "type": "overlapping_same_gt_player",
                            "gt_player_id": gt_pid_str,
                            "tracklet_a": tid_a,
                            "tracklet_b": tid_b,
                            "frames_a": [sa, ea],
                            "frames_b": [sb, eb],
                            "requires_human_resolution": True,
                            "detail": (
                                "Two verified tracklets for the same gt_player_id overlap in time. "
                                "Could be duplicate detection, replay transition, or annotation mistake — "
                                "resolve before formal evaluation."
                            ),
                        }
                    )

    has_unresolved_overlap = any(w["type"] == "overlapping_same_gt_player" for w in warnings)
    valid = len(errors) == 0
    ready = valid and not (strict_gt and has_unresolved_overlap)

    return {
        "valid": valid,
        "ready_for_formal_eval": ready,
        "errors": errors,
        "warnings": warnings,
        "verified_count": len(verified_annotations),
        "excluded_by_status": dict(excluded_by_status),
        "verified_annotations": verified_annotations,
    }


def _compute_idf1(
    verified_rows: Sequence[dict[str, Any]],
    pred_map: dict[str, dict[str, Any]],
    tracklet_map: dict[str, dict[str, Any]],
    mode: str,  # "frame" | "tracklet"
) -> dict[str, Any]:
    """Compute independent frame-level or tracklet-level IDF1 via optimal 1-to-1 matching."""
    if not verified_rows:
        return {
            "idf1": None,
            "idf1_all_gt_denom": None,
            "idtp": 0,
            "gt_total": 0,
            "pred_matched_total": 0,
            "note": "N/A — empty_evaluation_set",
        }

    def _weight(tid: str) -> int:
        if mode == "tracklet":
            return 1
        t = tracklet_map.get(tid, {})
        if "active_frame_count" in t:
            return max(1, int(t["active_frame_count"]))
        if "start_frame" in t and "end_frame" in t:
            return max(1, int(t["end_frame"]) - int(t["start_frame"]) + 1)
        return 1

    gt_ids = sorted({str(r["gt_player_id"]) for r in verified_rows})
    matched_pred_ids = sorted(
        {
            str(pred_map[r["tracklet_id"]]["global_player_id"])
            for r in verified_rows
            if r["tracklet_id"] in pred_map
            and pred_map[r["tracklet_id"]].get("status") == "matched"
            and pred_map[r["tracklet_id"]].get("global_player_id")
        }
    )

    gt_total = sum(_weight(r["tracklet_id"]) for r in verified_rows)
    pred_matched_total = sum(
        _weight(r["tracklet_id"])
        for r in verified_rows
        if r["tracklet_id"] in pred_map
        and pred_map[r["tracklet_id"]].get("status") == "matched"
        and pred_map[r["tracklet_id"]].get("global_player_id")
    )

    if not matched_pred_ids or pred_matched_total == 0:
        return {
            "idf1": 0.0,
            "idf1_all_gt_denom": 0.0,
            "idtp": 0,
            "gt_total": gt_total,
            "pred_matched_total": 0,
            "note": "zero_automatic_assignments",
        }

    g_idx = {g: i for i, g in enumerate(gt_ids)}
    p_idx = {p: j for j, p in enumerate(matched_pred_ids)}
    matrix = np.zeros((len(gt_ids), len(matched_pred_ids)), dtype=np.float64)

    for r in verified_rows:
        tid = r["tracklet_id"]
        pred = pred_map.get(tid)
        if not pred or pred.get("status") != "matched" or not pred.get("global_player_id"):
            continue
        matrix[g_idx[str(r["gt_player_id"])], p_idx[str(pred["global_player_id"])]] += _weight(tid)

    idtp = int(round(_linear_sum_assignment_max(matrix)))
    denom = gt_total + pred_matched_total
    idf1 = round((2.0 * idtp) / denom, 4) if denom > 0 else 0.0
    idf1_all_gt = round(idtp / gt_total, 4) if gt_total > 0 else 0.0
    return {
        "idf1": idf1,
        "idf1_all_gt_denom": idf1_all_gt,
        "idtp": idtp,
        "gt_total": gt_total,
        "pred_matched_total": pred_matched_total,
        "note": "ok",
    }


def _classify_fn_category(status_a: str, status_b: str) -> str:
    """Mutually exclusive FN category with explicit precedence:
    1. fn_unresolved          (at least one tracklet is unresolved)
    2. fn_ambiguous           (neither is unresolved; at least one is ambiguous)
    3. fn_split_different_id  (both are matched, holding different global IDs)
    """
    statuses = {status_a, status_b}
    if "unresolved" in statuses or ("matched" not in statuses and "ambiguous" not in statuses):
        return "fn_unresolved"
    if "ambiguous" in statuses:
        return "fn_ambiguous"
    return "fn_split_different_id"


def _build_review_queue_pair_set(review_queue: Sequence[dict[str, Any]]) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for row in review_queue:
        tid = str(row.get("tracklet_id", ""))
        for partner in row.get("evidence", {}).get("ambiguous_partners", []):
            other = str(partner.get("partner", ""))
            if tid and other:
                pairs.add((min(tid, other), max(tid, other)))
    return pairs


def evaluate_global_identities(
    predictions_jsonl: str | Path,
    tracklets_jsonl: str | Path,
    gt_json: str | Path,
    domain: str,
    output_dir: str | Path | None = None,
    review_queue_jsonl: str | Path | None = None,
    roster_json: str | Path | None = None,
    expected_frame_index_space: str | None = None,
    strict_gt: bool = True,
    raise_on_invalid_gt: bool = False,
) -> dict[str, Any]:
    """Run formal M4.7 global identity evaluation (strictly read-only over inputs)."""
    pred_path = Path(predictions_jsonl)
    trk_path = Path(tracklets_jsonl)
    gt_path = Path(gt_json)

    for p in (pred_path, trk_path, gt_path):
        if not p.exists():
            raise FileNotFoundError(f"Required M4.7 input not found: {p}")

    pred_rows = _read_jsonl(pred_path)
    pred_map = {str(r["tracklet_id"]): r for r in pred_rows}
    tracklet_map = {str(t["tracklet_id"]): t for t in _read_jsonl(trk_path)}
    gt_payload = json.loads(gt_path.read_text(encoding="utf-8"))
    review_rows = _read_jsonl(Path(review_queue_jsonl)) if review_queue_jsonl and Path(review_queue_jsonl).exists() else []
    review_pairs = _build_review_queue_pair_set(review_rows)

    validation = validate_eval_gt(
        gt_payload,
        tracklet_map,
        expected_frame_index_space=expected_frame_index_space,
        strict_gt=strict_gt,
    )
    if raise_on_invalid_gt and not validation["ready_for_formal_eval"]:
        raise ValueError(
            f"Evaluation GT failed strict validation: errors={len(validation['errors'])}, "
            f"warnings={len(validation['warnings'])}"
        )

    verified: list[dict[str, Any]] = validation["verified_annotations"]
    n_verified = len(verified)
    verified_players = sorted({r["gt_player_id"] for r in verified})
    gt_to_roster: dict[str, str] = dict(gt_payload.get("gt_to_roster_player_id", {}))

    # Determine identity scope from predictions
    scopes = {str(pred_map.get(r["tracklet_id"], {}).get("identity_scope", "unknown")) for r in verified}
    is_roster_mode = scopes == {"verified_roster"}

    # Tracklet-level coverage & status breakdown
    status_counts: Counter[str] = Counter()
    matched_verified = 0
    matched_players: set[str] = set()
    correct_roster_assignments = 0
    unmapped_roster_assignments = 0

    for r in verified:
        tid = r["tracklet_id"]
        pred = pred_map.get(tid, {})
        st = str(pred.get("status", "unresolved"))
        status_counts[st] += 1
        if st == "matched" and pred.get("global_player_id"):
            matched_verified += 1
            matched_players.add(r["gt_player_id"])
            if is_roster_mode:
                # Explicit ID mapping ONLY — never compare player names!
                expected_id = (
                    r.get("expected_global_player_id")
                    or r.get("roster_player_id")
                    or gt_to_roster.get(r["gt_player_id"])
                )
                if not expected_id:
                    unmapped_roster_assignments += 1
                elif str(pred["global_player_id"]) == str(expected_id):
                    correct_roster_assignments += 1

    # Pairwise metrics + mutually exclusive FN breakdown + camera-cut recovery
    tp = fp = fn = tn = 0
    fn_breakdown = {"fn_unresolved": 0, "fn_ambiguous": 0, "fn_split_different_id": 0}
    positive_pairs = negative_pairs = predicted_merge_pairs = 0
    review_surfaced_pos_pairs = 0
    cam_cut = {
        "eligible_gt_pairs": 0,
        "recovered_pairs": 0,
        "false_merges_cross_segment": 0,
        "unresolved_pairs": 0,
        "recovery_rate": None,
        "note": None,
    }

    for i in range(n_verified):
        ra = verified[i]
        tid_a = ra["tracklet_id"]
        pa = pred_map.get(tid_a, {})
        st_a = str(pa.get("status", "unresolved"))
        gid_a = pa.get("global_player_id")
        seg_a = int(tracklet_map.get(tid_a, {}).get("scene_segment_id", pa.get("scene_segment_id", 0)))

        for j in range(i + 1, n_verified):
            rb = verified[j]
            tid_b = rb["tracklet_id"]
            pb = pred_map.get(tid_b, {})
            st_b = str(pb.get("status", "unresolved"))
            gid_b = pb.get("global_player_id")
            seg_b = int(tracklet_map.get(tid_b, {}).get("scene_segment_id", pb.get("scene_segment_id", 0)))

            is_same_gt = ra["gt_player_id"] == rb["gt_player_id"]
            is_pred_merge = (
                st_a == "matched" and st_b == "matched" and gid_a is not None and gid_b is not None and gid_a == gid_b
            )
            cross_seg = seg_a != seg_b

            if is_same_gt:
                positive_pairs += 1
                if cross_seg:
                    cam_cut["eligible_gt_pairs"] += 1
                if (min(tid_a, tid_b), max(tid_a, tid_b)) in review_pairs:
                    review_surfaced_pos_pairs += 1
            else:
                negative_pairs += 1

            if is_pred_merge:
                predicted_merge_pairs += 1
                if is_same_gt:
                    tp += 1
                    if cross_seg:
                        cam_cut["recovered_pairs"] += 1
                else:
                    fp += 1
                    if cross_seg:
                        cam_cut["false_merges_cross_segment"] += 1
            else:
                if is_same_gt:
                    fn += 1
                    fn_cat = _classify_fn_category(st_a, st_b)
                    fn_breakdown[fn_cat] += 1
                    if cross_seg:
                        cam_cut["unresolved_pairs"] += 1
                else:
                    tn += 1

    if cam_cut["eligible_gt_pairs"] > 0:
        cam_cut["recovery_rate"] = round(cam_cut["recovered_pairs"] / cam_cut["eligible_gt_pairs"], 4)
        cam_cut["note"] = "ok"
    else:
        cam_cut["recovery_rate"] = None
        cam_cut["note"] = "N/A — no eligible cross-segment GT pairs"

    # Safe zero-denominator pairwise metrics
    if n_verified == 0:
        pair_precision = pair_recall = pair_f1 = None
        precision_note = "N/A — empty_evaluation_set"
        assignment_precision = None
        assignment_precision_note = "N/A — empty_evaluation_set"
        identity_coverage = unresolved_rate = ambiguous_rate = None
        fm_rate_merges = fm_rate_neg = None
        player_recall = review_queue_recall = None
    else:
        if predicted_merge_pairs > 0:
            pair_precision = round(tp / predicted_merge_pairs, 4)
            fm_rate_merges = round(fp / predicted_merge_pairs, 4)
            precision_note = "ok"
        else:
            pair_precision = None
            fm_rate_merges = None
            precision_note = "N/A — zero automatic merges"

        pair_recall = round(tp / positive_pairs, 4) if positive_pairs > 0 else None
        if pair_precision is not None and pair_recall is not None and (pair_precision + pair_recall) > 0:
            pair_f1 = round((2.0 * pair_precision * pair_recall) / (pair_precision + pair_recall), 4)
        else:
            pair_f1 = None

        fm_rate_neg = round(fp / negative_pairs, 4) if negative_pairs > 0 else None
        identity_coverage = round(matched_verified / n_verified, 4)
        unresolved_rate = round(status_counts.get("unresolved", 0) / n_verified, 4)
        ambiguous_rate = round(status_counts.get("ambiguous", 0) / n_verified, 4)
        player_recall = round(len(matched_players) / len(verified_players), 4) if verified_players else None
        review_queue_recall = round(review_surfaced_pos_pairs / positive_pairs, 4) if positive_pairs > 0 else None

        if is_roster_mode:
            denom_assign = matched_verified - unmapped_roster_assignments
            if denom_assign > 0:
                assignment_precision = round(correct_roster_assignments / denom_assign, 4)
                assignment_precision_note = "explicit_id_mapping_only"
            else:
                assignment_precision = None
                assignment_precision_note = "N/A — zero mapped roster assignments"
        else:
            assignment_precision = None
            assignment_precision_note = "not_applicable_provisional_roster"

    # Independent frame-level & tracklet-level IDF1
    idf1_frame = _compute_idf1(verified, pred_map, tracklet_map, mode="frame")
    idf1_tracklet = _compute_idf1(verified, pred_map, tracklet_map, mode="tracklet")

    report = {
        "phase": "M4.7",
        "domain": domain,
        "generated_at_utc": _utc_now_iso(),
        "evaluation_maturity": "initial_engineering_evaluation",
        "statistically_reliable_generalization_claim": False,
        "real_world_accuracy_claim_from_efootball": False,
        "frame_index_space": gt_payload.get("frame_index_space", expected_frame_index_space or "unspecified"),
        "source_timestamps_preserved": True,
        "inputs": {
            "predictions_jsonl": str(pred_path),
            "predictions_sha256": _sha256_file(pred_path),
            "tracklets_jsonl": str(trk_path),
            "tracklets_sha256": _sha256_file(trk_path),
            "gt_json": str(gt_path),
            "gt_sha256": _sha256_file(gt_path),
            "roster_json": str(roster_json) if roster_json else None,
            "roster_sha256": _sha256_file(roster_json),
        },
        "gt_validation": {
            "valid": validation["valid"],
            "ready_for_formal_eval": validation["ready_for_formal_eval"],
            "error_count": len(validation["errors"]),
            "warning_count": len(validation["warnings"]),
            "errors": validation["errors"],
            "warnings": validation["warnings"],
            "excluded_by_status": validation["excluded_by_status"],
        },
        "sample_counts": {
            "n_verified_tracklets": n_verified,
            "n_verified_players": len(verified_players),
            "n_positive_pairs": positive_pairs,
            "n_negative_pairs": negative_pairs,
            "n_predicted_merge_pairs": predicted_merge_pairs,
            "n_eligible_camera_cut_pairs": cam_cut["eligible_gt_pairs"],
        },
        "pairwise_metrics": {
            "tp": tp,
            "fp_false_merge_pairs": fp,
            "fn_total": fn,
            "fn_breakdown": fn_breakdown,
            "fn_precedence_rule": "fn_unresolved > fn_ambiguous > fn_split_different_id",
            "tn": tn,
            "precision": pair_precision,
            "precision_note": precision_note,
            "recall": pair_recall,
            "f1": pair_f1,
        },
        "separate_identity_metrics": {
            "assignment_precision": assignment_precision,
            "assignment_precision_note": assignment_precision_note,
            "unmapped_roster_assignments": unmapped_roster_assignments,
            "identity_recall_pairwise": pair_recall,
            "identity_recall_player_level": player_recall,
            "identity_coverage": identity_coverage,
            "false_merge_count": fp,
            "false_merge_rate_of_merges": fm_rate_merges,
            "false_merge_rate_of_neg_pairs": fm_rate_neg,
            "unresolved_rate": unresolved_rate,
            "ambiguous_rate": ambiguous_rate,
            "unresolved_counted_as_false_merge": False,
        },
        "idf1_frame_level": idf1_frame,
        "idf1_tracklet_level": idf1_tracklet,
        "camera_cut_recovery": cam_cut,
        "review_queue_diagnostic": {
            "surfaced_positive_pairs": review_surfaced_pos_pairs,
            "review_queue_recall": review_queue_recall,
            "note": "Diagnostic only; NOT counted as automatic recall or automatic matching.",
        },
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out / "evaluation_summary.md").write_text(render_evaluation_markdown(report), encoding="utf-8")

    return report


def render_evaluation_markdown(report: dict[str, Any]) -> str:
    sc = report["sample_counts"]
    pm = report["pairwise_metrics"]
    sm = report["separate_identity_metrics"]
    cc = report["camera_cut_recovery"]
    lines = [
        f"# M4.7 Global Identity Evaluation — `{report['domain']}`",
        "",
        "> **Scope notice:** `initial_engineering_evaluation` — small single-clip validation is **not** a statistically reliable generalization claim. `real_world_accuracy_claim_from_efootball: false`.",
        "",
        "## Sample Counts & GT Validation",
        f"- Verified tracklets: **{sc['n_verified_tracklets']}** | Verified players: **{sc['n_verified_players']}**",
        f"- Positive GT pairs: **{sc['n_positive_pairs']}** | Negative GT pairs: **{sc['n_negative_pairs']}** | Predicted merges: **{sc['n_predicted_merge_pairs']}**",
        f"- GT ready for formal eval: **{report['gt_validation']['ready_for_formal_eval']}** (errors: {report['gt_validation']['error_count']}, warnings: {report['gt_validation']['warning_count']})",
        f"- Excluded by status: `{report['gt_validation']['excluded_by_status']}`",
        "",
        "## Metrics (Unresolved/Ambiguous Never Counted as False Merges)",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Pairwise Precision | `{pm['precision']}` ({pm['precision_note']}) |",
        f"| Pairwise Recall | `{pm['recall']}` |",
        f"| Pairwise F1 | `{pm['f1']}` |",
        f"| Assignment Precision (explicit ID map) | `{sm['assignment_precision']}` ({sm['assignment_precision_note']}) |",
        f"| Identity Coverage | `{sm['identity_coverage']}` |",
        f"| False Merges (FP pairs) | `{sm['false_merge_count']}` (rate of merges: `{sm['false_merge_rate_of_merges']}`) |",
        f"| Unresolved Rate | `{sm['unresolved_rate']}` |",
        f"| Ambiguous Rate | `{sm['ambiguous_rate']}` |",
        f"| Frame-level IDF1 | `{report['idf1_frame_level']['idf1']}` ({report['idf1_frame_level']['note']}) |",
        f"| Tracklet-level IDF1 | `{report['idf1_tracklet_level']['idf1']}` ({report['idf1_tracklet_level']['note']}) |",
        f"| Camera-Cut Recovery | `{cc['recovery_rate']}` (eligible: {cc['eligible_gt_pairs']}, recovered: {cc['recovered_pairs']}, FP: {cc['false_merges_cross_segment']}, unresolved: {cc['unresolved_pairs']}) |",
        f"| Review-Queue Recall *(diagnostic only)* | `{report['review_queue_diagnostic']['review_queue_recall']}` |",
        "",
        "## Mutually Exclusive FN Breakdown",
        f"- `fn_unresolved`: **{pm['fn_breakdown']['fn_unresolved']}**",
        f"- `fn_ambiguous`: **{pm['fn_breakdown']['fn_ambiguous']}**",
        f"- `fn_split_different_id`: **{pm['fn_breakdown']['fn_split_different_id']}**",
        "",
    ]
    return "\n".join(lines)


def write_domain_comparison_report(
    efootball_report: dict[str, Any],
    real_broadcast_report: dict[str, Any] | None,
    output_path: str | Path,
) -> Path:
    """Write separate side-by-side domain comparison markdown (never merges metrics)."""

    def _fmt(rep: dict[str, Any] | None, getter: Any) -> str:
        if rep is None:
            return "pending"
        return str(getter(rep))

    lines = [
        "# M4.7.3 Domain Comparison Report (Separate eFootball vs. Real Broadcast)",
        "",
        "> **Do not extrapolate real-world broadcast accuracy from eFootball results.** Metrics are reported independently with sample counts.",
        "",
        "| Metric | eFootball (`initial_engineering_evaluation`) | Real Broadcast (`potugal.mp4`) |",
        "| :--- | ---: | ---: |",
        f"| Verified Tracklets | `{_fmt(efootball_report, lambda r: r['sample_counts']['n_verified_tracklets'])}` | `{_fmt(real_broadcast_report, lambda r: r['sample_counts']['n_verified_tracklets'])}` |",
        f"| Pairwise Precision | `{_fmt(efootball_report, lambda r: r['pairwise_metrics']['precision'])}` | `{_fmt(real_broadcast_report, lambda r: r['pairwise_metrics']['precision'])}` |",
        f"| Pairwise Recall | `{_fmt(efootball_report, lambda r: r['pairwise_metrics']['recall'])}` | `{_fmt(real_broadcast_report, lambda r: r['pairwise_metrics']['recall'])}` |",
        f"| False Merges (FP) | `{_fmt(efootball_report, lambda r: r['pairwise_metrics']['fp_false_merge_pairs'])}` | `{_fmt(real_broadcast_report, lambda r: r['pairwise_metrics']['fp_false_merge_pairs'])}` |",
        f"| Unresolved Rate | `{_fmt(efootball_report, lambda r: r['separate_identity_metrics']['unresolved_rate'])}` | `{_fmt(real_broadcast_report, lambda r: r['separate_identity_metrics']['unresolved_rate'])}` |",
        f"| Ambiguous Rate | `{_fmt(efootball_report, lambda r: r['separate_identity_metrics']['ambiguous_rate'])}` | `{_fmt(real_broadcast_report, lambda r: r['separate_identity_metrics']['ambiguous_rate'])}` |",
        f"| Frame-level IDF1 | `{_fmt(efootball_report, lambda r: r['idf1_frame_level']['idf1'])}` | `{_fmt(real_broadcast_report, lambda r: r['idf1_frame_level']['idf1'])}` |",
        f"| Tracklet-level IDF1 | `{_fmt(efootball_report, lambda r: r['idf1_tracklet_level']['idf1'])}` | `{_fmt(real_broadcast_report, lambda r: r['idf1_tracklet_level']['idf1'])}` |",
        f"| Camera-Cut Recovery | `{_fmt(efootball_report, lambda r: r['camera_cut_recovery']['recovery_rate'])}` | `{_fmt(real_broadcast_report, lambda r: r['camera_cut_recovery']['recovery_rate'])}` |",
        "",
    ]
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
