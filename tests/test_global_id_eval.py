"""CPU-only unit tests for Phase M4.7 global identity evaluation & strict GT validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from matchvision.evaluation.global_id_eval import (
    evaluate_global_identities,
    validate_eval_gt,
    write_domain_comparison_report,
)


def _write_case(
    tmp_path: Path,
    tracklets: list[dict],
    predictions: list[dict],
    gt_payload: dict,
    review_queue: list[dict] | None = None,
) -> tuple[Path, Path, Path, Path | None]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    trk_p = tmp_path / "tracklets.jsonl"
    pred_p = tmp_path / "global_identities.jsonl"
    gt_p = tmp_path / "eval_gt.json"
    rq_p: Path | None = None

    trk_p.write_text("\n".join(json.dumps(r) for r in tracklets) + "\n", encoding="utf-8")
    pred_p.write_text("\n".join(json.dumps(r) for r in predictions) + "\n", encoding="utf-8")
    gt_p.write_text(json.dumps(gt_payload, indent=2), encoding="utf-8")
    if review_queue is not None:
        rq_p = tmp_path / "review_queue.jsonl"
        rq_p.write_text("\n".join(json.dumps(r) for r in review_queue) + "\n", encoding="utf-8")
    return trk_p, pred_p, gt_p, rq_p


def test_perfect_matching_and_explicit_roster_id_mapping(tmp_path: Path) -> None:
    tracklets = [
        {"tracklet_id": "t1", "scene_segment_id": 0, "start_frame": 0, "end_frame": 49, "active_frame_count": 50},
        {"tracklet_id": "t2", "scene_segment_id": 1, "start_frame": 60, "end_frame": 109, "active_frame_count": 50},
        {"tracklet_id": "t3", "scene_segment_id": 0, "start_frame": 0, "end_frame": 49, "active_frame_count": 50},
    ]
    preds = [
        {"tracklet_id": "t1", "status": "matched", "global_player_id": "gp_10", "identity_scope": "verified_roster"},
        {"tracklet_id": "t2", "status": "matched", "global_player_id": "gp_10", "identity_scope": "verified_roster"},
        {"tracklet_id": "t3", "status": "matched", "global_player_id": "gp_20", "identity_scope": "verified_roster"},
    ]
    gt = {
        "frame_index_space": "normalized_30fps_cfr",
        "gt_to_roster_player_id": {"gt_a": "gp_10", "gt_b": "gp_20"},
        "annotations": [
            {"tracklet_id": "t1", "gt_player_id": "gt_a", "team_label": "team_a", "verification_status": "human_verified"},
            {"tracklet_id": "t2", "gt_player_id": "gt_a", "team_label": "team_a", "verification_status": "human_verified"},
            {"tracklet_id": "t3", "gt_player_id": "gt_b", "team_label": "team_b", "verification_status": "human_verified"},
        ],
    }
    trk_p, pred_p, gt_p, _ = _write_case(tmp_path, tracklets, preds, gt)
    rep = evaluate_global_identities(pred_p, trk_p, gt_p, domain="real_broadcast", output_dir=tmp_path / "out")

    assert rep["pairwise_metrics"]["precision"] == 1.0
    assert rep["pairwise_metrics"]["recall"] == 1.0
    assert rep["pairwise_metrics"]["f1"] == 1.0
    assert rep["pairwise_metrics"]["fp_false_merge_pairs"] == 0
    assert rep["separate_identity_metrics"]["assignment_precision"] == 1.0
    assert rep["idf1_frame_level"]["idf1"] == 1.0
    assert rep["idf1_tracklet_level"]["idf1"] == 1.0
    assert rep["camera_cut_recovery"]["eligible_gt_pairs"] == 1
    assert rep["camera_cut_recovery"]["recovered_pairs"] == 1
    assert rep["camera_cut_recovery"]["recovery_rate"] == 1.0
    assert rep["real_world_accuracy_claim_from_efootball"] is False
    assert rep["statistically_reliable_generalization_claim"] is False


def test_mutually_exclusive_fn_categories_and_false_merge(tmp_path: Path) -> None:
    # 4 tracklets all belonging to gt_a -> 6 positive pairs total!
    # t1: matched gp_1
    # t2: matched gp_2  (t1-t2 -> fn_split_different_id)
    # t3: ambiguous     (t1-t3, t2-t3 -> fn_ambiguous)
    # t4: unresolved    (t1-t4, t2-t4, t3-t4 -> fn_unresolved; precedence wins over ambiguous!)
    # t5: gt_b matched gp_1 -> false merge with t1!
    tracklets = [
        {"tracklet_id": f"t{i}", "scene_segment_id": 0, "start_frame": i * 20, "end_frame": i * 20 + 10, "active_frame_count": 10}
        for i in range(1, 6)
    ]
    preds = [
        {"tracklet_id": "t1", "status": "matched", "global_player_id": "gp_1", "identity_scope": "provisional_unverified_roster"},
        {"tracklet_id": "t2", "status": "matched", "global_player_id": "gp_2", "identity_scope": "provisional_unverified_roster"},
        {"tracklet_id": "t3", "status": "ambiguous", "global_player_id": None, "identity_scope": "provisional_unverified_roster"},
        {"tracklet_id": "t4", "status": "unresolved", "global_player_id": None, "identity_scope": "provisional_unverified_roster"},
        {"tracklet_id": "t5", "status": "matched", "global_player_id": "gp_1", "identity_scope": "provisional_unverified_roster"},
    ]
    gt = {
        "frame_index_space": "normalized_30fps_cfr",
        "annotations": [
            {"tracklet_id": "t1", "gt_player_id": "gt_a", "verification_status": "human_verified"},
            {"tracklet_id": "t2", "gt_player_id": "gt_a", "verification_status": "human_verified"},
            {"tracklet_id": "t3", "gt_player_id": "gt_a", "verification_status": "human_verified"},
            {"tracklet_id": "t4", "gt_player_id": "gt_a", "verification_status": "human_verified"},
            {"tracklet_id": "t5", "gt_player_id": "gt_b", "verification_status": "human_verified"},
        ],
    }
    trk_p, pred_p, gt_p, _ = _write_case(tmp_path, tracklets, preds, gt)
    rep = evaluate_global_identities(pred_p, trk_p, gt_p, domain="efootball")

    pm = rep["pairwise_metrics"]
    assert pm["tp"] == 0
    assert pm["fp_false_merge_pairs"] == 1  # ONLY t1-t5 (unresolved/ambiguous NOT counted as FP!)
    assert pm["fn_total"] == 6
    assert pm["fn_breakdown"] == {
        "fn_unresolved": 3,          # t1-t4, t2-t4, t3-t4
        "fn_ambiguous": 2,           # t1-t3, t2-t3
        "fn_split_different_id": 1,  # t1-t2
    }
    assert sum(pm["fn_breakdown"].values()) == pm["fn_total"]
    assert rep["camera_cut_recovery"]["recovery_rate"] is None  # single segment -> N/A


def test_frame_vs_tracklet_idf1_divergence(tmp_path: Path) -> None:
    # gt_a has one long matched tracklet (90 frames) and one short unmatched tracklet (10 frames)
    tracklets = [
        {"tracklet_id": "t1", "scene_segment_id": 0, "start_frame": 0, "end_frame": 89, "active_frame_count": 90},
        {"tracklet_id": "t2", "scene_segment_id": 0, "start_frame": 100, "end_frame": 109, "active_frame_count": 10},
    ]
    preds = [
        {"tracklet_id": "t1", "status": "matched", "global_player_id": "p1"},
        {"tracklet_id": "t2", "status": "unresolved", "global_player_id": None},
    ]
    gt = {
        "frame_index_space": "normalized_30fps_cfr",
        "annotations": [
            {"tracklet_id": "t1", "gt_player_id": "gt_a", "verification_status": "human_verified"},
            {"tracklet_id": "t2", "gt_player_id": "gt_a", "verification_status": "human_verified"},
        ],
    }
    trk_p, pred_p, gt_p, _ = _write_case(tmp_path, tracklets, preds, gt)
    rep = evaluate_global_identities(pred_p, trk_p, gt_p, domain="efootball")

    # Frame IDF1: 2*90 / (100+90) = 180/190 = 0.9474
    assert rep["idf1_frame_level"]["idf1"] == pytest.approx(0.9474, abs=1e-4)
    # Tracklet IDF1: 2*1 / (2+1) = 2/3 = 0.6667
    assert rep["idf1_tracklet_level"]["idf1"] == pytest.approx(0.6667, abs=1e-4)


def test_zero_auto_assignments_and_empty_gt(tmp_path: Path) -> None:
    tracklets = [
        {"tracklet_id": "t1", "scene_segment_id": 0, "start_frame": 0, "end_frame": 10, "active_frame_count": 10},
        {"tracklet_id": "t2", "scene_segment_id": 0, "start_frame": 20, "end_frame": 30, "active_frame_count": 10},
    ]
    preds = [
        {"tracklet_id": "t1", "status": "ambiguous", "global_player_id": None},
        {"tracklet_id": "t2", "status": "unresolved", "global_player_id": None},
    ]
    gt = {
        "frame_index_space": "normalized_30fps_cfr",
        "annotations": [
            {"tracklet_id": "t1", "gt_player_id": "gt_a", "verification_status": "human_verified"},
            {"tracklet_id": "t2", "gt_player_id": "gt_a", "verification_status": "human_verified"},
        ],
    }
    rq = [{"tracklet_id": "t1", "evidence": {"ambiguous_partners": [{"partner": "t2"}]}}]
    trk_p, pred_p, gt_p, rq_p = _write_case(tmp_path / "zero", tracklets, preds, gt, review_queue=rq)
    rep = evaluate_global_identities(pred_p, trk_p, gt_p, domain="efootball", review_queue_jsonl=rq_p)
    assert rep["pairwise_metrics"]["precision"] is None
    assert rep["separate_identity_metrics"]["false_merge_rate_of_merges"] is None
    assert rep["idf1_frame_level"]["idf1"] == 0.0
    assert rep["idf1_frame_level"]["note"] == "zero_automatic_assignments"
    assert rep["idf1_tracklet_level"]["idf1"] == 0.0
    assert rep["review_queue_diagnostic"]["review_queue_recall"] == 1.0

    # Empty verified GT set (only unverified_assisted present)
    gt_empty = {
        "frame_index_space": "normalized_30fps_cfr",
        "annotations": [
            {"tracklet_id": "t1", "gt_player_id": "gt_a", "verification_status": "unverified_assisted"},
        ],
    }
    trk_p2, pred_p2, gt_p2, _ = _write_case(tmp_path / "empty", tracklets, preds, gt_empty)
    rep_empty = evaluate_global_identities(pred_p2, trk_p2, gt_p2, domain="efootball")
    assert rep_empty["sample_counts"]["n_verified_tracklets"] == 0
    assert rep_empty["gt_validation"]["excluded_by_status"] == {"unverified_assisted": 1}
    assert rep_empty["idf1_frame_level"]["idf1"] is None
    assert rep_empty["pairwise_metrics"]["precision"] is None

    # Comparison markdown writer
    comp = write_domain_comparison_report(rep, None, tmp_path / "comp.md")
    assert comp.exists()
    assert "potugal.mp4" in comp.read_text(encoding="utf-8")


def test_gt_validation_errors_and_overlap_warning() -> None:
    tracklet_map = {
        "t1": {"start_frame": 0, "end_frame": 50},
        "t2": {"start_frame": 40, "end_frame": 90},  # overlaps t1!
    }
    bad_gt = {
        "frame_index_space": "wrong_space",
        "annotations": [
            {"tracklet_id": "t1", "gt_player_id": "gt_a", "team_label": "team_a", "verification_status": "human_verified", "start_frame": 5},
            {"tracklet_id": "t1", "gt_player_id": "gt_a", "team_label": "team_b", "verification_status": "human_verified"},  # duplicate + team conflict
            {"tracklet_id": "t2", "gt_player_id": "gt_a", "team_label": "team_a", "verification_status": "human_verified"},  # overlap warning
            {"tracklet_id": "t3", "gt_player_id": "", "verification_status": "human_verified"},  # missing id
            {"tracklet_id": "t4", "gt_player_id": "gt_c", "verification_status": "unverified_assisted", "include_in_formal_eval": True},
        ],
    }
    val = validate_eval_gt(bad_gt, tracklet_map, expected_frame_index_space="normalized_30fps_cfr", strict_gt=True)
    assert val["valid"] is False
    assert val["ready_for_formal_eval"] is False
    err_types = {e["type"] for e in val["errors"]}
    assert "frame_index_space_mismatch" in err_types
    assert "frame_index_mismatch" in err_types
    assert "duplicate_tracklet_reference" in err_types
    assert "conflicting_team_label" in err_types
    assert "missing_gt_player_id" in err_types
    assert "unverified_flagged_for_formal_eval" in err_types
    warn_types = {w["type"] for w in val["warnings"]}
    assert "overlapping_same_gt_player" in warn_types

    # Overlap alone is a WARNING requiring review (not a hard schema error), blocking ready_for_formal_eval in strict mode
    overlap_only_gt = {
        "frame_index_space": "normalized_30fps_cfr",
        "annotations": [
            {"tracklet_id": "t1", "gt_player_id": "gt_a", "team_label": "team_a", "verification_status": "human_verified"},
            {"tracklet_id": "t2", "gt_player_id": "gt_a", "team_label": "team_a", "verification_status": "human_verified"},
        ],
    }
    val_ov = validate_eval_gt(overlap_only_gt, tracklet_map, expected_frame_index_space="normalized_30fps_cfr", strict_gt=True)
    assert val_ov["valid"] is True
    assert val_ov["ready_for_formal_eval"] is False
    assert val_ov["warnings"][0]["requires_human_resolution"] is True
