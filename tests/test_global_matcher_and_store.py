"""CPU-only unit tests for Phase M4.6 global identity matcher and LocalFileIdentityStore."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from matchvision.classification.global_matcher import (
    GlobalMatcherConfig,
    _jersey_relation,
    run_global_identity_matching,
    tracklets_temporally_overlap,
    verify_no_simultaneous_duplicates,
)
from matchvision.classification.identity_store import LocalFileIdentityStore
from matchvision.classification.models import MatchRoster, PlayerEntry, RosterTimelineEvent, TeamEntry


def _unit(vec: list[float], dim: int = 8) -> np.ndarray:
    arr = np.zeros(dim, dtype=np.float32)
    arr[: len(vec)] = vec
    return (arr / np.linalg.norm(arr)).astype(np.float32)


def _write_inputs(
    base: Path,
    tracklets: list[dict],
    teams: list[dict],
    jerseys: list[dict],
    emb_by_tid: dict[str, np.ndarray],
    crops_prov: list[dict] | None = None,
) -> tuple[Path, Path, Path, Path, Path | None]:
    base.mkdir(parents=True, exist_ok=True)
    trk_p = base / "tracklets.jsonl"
    team_p = base / "team_classifications.jsonl"
    jer_p = base / "jersey_reads.jsonl"
    npz_p = base / "tracklet_embeddings.npz"
    prov_p: Path | None = None

    trk_p.write_text("\n".join(json.dumps(r) for r in tracklets) + "\n", encoding="utf-8")
    team_p.write_text("\n".join(json.dumps(r) for r in teams) + "\n", encoding="utf-8")
    jer_p.write_text("\n".join(json.dumps(r) for r in jerseys) + "\n", encoding="utf-8")

    tids = sorted(emb_by_tid.keys())
    cents = np.vstack([emb_by_tid[t] for t in tids]).astype(np.float32)
    np.savez_compressed(
        npz_p,
        crop_embeddings=cents,
        crop_ids=np.asarray([f"{t}_c0" for t in tids], dtype=str),
        crop_tracklet_ids=np.asarray(tids, dtype=str),
        crop_qualities=np.ones(len(tids), dtype=np.float32),
        crop_viewpoints=np.asarray(["unknown"] * len(tids), dtype=str),
        tracklet_centroids=cents,
        tracklet_ids=np.asarray(tids, dtype=str),
        tracklet_teams=np.asarray(["team_a"] * len(tids), dtype=str),
    )

    if crops_prov is not None:
        prov_p = base / "crops_provenance.jsonl"
        prov_p.write_text("\n".join(json.dumps(r) for r in crops_prov) + "\n", encoding="utf-8")

    return trk_p, team_p, jer_p, npz_p, prov_p


def test_temporal_overlap_and_exclusivity_check() -> None:
    assert tracklets_temporally_overlap(10, 50, 50, 80, min_gap_frames=1) is True
    assert tracklets_temporally_overlap(10, 50, 51, 80, min_gap_frames=1) is False
    assert tracklets_temporally_overlap(10, 50, 52, 80, min_gap_frames=5) is True

    tmap = {
        "a": {"start_frame": 0, "end_frame": 100},
        "b": {"start_frame": 90, "end_frame": 150},
    }
    bad = verify_no_simultaneous_duplicates(
        [
            {"tracklet_id": "a", "global_player_id": "p1", "status": "matched"},
            {"tracklet_id": "b", "global_player_id": "p1", "status": "matched"},
        ],
        tmap,
    )
    assert bad["passed"] is False
    assert bad["violation_count"] == 1


def test_conflicting_jerseys_and_temporal_overlap_block_merge(tmp_path: Path) -> None:
    tracklets = [
        {"tracklet_id": "seg000_trk000001", "scene_segment_id": 0, "track_id": 1, "start_frame": 0, "end_frame": 100, "active_frame_count": 30},
        {"tracklet_id": "seg000_trk000002", "scene_segment_id": 0, "track_id": 2, "start_frame": 120, "end_frame": 200, "active_frame_count": 30},
        {"tracklet_id": "seg000_trk000003", "scene_segment_id": 0, "track_id": 3, "start_frame": 50, "end_frame": 150, "active_frame_count": 30},
        {"tracklet_id": "seg000_trk000004", "scene_segment_id": 0, "track_id": 4, "start_frame": 220, "end_frame": 300, "active_frame_count": 30},
    ]
    teams = [{"tracklet_id": t["tracklet_id"], "team_label": "team_b", "confidence": 0.95} for t in tracklets]
    jerseys = [
        {"tracklet_id": "seg000_trk000001", "status": "resolved", "consensus_number": 9, "consensus_ocr_confidence": 0.95},
        {"tracklet_id": "seg000_trk000002", "status": "resolved", "consensus_number": 10, "consensus_ocr_confidence": 0.95},  # conflict!
        {"tracklet_id": "seg000_trk000003", "status": "resolved", "consensus_number": 9, "consensus_ocr_confidence": 0.95},  # overlaps T1!
        {"tracklet_id": "seg000_trk000004", "status": "ambiguous", "consensus_number": None, "conflicting_numbers": [9, 19], "consensus_ocr_confidence": 0.7},
    ]
    # Make T1 & T2 nearly identical in OSNet space — jersey conflict MUST still veto!
    embs = {
        "seg000_trk000001": _unit([1, 0, 0, 0]),
        "seg000_trk000002": _unit([0.99, 0.01, 0, 0]),
        "seg000_trk000003": _unit([0, 1, 0, 0]),
        "seg000_trk000004": _unit([0, 0, 1, 0]),
    }
    trk_p, team_p, jer_p, npz_p, _ = _write_inputs(tmp_path / "in", tracklets, teams, jerseys, embs)
    before = {p: p.read_bytes() for p in (trk_p, team_p, jer_p, npz_p)}

    out_dir = tmp_path / "out"
    summary = run_global_identity_matching(
        trk_p,
        team_p,
        jer_p,
        npz_p,
        out_dir,
        config=GlobalMatcherConfig(min_within_team_z_score=0.5, min_rank_margin=0.001, min_max_crop_sim_for_auto=0.5),
        investigated_pairs=[
            (1, 2, "T1 <-> T2 (jersey conflict)"),
            (1, 3, "T1 <-> T3 (overlap)"),
            (1, 4, "T1 <-> T4 (ambiguous jersey)"),
        ],
    )

    # Inputs strictly read-only
    for p, content in before.items():
        assert p.read_bytes() == content

    assert summary["temporal_exclusivity_check"]["passed"] is True
    assert summary["counts"]["matched_tracklets"] == 0
    assert summary["counts"]["ambiguous_tracklets"] >= 1  # T4 stays ambiguous, never forced

    inv = {p["label"]: p for p in summary["investigated_pairs"]}
    assert "jersey_number_conflict" in inv["T1 <-> T2 (jersey conflict)"]["blocking_reasons"]
    assert "temporal_overlap" in inv["T1 <-> T3 (overlap)"]["blocking_reasons"]


def test_camera_cut_and_verified_roster_substitutions(tmp_path: Path) -> None:
    roster = MatchRoster(
        match_id="test_match",
        domain="real_broadcast",
        is_template=False,
        verification_status="verified",
        teams=[TeamEntry(team_id="team_a", name="Home", side="home")],
        players=[
            PlayerEntry("r_p1", "gp_p1", "Starter Ten", 10, "team_a", is_starter=True),
            PlayerEntry("r_p2", "gp_p2", "Sub Ten", 20, "team_a", is_starter=False),
        ],
        timeline_events=[
            RosterTimelineEvent("sub_out", "r_p1", frame_index=100),
            RosterTimelineEvent("sub_in", "r_p2", frame_index=100),
        ],
    )
    tracklets = [
        # Before substitution, segment 0
        {"tracklet_id": "seg000_trk000005", "scene_segment_id": 0, "track_id": 5, "start_frame": 10, "end_frame": 80, "active_frame_count": 30},
        # After substitution, segment 1, same local track_id=5! Must NOT reuse gp_p1!
        {"tracklet_id": "seg001_trk000005", "scene_segment_id": 1, "track_id": 5, "start_frame": 120, "end_frame": 200, "active_frame_count": 30},
        # Unknown/no jersey after sub -> stays unresolved (explicit unmatched option)
        {"tracklet_id": "seg001_trk000006", "scene_segment_id": 1, "track_id": 6, "start_frame": 120, "end_frame": 200, "active_frame_count": 30},
    ]
    teams = [{"tracklet_id": t["tracklet_id"], "team_label": "team_a", "confidence": 0.95} for t in tracklets]
    jerseys = [
        {"tracklet_id": "seg000_trk000005", "status": "resolved", "consensus_number": 10, "consensus_ocr_confidence": 0.92},
        {"tracklet_id": "seg001_trk000005", "status": "resolved", "consensus_number": 10, "consensus_ocr_confidence": 0.92},
        {"tracklet_id": "seg001_trk000006", "status": "unresolved", "consensus_number": None, "consensus_ocr_confidence": 0.0},
    ]
    embs = {t["tracklet_id"]: _unit([1, 0, 0]) for t in tracklets}
    trk_p, team_p, jer_p, npz_p, _ = _write_inputs(tmp_path / "in", tracklets, teams, jerseys, embs)

    out_dir = tmp_path / "out"
    summary = run_global_identity_matching(trk_p, team_p, jer_p, npz_p, out_dir, roster=roster)
    assert summary["identity_scope"] == "verified_roster"
    assert summary["temporal_exclusivity_check"]["passed"] is True

    rows = {json.loads(line)["tracklet_id"]: json.loads(line) for line in (out_dir / "global_identities.jsonl").read_text().splitlines()}
    assert rows["seg000_trk000005"]["global_player_id"] == "gp_p1"
    # Subbed-out player cannot be assigned after frame 100!
    assert rows["seg001_trk000005"]["global_player_id"] is None
    assert rows["seg001_trk000005"]["status"] == "ambiguous"
    assert rows["seg001_trk000006"]["status"] == "unresolved"


def test_contamination_blocks_sideline_fp_and_manual_correction_audit_log(tmp_path: Path) -> None:
    tracklets = [
        {"tracklet_id": "seg000_trk000035", "scene_segment_id": 0, "track_id": 35, "start_frame": 0, "end_frame": 50, "active_frame_count": 20},
        {"tracklet_id": "seg000_trk000160", "scene_segment_id": 0, "track_id": 160, "start_frame": 100, "end_frame": 150, "active_frame_count": 20},
        {"tracklet_id": "seg000_trk000005", "scene_segment_id": 0, "track_id": 5, "start_frame": 0, "end_frame": 50, "active_frame_count": 20},
        {"tracklet_id": "seg000_trk000158", "scene_segment_id": 0, "track_id": 158, "start_frame": 100, "end_frame": 150, "active_frame_count": 20},
    ]
    teams = [{"tracklet_id": t["tracklet_id"], "team_label": "team_b", "confidence": 0.95} for t in tracklets]
    jerseys = [
        {"tracklet_id": "seg000_trk000035", "status": "unresolved", "consensus_number": None},
        {"tracklet_id": "seg000_trk000160", "status": "unresolved", "consensus_number": None},
        {"tracklet_id": "seg000_trk000005", "status": "resolved", "consensus_number": 27, "consensus_ocr_confidence": 0.91},
        {"tracklet_id": "seg000_trk000158", "status": "ambiguous", "consensus_number": None, "conflicting_numbers": [27, 21], "consensus_ocr_confidence": 0.98},
    ]
    embs = {
        "seg000_trk000035": _unit([1, 0, 0, 0]),
        "seg000_trk000160": _unit([0.99, 0.01, 0, 0]),
        "seg000_trk000005": _unit([0, 1, 0, 0]),
        "seg000_trk000158": _unit([0, 0.99, 0.01, 0]),
    }
    # Simulate sideline border truncation on T35 & T160
    crops_prov = [
        {"tracklet_id": "seg000_trk000035", "selected_for_tracklet": False, "quality": {"border_touch": True, "rejection_reasons": ["border_truncated"]}},
        {"tracklet_id": "seg000_trk000160", "selected_for_tracklet": False, "quality": {"border_touch": True, "rejection_reasons": ["border_truncated"]}},
    ]
    trk_p, team_p, jer_p, npz_p, prov_p = _write_inputs(tmp_path / "in", tracklets, teams, jerseys, embs, crops_prov=crops_prov)

    out_dir = tmp_path / "out"
    summary = run_global_identity_matching(
        trk_p,
        team_p,
        jer_p,
        npz_p,
        out_dir,
        crops_provenance_jsonl=prov_p,
        investigated_pairs=[(35, 160, "T35 <-> T160"), (5, 158, "T5 <-> T158")],
    )
    inv = {p["label"]: p for p in summary["investigated_pairs"]}
    assert "contamination_or_quality_risk" in inv["T35 <-> T160"]["blocking_reasons"]
    assert inv["T35 <-> T160"]["decision"] == "blocked"

    # Append-only manual review correction preserves history
    store = LocalFileIdentityStore(out_dir)
    spans = {t["tracklet_id"]: (t["start_frame"], t["end_frame"]) for t in tracklets}
    store.apply_manual_correction(
        tracklet_id="seg000_trk000158",
        new_global_player_id="prov_team_b_001",
        reviewer="qa_engineer",
        reason="visually confirmed jersey #27",
        tracklet_spans=spans,
    )
    # Overlapping manual assignment must be rejected unless force=True
    with pytest.raises(ValueError, match="Temporal overlap violation"):
        store.apply_manual_correction(
            tracklet_id="seg000_trk000035",  # overlaps seg000_trk000005? No, let's assign to T5 overlapping frame 0-50
            new_global_player_id="prov_team_b_001",
            reviewer="qa_engineer",
            reason="should fail overlap",
            tracklet_spans={
                **spans,
                "seg000_trk000035": (110, 140),  # deliberately overlaps T158 (100-150)
            },
        )
    history = store.get_tracklet_history("seg000_trk000158")
    assert len(history) == 2
    assert history[0]["event_type"] == "initial_assignment"
    assert history[1]["event_type"] == "manual_correction"
    assert history[1]["new_global_player_id"] == "prov_team_b_001"
    current = store.resolve_current_assignments()
    assert current["seg000_trk000158"]["global_player_id"] == "prov_team_b_001"
    assert current["seg000_trk000158"]["history_length"] == 2


def test_jersey_relation_regression_cases(tmp_path: Path) -> None:
    # 1. Shared winning number (#27) in vote_breakdown_by_number with conflicting secondary #21
    j_t5 = {
        "status": "resolved",
        "consensus_number": 27,
        "conflicting_numbers": [],
        "vote_breakdown_by_number": {"27": {"vote_count": 2, "weighted_vote": 1.54}},
        "consensus_ocr_confidence": 0.9124,
    }
    j_t158 = {
        "status": "ambiguous",
        "consensus_number": None,
        "conflicting_numbers": [21],
        "vote_breakdown_by_number": {
            "27": {"vote_count": 1, "weighted_vote": 0.98},
            "21": {"vote_count": 1, "weighted_vote": 0.83},
        },
        "consensus_ocr_confidence": 0.9838,
    }
    rel, info = _jersey_relation(j_t5, j_t158)
    assert rel == "ambiguous_candidate_support"
    assert info["winning_number_a"] == 27
    assert info["winning_number_b"] == 27
    assert info["conflicting_b"] == [21]
    assert info["shared_candidates"] == [27]

    # 2. Different resolved jersey numbers -> hard conflict
    rel_diff, _ = _jersey_relation(
        {"status": "resolved", "consensus_number": 27},
        {"status": "resolved", "consensus_number": 23},
    )
    assert rel_diff == "resolved_conflict"

    # 3. Ambiguous readings without a shared candidate
    rel_no_share, info_no_share = _jersey_relation(
        {"status": "resolved", "consensus_number": 10},
        {
            "status": "ambiguous",
            "consensus_number": None,
            "conflicting_numbers": [21],
            "vote_breakdown_by_number": {"27": {"vote_count": 1}, "21": {"vote_count": 1}},
        },
    )
    assert rel_no_share == "ambiguous_unresolved"
    assert info_no_share["shared_candidates"] == []

    # 4. Missing or incomplete jersey evidence (never crashes)
    assert _jersey_relation(None, j_t5)[0] == "no_jersey_data"
    assert _jersey_relation({}, {"status": "ambiguous", "conflicting_numbers": ["bad", None]})[0] == "no_jersey_data"
    assert _jersey_relation({"status": "unresolved"}, {"status": "ambiguous", "conflicting_numbers": ["bad", None]})[0] == "ambiguous_unresolved"

    # 5. End-to-end routing: T5 <-> T158 routes to ambiguous_review (NOT auto-merge!) even when min_z < 1.25
    tracklets = [
        {"tracklet_id": "seg000_trk000005", "scene_segment_id": 0, "track_id": 5, "start_frame": 1802, "end_frame": 2007, "active_frame_count": 60},
        {"tracklet_id": "seg000_trk000158", "scene_segment_id": 0, "track_id": 158, "start_frame": 2449, "end_frame": 2527, "active_frame_count": 40},
        {"tracklet_id": "seg000_trk000090", "scene_segment_id": 0, "track_id": 90, "start_frame": 1802, "end_frame": 1900, "active_frame_count": 40},
        {"tracklet_id": "seg000_trk000091", "scene_segment_id": 0, "track_id": 91, "start_frame": 1910, "end_frame": 2000, "active_frame_count": 40},
    ]
    teams = [{"tracklet_id": t["tracklet_id"], "team_label": "team_b", "confidence": 0.95} for t in tracklets]
    jerseys = [
        {"tracklet_id": "seg000_trk000005", **j_t5},
        {"tracklet_id": "seg000_trk000158", **j_t158},
        {"tracklet_id": "seg000_trk000090", "status": "unresolved"},
        {"tracklet_id": "seg000_trk000091", "status": "unresolved"},
    ]
    # Keep T5 <-> T158 mutual top-1 with compressed similarity so min_z < 1.25;
    # keep dummy teammates T90/T91 mutually far apart so they don't merge.
    embs = {
        "seg000_trk000005": _unit([0.90, 0.43, 0.0, 0.0]),
        "seg000_trk000158": _unit([0.89, 0.45, 0.0, 0.0]),
        "seg000_trk000090": _unit([0.60, 0.0, 0.80, 0.0]),
        "seg000_trk000091": _unit([0.55, 0.0, 0.0, 0.83]),
    }
    trk_p, team_p, jer_p, npz_p, _ = _write_inputs(tmp_path / "in", tracklets, teams, jerseys, embs)
    summary = run_global_identity_matching(
        trk_p,
        team_p,
        jer_p,
        npz_p,
        tmp_path / "out",
        config=GlobalMatcherConfig(),  # default strict thresholds preserved!
        investigated_pairs=[(5, 158, "T5 <-> T158 (jersey #27, team_b)")],
    )
    pair = summary["investigated_pairs"][0]
    assert pair["jersey_relation"] == "ambiguous_candidate_support"
    assert pair["jersey_evidence"]["shared_candidates"] == [27]
    assert pair["jersey_evidence"]["conflicting_b"] == [21]
    assert pair["decision"] == "ambiguous_review"
    assert summary["counts"]["matched_tracklets"] == 0
    assert summary["temporal_exclusivity_check"]["passed"] is True

