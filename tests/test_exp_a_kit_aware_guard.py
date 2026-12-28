"""Regression tests for Experiment A: opt-in kit_aware neutral contamination guard."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from matchvision.classification.global_matcher import (
    GlobalMatcherConfig,
    _detect_contamination_flags,
    run_global_identity_matching,
)
from matchvision.classification.models import MatchRoster, PlayerEntry, TeamEntry


def _verified_wc_roster() -> MatchRoster:
    return MatchRoster(
        match_id="wc2018_test",
        domain="real_broadcast",
        is_template=False,
        verification_status="verified",
        teams=[
            TeamEntry("team_a", "Spain", "away", primary_kit_color_hex="#FFFFFF", gk_kit_color_hex="#222222"),
            TeamEntry("team_b", "Portugal", "home", primary_kit_color_hex="#B51E23", gk_kit_color_hex="#222222"),
        ],
        players=[
            PlayerEntry("wc2018_esp_04", "gp_wc2018_esp_04_nacho", "Nacho", 4, "team_a"),
            PlayerEntry("wc2018_esp_05", "gp_wc2018_esp_05_busquets", "Sergio Busquets", 5, "team_a"),
            PlayerEntry("wc2018_esp_08", "gp_wc2018_esp_08_koke", "Koke", 8, "team_a"),
            PlayerEntry("wc2018_por_16", "gp_wc2018_por_16_bruno_fernandes", "Bruno Fernandes", 16, "team_b"),
        ],
    )


def _template_ef_roster() -> MatchRoster:
    return MatchRoster(
        match_id="ef_template",
        domain="efootball",
        is_template=True,
        verification_status="unverified_template",
        teams=[
            TeamEntry("team_a", "Navy", "home", primary_kit_color_hex="#FFFFFF"),  # even if hex set, template MUST NOT exempt!
            TeamEntry("team_b", "Orange", "away", primary_kit_color_hex="#F97316"),
        ],
        players=[],
    )


def _unit(v: list[float], dim: int = 8) -> np.ndarray:
    a = np.zeros(dim, dtype=np.float32)
    a[: len(v)] = v
    return (a / np.linalg.norm(a)).astype(np.float32)


def test_legacy_vs_kit_aware_on_white_kit_and_negative_guards() -> None:
    roster = _verified_wc_roster()
    trk = {"tracklet_id": "t12", "active_frame_count": 300}
    white_team = {"team_label": "team_a", "confidence": 0.9006, "crops_used": 12, "green_fallback_crops": 0, "representative_bgr": [220, 222, 225]}

    # Legacy mode MUST still flag white shirt
    legacy_flags = _detect_contamination_flags(trk, white_team, {}, GlobalMatcherConfig(neutral_guard_mode="legacy_rgb"), roster=roster)
    assert "neutral_non_kit_appearance_risk" in legacy_flags

    # kit_aware with verified white-kit roster exempts neutral_non_kit_appearance_risk ONLY
    ka_flags = _detect_contamination_flags(trk, white_team, {}, GlobalMatcherConfig(neutral_guard_mode="kit_aware"), roster=roster)
    assert ka_flags == []

    # Unverified template roster MUST NOT exempt
    tpl_flags = _detect_contamination_flags(trk, white_team, {}, GlobalMatcherConfig(neutral_guard_mode="kit_aware"), roster=_template_ef_roster())
    assert "neutral_non_kit_appearance_risk" in tpl_flags

    # Non-white team (team_b Portugal red) with white representative_bgr MUST STILL be flagged
    red_team_white_crop = {**white_team, "team_label": "team_b"}
    assert "neutral_non_kit_appearance_risk" in _detect_contamination_flags(
        trk, red_team_white_crop, {}, GlobalMatcherConfig(neutral_guard_mode="kit_aware"), roster=roster
    )

    # Low team confidence, outlier, unknown MUST STILL be flagged
    assert "neutral_non_kit_appearance_risk" in _detect_contamination_flags(
        trk, {**white_team, "confidence": 0.55}, {}, GlobalMatcherConfig(neutral_guard_mode="kit_aware"), roster=roster
    )
    assert "non_team_label:outlier" in _detect_contamination_flags(
        trk, {**white_team, "team_label": "outlier"}, {}, GlobalMatcherConfig(neutral_guard_mode="kit_aware"), roster=roster
    )
    assert "non_team_label:unknown" in _detect_contamination_flags(
        trk, {**white_team, "team_label": "unknown"}, {}, GlobalMatcherConfig(neutral_guard_mode="kit_aware"), roster=roster
    )

    # Other quality/overlap/GK flags MUST NEVER be suppressed even for legitimate white kit!
    gk_flags = _detect_contamination_flags(
        trk, {**white_team, "green_fallback_crops": 10}, {"border_touch_fraction": 0.7, "peer_overlap_fraction": 0.3, "hud_overlap_fraction": 0.3},
        GlobalMatcherConfig(neutral_guard_mode="kit_aware"), roster=roster,
    )
    assert "neutral_non_kit_appearance_risk" not in gk_flags
    assert "high_green_fallback_gk_or_ref_risk" in gk_flags
    assert "frequent_border_truncation_sideline_risk" in gk_flags
    assert "frequent_multi_player_overlap" in gk_flags
    assert "frequent_hud_overlap" in gk_flags

    # Invalid mode fails fast
    with pytest.raises(ValueError, match="Invalid neutral_guard_mode"):
        _detect_contamination_flags(trk, white_team, {}, GlobalMatcherConfig(neutral_guard_mode="bad_mode"), roster=roster)


def test_actual_efootball_t35_and_t160_records_regression() -> None:
    # Exact values inspected from actual eFootball team_classifications.jsonl
    t35_team = {
        "team_label": "team_a",
        "confidence": 0.6518,
        "crops_used": 12,
        "green_fallback_crops": 0,
        "representative_bgr": [66, 70, 109],
    }
    t160_team = {
        "team_label": "team_a",
        "confidence": 0.6461,
        "crops_used": 12,
        "green_fallback_crops": 0,
        "representative_bgr": [60, 68, 106],
    }
    tpl = _template_ef_roster()
    for mode in ("legacy_rgb", "kit_aware"):
        cfg = GlobalMatcherConfig(neutral_guard_mode=mode)
        f35 = _detect_contamination_flags({"active_frame_count": 50}, t35_team, {}, cfg, roster=tpl)
        f160 = _detect_contamination_flags({"active_frame_count": 53}, t160_team, {}, cfg, roster=tpl)
        assert "neutral_non_kit_appearance_risk" not in f35
        assert "neutral_non_kit_appearance_risk" not in f160
        assert "low_team_confidence" in f160


def test_end_to_end_t12_unlocked_while_t2_t5_stay_unresolved(tmp_path: Path) -> None:
    roster = _verified_wc_roster()
    tracklets = [
        {"tracklet_id": "seg000_trk000012", "scene_segment_id": 0, "track_id": 12, "start_frame": 2, "end_frame": 623, "active_frame_count": 611},
        {"tracklet_id": "seg000_trk000002", "scene_segment_id": 0, "track_id": 2, "start_frame": 2, "end_frame": 658, "active_frame_count": 653},
        {"tracklet_id": "seg000_trk000005", "scene_segment_id": 0, "track_id": 5, "start_frame": 2, "end_frame": 268, "active_frame_count": 267},
    ]
    teams = [
        {"tracklet_id": "seg000_trk000012", "team_label": "team_a", "confidence": 0.9006, "crops_used": 12, "green_fallback_crops": 0, "representative_bgr": [220, 222, 225]},
        {"tracklet_id": "seg000_trk000002", "team_label": "team_a", "confidence": 0.9762, "crops_used": 12, "green_fallback_crops": 0, "representative_bgr": [225, 226, 228]},
        {"tracklet_id": "seg000_trk000005", "team_label": "team_a", "confidence": 0.9380, "crops_used": 12, "green_fallback_crops": 0, "representative_bgr": [218, 220, 224]},
    ]
    jerseys = [
        {"tracklet_id": "seg000_trk000012", "status": "resolved", "consensus_number": 4, "consensus_ocr_confidence": 1.0},
        {"tracklet_id": "seg000_trk000002", "status": "unresolved", "consensus_number": None, "consensus_ocr_confidence": 0.0},
        {"tracklet_id": "seg000_trk000005", "status": "unresolved", "consensus_number": None, "consensus_ocr_confidence": 0.0},
    ]
    inp = tmp_path / "in"
    inp.mkdir()
    trk_p, team_p, jer_p, npz_p = inp / "t.jsonl", inp / "tm.jsonl", inp / "j.jsonl", inp / "r.npz"
    trk_p.write_text("\n".join(json.dumps(r) for r in tracklets) + "\n", encoding="utf-8")
    team_p.write_text("\n".join(json.dumps(r) for r in teams) + "\n", encoding="utf-8")
    jer_p.write_text("\n".join(json.dumps(r) for r in jerseys) + "\n", encoding="utf-8")
    cents = np.vstack([_unit([1, 0, 0]), _unit([0, 1, 0]), _unit([0, 0, 1])])
    tids = [t["tracklet_id"] for t in tracklets]
    np.savez_compressed(
        npz_p, crop_embeddings=cents, crop_ids=np.asarray([f"{t}_c0" for t in tids], dtype=str),
        crop_tracklet_ids=np.asarray(tids, dtype=str), crop_qualities=np.ones(3, dtype=np.float32),
        crop_viewpoints=np.asarray(["unknown"] * 3, dtype=str), tracklet_centroids=cents,
        tracklet_ids=np.asarray(tids, dtype=str), tracklet_teams=np.asarray(["team_a"] * 3, dtype=str),
    )

    # Legacy reproduces blocked T12
    run_global_identity_matching(trk_p, team_p, jer_p, npz_p, tmp_path / "legacy", config=GlobalMatcherConfig(), roster=roster)
    leg = {json.loads(l)["tracklet_id"]: json.loads(l) for l in (tmp_path / "legacy/global_identities.jsonl").read_text().splitlines()}
    assert leg["seg000_trk000012"]["status"] == "unresolved"
    assert "neutral_non_kit_appearance_risk" in leg["seg000_trk000012"]["decision_reason"]

    # kit_aware naturally matches T12 -> Nacho #4, leaves T2 & T5 unresolved (no OCR)
    run_global_identity_matching(trk_p, team_p, jer_p, npz_p, tmp_path / "ka", config=GlobalMatcherConfig(neutral_guard_mode="kit_aware"), roster=roster)
    ka = {json.loads(l)["tracklet_id"]: json.loads(l) for l in (tmp_path / "ka/global_identities.jsonl").read_text().splitlines()}
    assert ka["seg000_trk000012"]["status"] == "matched"
    assert ka["seg000_trk000012"]["global_player_id"] == "gp_wc2018_esp_04_nacho"
    assert ka["seg000_trk000002"]["status"] == "unresolved"
    assert ka["seg000_trk000002"]["decision_reason"] == "unmatched_no_verified_jersey_evidence"
    assert ka["seg000_trk000005"]["status"] == "unresolved"
    assert ka["seg000_trk000005"]["decision_reason"] == "unmatched_no_verified_jersey_evidence"
