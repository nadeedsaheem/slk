"""CPU-only unit tests for M4.2 modular OCR backend and isolated eFootball label reader."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from matchvision.classification.models import MatchRoster, PlayerEntry, TeamEntry
from matchvision.classification.ocr_backend import OCRResult
from matchvision.classification.tracklets import build_tracklets_from_jsonl
from matchvision.config import HudMaskRegion
from matchvision.efootball.name_label_reader import (
    NameLabelConfig,
    associate_label_to_tracklets,
    fuzzy_match_roster_name,
    is_plausible_name_label,
    read_efootball_name_labels,
)


class _MockOCRBackend:
    name = "mock_ocr"

    def __init__(self, responses: list[list[OCRResult]]) -> None:
        self._responses = responses
        self._idx = 0

    def read_text(self, image_bgr: np.ndarray) -> list[OCRResult]:
        if self._idx >= len(self._responses):
            return []
        res = self._responses[self._idx]
        self._idx += 1
        return res


def test_is_plausible_name_label_filters_ui_and_scoreboard() -> None:
    cfg = NameLabelConfig()
    hud = [HudMaskRegion(name="btn", box_norm=(0.75, 0.5, 1.0, 1.0))]

    # Valid player name in mid-screen
    assert is_plausible_name_label(
        OCRResult("Federico Valverde", 0.91, [700, 260, 860, 285]), 1600, 720, hud, cfg
    ) is True
    # Scoreboard at top edge
    assert is_plausible_name_label(
        OCRResult("IND", 0.99, [200, 20, 260, 50]), 1600, 720, hud, cfg
    ) is False
    # HUD touch button word
    assert is_plausible_name_label(
        OCRResult("Through", 0.95, [1250, 450, 1340, 480]), 1600, 720, hud, cfg
    ) is False
    # Low confidence noise
    assert is_plausible_name_label(
        OCRResult("Valverde", 0.20, [700, 260, 860, 285]), 1600, 720, hud, cfg
    ) is False


def test_associate_label_detects_ambiguous_nearby_players() -> None:
    cfg = NameLabelConfig(ambiguity_margin=0.12, min_association_confidence=0.45)
    # Two players almost equidistant beneath the label
    active = [
        ("seg000_trk000010", 0, 10, [740.0, 310.0, 770.0, 370.0]),
        ("seg000_trk000011", 0, 11, [790.0, 310.0, 820.0, 370.0]),
    ]
    status, trk_id, _, _, ambig, cands = associate_label_to_tracklets(
        label_bbox_xyxy=[730.0, 265.0, 830.0, 290.0],
        ocr_text="Federico Valverde",
        frame_index=10,
        active_boxes=active,
        recent_associations={},
        config=cfg,
    )
    assert status == "ambiguous"
    assert trk_id is None
    assert ambig is True
    assert len(cands) == 2


def test_temporal_consistency_resolves_previously_matched_tracklet() -> None:
    cfg = NameLabelConfig(ambiguity_margin=0.12, min_association_confidence=0.45, weight_temporal=0.20)
    active = [
        ("seg000_trk000010", 0, 10, [740.0, 310.0, 770.0, 370.0]),
        ("seg000_trk000011", 0, 11, [790.0, 310.0, 820.0, 370.0]),
    ]
    recent = {"seg000_trk000010": (8, "federico valverde")}
    status, trk_id, tid, _, ambig, _ = associate_label_to_tracklets(
        label_bbox_xyxy=[730.0, 265.0, 830.0, 290.0],
        ocr_text="Federico Valverde",
        frame_index=10,
        active_boxes=active,
        recent_associations=recent,
        config=cfg,
    )
    assert status == "associated"
    assert trk_id == "seg000_trk000010"
    assert tid == 10
    assert ambig is False


def test_fuzzy_match_roster_name_validation_signal() -> None:
    roster = MatchRoster(
        match_id="m",
        domain="efootball",
        is_template=False,
        verification_status="verified",
        teams=[TeamEntry("h", "Home", "home")],
        players=[PlayerEntry("h8", "h8", "Federico Valverde", 8, "h")],
    )
    hit = fuzzy_match_roster_name("Federico Valverd", roster, threshold=0.72)
    assert hit is not None
    assert hit["roster_player_id"] == "h8"
    assert fuzzy_match_roster_name("Completely Different", roster, threshold=0.72) is None


def test_read_efootball_name_labels_end_to_end_mocked(
    clean_video_path: Path,
    tmp_path: Path,
) -> None:
    tracks_file = tmp_path / "botsort_tracks.jsonl"
    rows = []
    for i in range(10):
        rows.append(
            {
                "frame_index": i,
                "timestamp_sec": round(i / 6.0, 4),
                "domain": "efootball",
                "tracker": "botsort",
                "scene_segment_id": 0,
                "scene_state": "active_gameplay",
                "tracks": [
                    {
                        "track_id": 7,
                        "scene_segment_id": 0,
                        "state": "active",
                        "class_name": "person",
                        "xyxy": [60.0, 35.0, 90.0, 80.0],
                        "center_xy": [75.0, 57.5],
                        "foot_xy": [75.0, 80.0],
                        "confidence": 0.9,
                        "is_predicted": False,
                    }
                ],
            }
        )
    tracks_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    tracklets, _, _ = build_tracklets_from_jsonl(tracks_file, min_tracklet_frames=4)

    mock_ocr = _MockOCRBackend(
        responses=[
            [OCRResult("Calvin Bassey", 0.92, [45.0, 15.0, 105.0, 30.0])],
            [],  # missing label frame -> handled gracefully
            [OCRResult("Calvin Bassey", 0.89, [45.0, 15.0, 105.0, 30.0])],
        ]
    )
    cfg = NameLabelConfig(
        sample_stride=4,
        top_ignore_ratio=0.0,
        bottom_minimap_y_ratio=1.0,
        max_horizontal_offset_px=40.0,
        max_vertical_gap_px=40.0,
        save_debug_frames=True,
    )
    out_dir = tmp_path / "m4_2_out"
    summary = read_efootball_name_labels(clean_video_path, tracklets, mock_ocr, out_dir, cfg)

    assert summary["status_counts"]["associated"] == 2
    assert summary["tracklets_with_assisted_gt_evidence"] == 1
    assert summary["debug_frames_saved"] == 2

    gt = json.loads((out_dir / "assisted_tracklet_gt.json").read_text(encoding="utf-8"))
    assert gt["requires_human_verification"] is True
    assert gt["entries"][0]["verified_by_human"] is False
    assert gt["entries"][0]["consensus_ocr_name"] == "Calvin Bassey"


def test_core_classification_has_zero_import_from_efootball() -> None:
    cls_dir = Path(__file__).resolve().parent.parent / "src" / "matchvision" / "classification"
    for py_file in cls_dir.glob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert "matchvision.efootball" not in content
