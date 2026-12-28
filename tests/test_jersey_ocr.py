"""CPU-only mocked unit tests for Phase M4.4 jersey number recognition."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from matchvision.classification.jersey_ocr import (
    JerseyOCRConfig,
    SingleJerseyRead,
    aggregate_jersey_votes,
    extract_and_preprocess_torso,
    parse_jersey_digits,
    run_jersey_ocr,
    select_temporally_spaced_crops,
)
from matchvision.classification.models import MatchRoster, PlayerEntry, TeamEntry
from matchvision.classification.ocr_backend import OCRResult


class _MockJerseyOCR:
    name = "mock_ocr"

    def __init__(self, texts: list[tuple[str, float]]) -> None:
        self._texts = texts
        self._idx = 0

    def read_text(self, image_bgr: np.ndarray) -> list[OCRResult]:
        if self._idx >= len(self._texts):
            return []
        txt, conf = self._texts[self._idx]
        self._idx += 1
        return [OCRResult(txt, conf, [0, 0, 20, 20])]


def test_parse_jersey_digits() -> None:
    assert parse_jersey_digits("10") == 10
    assert parse_jersey_digits("#7") == 7
    assert parse_jersey_digits(" 23 ") == 23
    assert parse_jersey_digits("0") is None
    assert parse_jersey_digits("105") is None
    assert parse_jersey_digits("Pass") is None
    assert parse_jersey_digits("A9") is None


def test_tiny_torso_crop_is_rejected_and_upscale_tracked() -> None:
    cfg = JerseyOCRConfig(min_torso_width_px=12, min_torso_height_px=16, min_torso_laplacian_var=0.0)
    tiny = np.zeros((20, 10, 3), dtype=np.uint8)
    _, _, orig_wh, _, scale, _, reason = extract_and_preprocess_torso(tiny, cfg)
    assert reason == "torso_too_small"
    assert scale == 1.0
    assert orig_wh[0] < 12

    normal = np.zeros((80, 40, 3), dtype=np.uint8)
    normal[::2, ::2] = 255
    _, proc, orig_wh, input_wh, scale, _, reason = extract_and_preprocess_torso(normal, cfg)
    assert reason is None
    assert scale > 1.0
    assert input_wh[1] == cfg.upscale_target_height_px
    assert orig_wh[1] < input_wh[1]  # original dimensions preserved separately


def test_select_temporally_spaced_crops_prevents_clone_domination() -> None:
    crops = [
        {"source_frame_index": 10, "quality": {"quality_score": 0.99}},
        {"source_frame_index": 11, "quality": {"quality_score": 0.98}},
        {"source_frame_index": 12, "quality": {"quality_score": 0.97}},
        {"source_frame_index": 20, "quality": {"quality_score": 0.80}},
    ]
    picked = select_temporally_spaced_crops(crops, max_crops=5, min_frame_gap=5)
    assert [c["source_frame_index"] for c in picked] == [10, 20]


def test_team_aware_roster_and_conflicting_reads() -> None:
    roster = MatchRoster(
        match_id="m",
        domain="real_broadcast",
        is_template=False,
        verification_status="verified",
        teams=[
            TeamEntry("home_id", "Home", "home"),
            TeamEntry("away_id", "Away", "away"),
        ],
        players=[
            PlayerEntry("home_10", "home_10", "Home Ten", 10, "home_id"),
            PlayerEntry("away_10", "away_10", "Away Ten", 10, "away_id"),
        ],
    )
    tmap = {"team_a": "home_id", "team_b": "away_id"}

    def _sread(idx: int, num: int, conf: float) -> SingleJerseyRead:
        return SingleJerseyRead(
            f"c{idx}", idx * 10, idx * 0.3, 0.8, [20, 30], [64, 96], 3.2, 50.0,
            None, str(num), num, conf, True, True, 0.8 * conf
        )

    # Resolved on team_b maps strictly to away_10 (NOT home_10!)
    res = aggregate_jersey_votes(
        "t1", 0, 1, "team_b", [_sread(0, 10, 0.85), _sread(1, 10, 0.80)],
        JerseyOCRConfig(), roster=roster, team_label_to_id=tmap,
    )
    assert res.status == "resolved"
    assert res.consensus_number == 10
    assert [c["roster_player_id"] for c in res.roster_candidates] == ["away_10"]

    # Conflicting readings -> ambiguous (never guessed!)
    amb = aggregate_jersey_votes(
        "t2", 0, 2, "team_a", [_sread(0, 10, 0.80), _sread(1, 11, 0.78)],
        JerseyOCRConfig(ambiguity_margin=0.15), roster=roster, team_label_to_id=tmap,
    )
    assert amb.status == "ambiguous"
    assert amb.consensus_number is None
    assert amb.conflicting_numbers == [11]

    # Single read -> unresolved (< min_consensus_reads=2)
    unres = aggregate_jersey_votes(
        "t3", 0, 3, "team_a", [_sread(0, 10, 0.90)],
        JerseyOCRConfig(min_consensus_reads=2), roster=roster, team_label_to_id=tmap,
    )
    assert unres.status == "unresolved"
    assert unres.consensus_number is None


def test_run_jersey_ocr_end_to_end_and_contact_sheet(tmp_path: Path) -> None:
    crops_dir = tmp_path / "crops"
    crops_dir.mkdir()
    prov_lines = []
    for i in range(2):
        img = np.full((80, 40, 3), 80, dtype=np.uint8)
        img[::2, ::2] = 200
        p = crops_dir / f"c{i}.jpg"
        cv2.imwrite(str(p), img)
        prov_lines.append(
            json.dumps(
                {
                    "crop_id": f"c{i}",
                    "tracklet_id": "seg000_trk000001",
                    "scene_segment_id": 0,
                    "track_id": 1,
                    "source_frame_index": i * 10,
                    "timestamp_sec": i * 0.33,
                    "selected_for_tracklet": True,
                    "saved_path": str(p),
                    "quality": {"quality_score": 0.85},
                }
            )
        )
    prov = tmp_path / "prov.jsonl"
    prov.write_text("\n".join(prov_lines) + "\n", encoding="utf-8")

    out_dir = tmp_path / "m4_4_out"
    summary = run_jersey_ocr(
        prov,
        ocr_backend=_MockJerseyOCR([("17", 0.88), ("17", 0.84)]),
        output_dir=out_dir,
        config=JerseyOCRConfig(min_torso_laplacian_var=0.0, save_contact_sheet=True),
    )
    assert summary["status_counts"] == {"resolved": 1}
    assert (out_dir / "jersey_reads.jsonl").exists()
    assert (out_dir / "jersey_summary.json").exists()
    assert (out_dir / "jersey_contact_sheet.jpg").exists()
