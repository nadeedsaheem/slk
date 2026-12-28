"""Unit tests for M4.1 tracklet grouping, crop extraction, provenance, and quality QA."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from matchvision.classification.crop_extractor import (
    assess_crop_quality,
    extract_tracklet_crops,
    rank_and_select_diverse_crops,
)
from matchvision.classification.models import (
    CropQualityConfig,
    CropQualityResult,
    CropRecord,
)
from matchvision.classification.tracklets import build_tracklets_from_jsonl
from matchvision.config import HudMaskRegion


def _write_tracks(path: Path) -> None:
    rows = []
    # Segment 0, track 5 (8 active frames -> ACCEPTED)
    for i in range(8):
        rows.append(
            {
                "frame_index": i,
                "timestamp_sec": round(i / 30.0, 4),
                "domain": "efootball",
                "tracker": "botsort",
                "scene_segment_id": 0,
                "scene_state": "active_gameplay",
                "tracks": [
                    {
                        "track_id": 5,
                        "scene_segment_id": 0,
                        "state": "active",
                        "class_name": "person",
                        "xyxy": [40.0, 20.0, 75.0, 80.0],
                        "center_xy": [57.5, 50.0],
                        "foot_xy": [57.5, 80.0],
                        "confidence": 0.9,
                        "is_predicted": False,
                    }
                ],
            }
        )
    # Segment 1, SAME track_id=5 (must NEVER merge with segment 0!)
    for i in range(10, 18):
        rows.append(
            {
                "frame_index": i,
                "timestamp_sec": round(i / 30.0, 4),
                "domain": "efootball",
                "tracker": "botsort",
                "scene_segment_id": 1,
                "scene_state": "active_gameplay",
                "tracks": [
                    {
                        "track_id": 5,
                        "scene_segment_id": 1,
                        "state": "active",
                        "class_name": "person",
                        "xyxy": [80.0, 20.0, 115.0, 80.0],
                        "center_xy": [97.5, 50.0],
                        "foot_xy": [97.5, 80.0],
                        "confidence": 0.85,
                        "is_predicted": False,
                    }
                ],
            }
        )
    # Short tracklet (3 frames -> IGNORED)
    for i in range(3):
        rows.append(
            {
                "frame_index": i,
                "timestamp_sec": round(i / 30.0, 4),
                "domain": "efootball",
                "tracker": "botsort",
                "scene_segment_id": 0,
                "scene_state": "active_gameplay",
                "tracks": [
                    {
                        "track_id": 99,
                        "scene_segment_id": 0,
                        "state": "active",
                        "class_name": "person",
                        "xyxy": [10.0, 20.0, 30.0, 70.0],
                        "center_xy": [20.0, 45.0],
                        "foot_xy": [20.0, 70.0],
                        "confidence": 0.7,
                        "is_predicted": False,
                    }
                ],
            }
        )
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_build_tracklets_keys_by_segment_and_track_id(tmp_path: Path) -> None:
    tracks_file = tmp_path / "botsort_tracks.jsonl"
    _write_tracks(tracks_file)
    original = tracks_file.read_text(encoding="utf-8")

    tracklets, ignored, _ = build_tracklets_from_jsonl(tracks_file, min_tracklet_frames=6)
    assert len(tracklets) == 2
    assert {t.tracklet_id for t in tracklets} == {"seg000_trk000005", "seg001_trk000005"}
    assert len(ignored) == 1
    assert ignored[0]["tracklet_id"] == "seg000_trk000099"
    # Input file strictly untouched
    assert tracks_file.read_text(encoding="utf-8") == original


def test_assess_crop_quality_rejects_bad_and_accepts_sharp() -> None:
    cfg = CropQualityConfig(min_width_px=16, min_height_px=36, min_laplacian_var=25.0)
    # Sharp checkerboard-like crop
    sharp = np.zeros((60, 30, 3), dtype=np.uint8)
    sharp[::2, ::2] = 255
    res_good = assess_crop_quality(
        sharp, [40.0, 20.0, 70.0, 80.0], 200, 120, [], [], cfg
    )
    assert res_good.accepted is True
    assert res_good.rejection_reasons == []
    assert 0.0 < res_good.quality_score <= 1.0

    # Flat blurry crop touching border overlapping peer & HUD
    blur = np.full((60, 30, 3), 120, dtype=np.uint8)
    hud = [HudMaskRegion(name="btn", box_norm=(0.0, 0.0, 0.5, 1.0))]
    res_bad = assess_crop_quality(
        blur, [0.0, 20.0, 30.0, 80.0], 200, 120, [[2.0, 20.0, 32.0, 80.0]], hud, cfg
    )
    assert res_bad.accepted is False
    assert "too_blurry" in res_bad.rejection_reasons
    assert "border_truncated" in res_bad.rejection_reasons
    assert "high_peer_overlap" in res_bad.rejection_reasons
    assert "hud_overlap" in res_bad.rejection_reasons


def test_rank_and_select_diverse_crops_covers_temporal_bins() -> None:
    def _rec(cid: str, tbin: int, score: float) -> CropRecord:
        return CropRecord(
            crop_id=cid,
            tracklet_id="seg000_trk000001",
            scene_segment_id=0,
            track_id=1,
            source_frame_index=tbin * 10,
            timestamp_sec=tbin * 0.3,
            xyxy=[40, 20, 70, 80],
            crop_xyxy=[38, 17, 72, 83],
            detection_confidence=0.9,
            temporal_bin=tbin,
            rank_in_tracklet=None,
            selected_for_tracklet=False,
            saved_path=None,
            quality=CropQualityResult(True, score, 34, 66, 150.0, 0.75, 0.5, False, 0.0, False, []),
        )

    # Bin 0 has 3 high scores, bins 1-3 have slightly lower scores.
    cands = [
        _rec("c0a", 0, 0.99),
        _rec("c0b", 0, 0.98),
        _rec("c0c", 0, 0.97),
        _rec("c1", 1, 0.70),
        _rec("c2", 2, 0.65),
        _rec("c3", 3, 0.60),
    ]
    ranked = rank_and_select_diverse_crops(cands, max_crops=4, temporal_bins=4)
    selected_bins = {c.temporal_bin for c in ranked if c.selected_for_tracklet}
    assert selected_bins == {0, 1, 2, 3}


def test_extract_tracklet_crops_saves_images_and_provenance(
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
                        "track_id": 1,
                        "scene_segment_id": 0,
                        "state": "active",
                        "class_name": "person",
                        "xyxy": [40.0, 15.0, 80.0, 75.0],
                        "center_xy": [60.0, 45.0],
                        "foot_xy": [60.0, 75.0],
                        "confidence": 0.9,
                        "is_predicted": False,
                    }
                ],
            }
        )
    tracks_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    tracklets, _, peers = build_tracklets_from_jsonl(tracks_file, min_tracklet_frames=4)
    qa_cfg = CropQualityConfig(min_laplacian_var=0.0, max_crops_per_tracklet=4, save_crops=True)
    out_dir = tmp_path / "m4_1_out"
    summary = extract_tracklet_crops(clean_video_path, tracklets, peers, out_dir, qa_cfg)

    assert summary["selected_crops_saved"] == 4
    assert (out_dir / "crops_summary.json").exists()
    prov_lines = [
        json.loads(line)
        for line in (out_dir / "crops_provenance.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(prov_lines) == 10
    selected = [p for p in prov_lines if p["selected_for_tracklet"]]
    assert len(selected) == 4
    assert all(Path(p["saved_path"]).exists() for p in selected)
    assert all("quality_note" in p for p in selected)
