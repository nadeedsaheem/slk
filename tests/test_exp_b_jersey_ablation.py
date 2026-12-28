"""CPU-only mocked tests for Experiment B Stage 1 jersey OCR ablation."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

from matchvision.classification.jersey_ocr import JerseyOCRConfig
from matchvision.classification.ocr_backend import OCRResult


def _load_exp_b_module():
    import sys

    path = Path(__file__).resolve().parent.parent / "scripts" / "run_exp_b_jersey_ablation.py"
    spec = importlib.util.spec_from_file_location("run_exp_b_jersey_ablation", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeOCRBackend:
    def __init__(self, responses: dict[str, list[OCRResult]]) -> None:
        self._responses = responses

    def read_text(self, image_bgr: np.ndarray) -> list[OCRResult]:
        # Key by padded border presence / height & distinguish T6 yellow ref by BGR mean
        b, g, r = image_bgr.mean(axis=(0, 1))
        if r > 180 and g > 180 and b < 80:  # yellow referee crop
            return []
        h = int(image_bgr.shape[0])
        if h >= 200:
            return self._responses.get("tall_padded", [])
        return self._responses.get("default", [])


def _make_inputs(tmp_path: Path, frozen_t4_status: str = "resolved", frozen_t4_num: int | None = 16):
    crop_dir = tmp_path / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    prov_rows = []
    team_rows = []
    jer_rows = []
    roster = {
        "match_id": "test",
        "domain": "real_broadcast",
        "is_template": False,
        "verification_status": "verified",
        "teams": [
            {"team_id": "team_a", "name": "Spain", "side": "away", "primary_kit_color_hex": "#FFFFFF"},
            {"team_id": "team_b", "name": "Portugal", "side": "home", "primary_kit_color_hex": "#B51E23"},
        ],
        "players": [
            {"roster_player_id": "esp_21", "global_player_id": "gp_21", "full_name": "David Silva", "jersey_number": 21, "team_id": "team_a", "role": "outfield", "is_starter": True},
            {"roster_player_id": "por_16", "global_player_id": "gp_16", "full_name": "Bruno Fernandes", "jersey_number": 16, "team_id": "team_b", "role": "outfield", "is_starter": True},
        ],
        "timeline_events": [],
    }
    for tid_num, team_label in ((1, "team_a"), (4, "team_b"), (6, "outlier")):
        tid = f"seg000_trk{tid_num:06d}"
        team_rows.append({"tracklet_id": tid, "team_label": team_label})
        for idx in range(2):
            f = 10 + idx * 10
            cp = crop_dir / f"{tid}_f{f}.png"
            color_bg = (30, 210, 220) if tid_num == 6 else (180, 180, 180)
            img = np.full((120, 60, 3), color_bg, dtype=np.uint8)
            cv2.putText(img, str(tid_num), (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
            cv2.imwrite(str(cp), img)
            prov_rows.append(
                {
                    "crop_id": f"{tid}_f{f}",
                    "tracklet_id": tid,
                    "scene_segment_id": 0,
                    "track_id": tid_num,
                    "source_frame_index": f,
                    "timestamp_sec": f / 30.0,
                    "saved_path": str(cp),
                    "selected_for_tracklet": True,
                    "quality": {"quality_score": 0.9},
                }
            )
        if tid_num == 4:
            jer_rows.append({"tracklet_id": tid, "track_id": tid_num, "team_label": team_label, "status": frozen_t4_status, "consensus_number": frozen_t4_num, "all_reads": []})
        else:
            jer_rows.append({"tracklet_id": tid, "track_id": tid_num, "team_label": team_label, "status": "unresolved", "consensus_number": None, "all_reads": []})

    prov_p = tmp_path / "crops_provenance.jsonl"
    team_p = tmp_path / "team_classifications.jsonl"
    jer_p = tmp_path / "jersey_reads.jsonl"
    ros_p = tmp_path / "roster.json"
    prov_p.write_text("\n".join(json.dumps(r) for r in prov_rows) + "\n", encoding="utf-8")
    team_p.write_text("\n".join(json.dumps(r) for r in team_rows) + "\n", encoding="utf-8")
    jer_p.write_text("\n".join(json.dumps(r) for r in jer_rows) + "\n", encoding="utf-8")
    ros_p.write_text(json.dumps(roster), encoding="utf-8")
    return prov_p, team_p, jer_p, ros_p


def test_strategies_produce_valid_padded_images() -> None:
    mod = _load_exp_b_module()
    crop = np.full((120, 60, 3), 180, dtype=np.uint8)
    cv2.putText(crop, "21", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)
    cfg = JerseyOCRConfig()
    for strat in mod.STRATEGIES:
        orig, proc, orig_wh, in_wh, scale, lap_var, skip = mod.apply_strategy_preprocess(crop, strat, cfg)
        assert skip is None
        assert orig.size > 0 and proc.size > 0
        assert in_wh[1] >= strat.upscale_target_height_px + 2 * strat.pad_px
        assert scale >= 1.0 and lap_var > 0


def test_s0_mismatch_stops_before_s1_s4(tmp_path: Path) -> None:
    mod = _load_exp_b_module()
    prov_p, team_p, jer_p, ros_p = _make_inputs(tmp_path, frozen_t4_status="resolved", frozen_t4_num=16)
    # OCR returns empty everywhere -> S0 produces unresolved for T4 != frozen resolved #16
    summary = mod.run_exp_b_stage1(prov_p, team_p, jer_p, ros_p, tmp_path / "out", _FakeOCRBackend({}))
    assert summary["status"] == "STOPPED_S0_REPRODUCIBILITY_MISMATCH"
    assert summary["checksums_unchanged"] is True
    assert "strategies" not in summary


def test_s0_pass_runs_s1_s4_and_tracks_all_5_stages(tmp_path: Path) -> None:
    mod = _load_exp_b_module()
    prov_p, team_p, jer_p, ros_p = _make_inputs(tmp_path, frozen_t4_status="unresolved", frozen_t4_num=None)
    # Fake OCR fails at baseline height (96px), succeeds cleanly at padded height (>=200px)
    fake_ocr = _FakeOCRBackend({"tall_padded": [OCRResult(text="21", confidence=0.92, bbox_xyxy=[0, 0, 10, 10])]})
    summary = mod.run_exp_b_stage1(prov_p, team_p, jer_p, ros_p, tmp_path / "out", fake_ocr)
    assert summary["status"] == "COMPLETED_STOPPED_FOR_REVIEW"
    assert summary["s0_reproduces_frozen_m4_4"] is True
    assert summary["auto_promoted"] is False
    assert summary["checksums_unchanged"] is True
    s2 = summary["strategies"]["S2_wide_pad_sharpen"]
    assert s2["stage_counts"]["stage1_text_detection_hits"] > 0
    assert s2["stage_counts"]["stage2_text_recognition_nonempty"] > 0
    assert s2["stage_counts"]["stage3_digit_parse_valid"] > 0
    assert s2["control_outcomes"]["T6"]["status"] == "unresolved"
