"""CPU-only unit tests for Phase M4.3 general team classifier."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from matchvision.classification.team_classifier import (
    TeamClassifierConfig,
    classify_tracklet_features,
    extract_torso_features,
    run_team_classification,
)


def _make_kit_crop(bgr_color: tuple[int, int, int], width: int = 40, height: int = 80) -> np.ndarray:
    """Create a synthetic player crop on grass background with specified torso kit BGR color."""
    img = np.full((height, width, 3), (40, 140, 40), dtype=np.uint8)  # pitch green bg
    cv2.rectangle(img, (6, 10), (width - 6, 48), bgr_color, -1)  # jersey torso
    cv2.rectangle(img, (10, 48), (width - 10, 68), (20, 20, 20), -1)  # shorts
    return img


def test_extract_torso_features_preserves_green_kit_via_fallback() -> None:
    cfg = TeamClassifierConfig(max_grass_mask_fraction=0.80)
    green_kit = _make_kit_crop((40, 175, 45))  # green jersey on green pitch
    feat = extract_torso_features(green_kit, "c_green", 0.9, cfg)
    assert feat is not None
    assert feat.used_unmasked_fallback is True
    assert feat.masked_lab is not None
    assert feat.raw_lab is not None


def test_two_kit_separation_lighting_invariance_and_outlier_rejection() -> None:
    cfg = TeamClassifierConfig(
        min_cluster_silhouette=0.30,
        min_inter_centroid_distance=14.0,
        outlier_distance_abs=35.0,
    )

    def _entry(seg: int, tid: int, bgr: tuple[int, int, int]) -> dict:
        crop = _make_kit_crop(bgr)
        f = extract_torso_features(crop, f"c_{tid}", 0.9, cfg)
        assert f is not None
        return {
            "scene_segment_id": seg,
            "track_id": tid,
            "crops_used": 3,
            "feature_lab": f.masked_lab,
            "raw_feature_lab": f.raw_lab,
            "representative_bgr": [int(v) for v in f.raw_bgr_mean],
            "mean_green_fraction": f.green_pixel_fraction,
            "green_fallback_crops": int(f.used_unmasked_fallback),
        }

    # Orange team (with lighting variation), Navy team (with lighting variation),
    # 1 bright neon-yellow outlier, and 1 missing-crop unknown tracklet.
    data = {
        "o1": _entry(0, 1, (20, 110, 240)),
        "o2": _entry(0, 2, (15, 95, 210)),   # slightly darker orange
        "o3": _entry(0, 3, (30, 130, 255)),  # slightly brighter orange
        "n1": _entry(0, 4, (140, 40, 25)),
        "n2": _entry(0, 5, (115, 30, 20)),   # slightly darker navy
        "n3": _entry(0, 6, (165, 55, 35)),   # slightly brighter navy
        "ref": _entry(0, 7, (0, 245, 245)),  # bright yellow outlier
        "empty": {
            "scene_segment_id": 0,
            "track_id": 8,
            "crops_used": 0,
            "feature_lab": None,
            "raw_feature_lab": None,
            "representative_bgr": None,
            "mean_green_fraction": 0.0,
            "green_fallback_crops": 0,
        },
    }

    results, meta = classify_tracklet_features(data, cfg)
    assert meta["two_distinct_clusters_supported"] is True
    assert meta["silhouette_score"] > 0.5
    by_id = {r.tracklet_id: r for r in results}

    # All orange share one label, all navy share the other label
    assert by_id["o1"].team_label == by_id["o2"].team_label == by_id["o3"].team_label
    assert by_id["n1"].team_label == by_id["n2"].team_label == by_id["n3"].team_label
    assert by_id["o1"].team_label != by_id["n1"].team_label
    assert by_id["o1"].team_label in {"team_a", "team_b"}

    # Distinct yellow kit -> outlier (NOT goalkeeper/referee)
    assert by_id["ref"].team_label == "outlier"
    # Missing crops -> unknown
    assert by_id["empty"].team_label == "unknown"


def test_single_kit_color_does_not_force_two_teams() -> None:
    cfg = TeamClassifierConfig(min_inter_centroid_distance=14.0, min_cluster_silhouette=0.25)
    same_crop = _make_kit_crop((20, 110, 240))
    f = extract_torso_features(same_crop, "c", 0.9, cfg)
    assert f is not None

    data = {
        f"t{i}": {
            "scene_segment_id": 0,
            "track_id": i,
            "crops_used": 2,
            "feature_lab": f.masked_lab,
            "raw_feature_lab": f.raw_lab,
            "representative_bgr": [int(v) for v in f.raw_bgr_mean],
            "mean_green_fraction": f.green_pixel_fraction,
            "green_fallback_crops": 0,
        }
        for i in range(6)
    }
    results, meta = classify_tracklet_features(data, cfg)
    assert meta["two_distinct_clusters_supported"] is False
    assert all(r.team_label == "unknown" for r in results)


def test_run_team_classification_end_to_end_and_contact_sheet(tmp_path: Path) -> None:
    crops_dir = tmp_path / "crops"
    crops_dir.mkdir()
    prov_lines = []
    for i in range(6):
        color = (20, 110, 240) if i < 3 else (140, 40, 25)
        img_path = crops_dir / f"t{i}.jpg"
        cv2.imwrite(str(img_path), _make_kit_crop(color))
        prov_lines.append(
            json.dumps(
                {
                    "crop_id": f"c{i}",
                    "tracklet_id": f"seg000_trk00000{i}",
                    "scene_segment_id": 0,
                    "track_id": i,
                    "selected_for_tracklet": True,
                    "saved_path": str(img_path),
                    "quality": {"quality_score": 0.8},
                }
            )
        )
    prov_file = tmp_path / "crops_provenance.jsonl"
    prov_file.write_text("\n".join(prov_lines) + "\n", encoding="utf-8")

    out_dir = tmp_path / "team_out"
    summary = run_team_classification(prov_file, out_dir, TeamClassifierConfig(), save_contact_sheet=True)
    assert summary["total_tracklets"] == 6
    assert summary["cluster_quality"]["two_distinct_clusters_supported"] is True
    assert (out_dir / "team_classifications.jsonl").exists()
    assert (out_dir / "team_summary.json").exists()
    assert (out_dir / "team_contact_sheet.jpg").exists()


def test_minority_green_referees_become_outliers_not_team_a() -> None:
    """Regression test matching real eFootball clip: 10 orange + 10 navy + 3 green refs/GKs."""
    cfg = TeamClassifierConfig(
        min_cluster_silhouette=0.30,
        min_inter_centroid_distance=14.0,
        outlier_distance_abs=35.0,
        min_team_cluster_ratio=0.15,
    )

    def _entry(tid: int, bgr: tuple[int, int, int]) -> dict:
        crop = _make_kit_crop(bgr)
        f = extract_torso_features(crop, f"c_{tid}", 0.9, cfg)
        assert f is not None
        return {
            "scene_segment_id": 0,
            "track_id": tid,
            "crops_used": 4,
            "feature_lab": f.masked_lab,
            "raw_feature_lab": f.raw_lab,
            "representative_bgr": [int(v) for v in f.raw_bgr_mean],
            "mean_green_fraction": f.green_pixel_fraction,
            "green_fallback_crops": int(f.used_unmasked_fallback),
        }

    data = {}
    for i in range(10):
        data[f"orange_{i}"] = _entry(i, (20, 110 + (i % 3) * 8, 235))
    for i in range(10):
        data[f"navy_{i}"] = _entry(100 + i, (135 + (i % 3) * 10, 40, 25))
    for i in range(3):
        # Bright mint-green referee/GK minority cluster
        data[f"green_ref_{i}"] = _entry(200 + i, (110, 245, 70))

    results, meta = classify_tracklet_features(data, cfg)
    assert meta["two_distinct_clusters_supported"] is True
    assert meta["used_k3_outlier_guard"] is True
    by_id = {r.tracklet_id: r for r in results}

    orange_labels = {by_id[f"orange_{i}"].team_label for i in range(10)}
    navy_labels = {by_id[f"navy_{i}"].team_label for i in range(10)}
    ref_labels = {by_id[f"green_ref_{i}"].team_label for i in range(3)}

    assert len(orange_labels) == 1
    assert len(navy_labels) == 1
    assert orange_labels != navy_labels
    assert orange_labels.pop() in {"team_a", "team_b"}
    assert navy_labels.pop() in {"team_a", "team_b"}
    assert ref_labels == {"outlier"}
