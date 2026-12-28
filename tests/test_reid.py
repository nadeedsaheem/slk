"""CPU-only unit tests for Phase M4.5 OSNet ReID module using a mocked embedder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pytest

from matchvision.classification.reid import (
    DEFAULT_KNOWN_FRAGMENTED_PAIRS,
    OSNetEmbedder,
    ReIDConfig,
    ReIDDependencyError,
    _compute_quality_weighted_centroid,
    extract_reid_embeddings,
    infer_viewpoint_hint,
    l2_normalize,
    preprocess_crop_for_osnet,
)


class _DeterministicMockEmbedder:
    """Mock 512-D embedder driven purely by the mean BGR color of each crop."""

    def __init__(self, embedding_dim: int = 512) -> None:
        self._dim = embedding_dim

    @property
    def model_name(self) -> str:
        return "mock_osnet_x1_0"

    @property
    def pretrained(self) -> bool:
        return False

    @property
    def embedding_dim(self) -> int:
        return self._dim

    @property
    def embedding_version(self) -> str:
        return "mock_v1"

    @property
    def device_used(self) -> str:
        return "cpu_mock"

    def embed_batch(self, images_bgr: Sequence[np.ndarray]) -> np.ndarray:
        rows = []
        for img in images_bgr:
            mean_bgr = img.mean(axis=(0, 1))  # (3,)
            vec = np.zeros(self._dim, dtype=np.float32)
            # Encode mean color channels cleanly into disjoint orthogonal blocks
            vec[0] = float(mean_bgr[0])
            vec[1] = float(mean_bgr[1])
            vec[2] = float(mean_bgr[2])
            vec[3] = 1.0  # tiny shared baseline
            rows.append(vec)
        return l2_normalize(np.vstack(rows))


def _write_solid_crop(path: Path, bgr: tuple[int, int, int], size_hw: tuple[int, int] = (120, 60)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((size_hw[0], size_hw[1], 3), bgr, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def test_l2_normalize_unit_length() -> None:
    v1 = l2_normalize(np.array([3.0, 4.0], dtype=np.float32))
    assert v1.dtype == np.float32
    assert np.isclose(np.linalg.norm(v1), 1.0, atol=1e-6)

    v2 = l2_normalize(np.array([[1.0, 2.0, 2.0], [0.0, 0.0, 5.0]], dtype=np.float32))
    assert np.allclose(np.linalg.norm(v2, axis=1), 1.0, atol=1e-6)


def test_preprocess_crop_for_osnet_shape_and_dtype() -> None:
    img = np.full((100, 50, 3), (50, 120, 200), dtype=np.uint8)
    chw = preprocess_crop_for_osnet(img, input_size_hw=(256, 128))
    assert chw.shape == (3, 256, 128)
    assert chw.dtype == np.float32


def test_quality_weighted_centroid_excludes_low_quality() -> None:
    emb = l2_normalize(
        np.array(
            [
                [1.0, 0.0, 0.0],  # high quality
                [0.0, 1.0, 0.0],  # low quality -> MUST be excluded
            ],
            dtype=np.float32,
        )
    )
    qual = np.array([0.9, 0.05], dtype=np.float32)
    centroid, included, weights = _compute_quality_weighted_centroid(emb, qual, min_quality=0.15)
    assert centroid is not None
    assert included.tolist() == [True, False]
    assert np.isclose(weights[0], 1.0, atol=1e-6)
    assert weights[1] == 0.0
    assert np.isclose(np.linalg.norm(centroid), 1.0, atol=1e-6)
    assert np.allclose(centroid, emb[0], atol=1e-6)


def test_infer_viewpoint_hint_is_honest() -> None:
    assert infer_viewpoint_hint({"crop_id": "c1", "viewpoint": "front"}, set()) == "front"
    assert infer_viewpoint_hint({"crop_id": "c2"}, {"c2"}) == "back"
    assert infer_viewpoint_hint({"crop_id": "c3"}, {"c2"}) == "unknown"


def test_osnet_embedder_is_lazy_and_reports_missing_deps(monkeypatch: pytest.MonkeyPatch) -> None:
    embedder = OSNetEmbedder(ReIDConfig(model_name="osnet_x1_0"))
    assert embedder.device_used == "uninitialized"

    # Simulate missing torchreid without affecting real environment
    import builtins

    real_import = builtins.__import__

    def _fake_import(name: str, *args, **kwargs):
        if name == "torchreid":
            raise ImportError("no torchreid")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    with pytest.raises(ReIDDependencyError, match="pip install torchreid"):
        embedder.embed_batch([np.zeros((64, 32, 3), dtype=np.uint8)])


def test_extract_reid_embeddings_end_to_end(tmp_path: Path) -> None:
    crops_dir = tmp_path / "m4_1" / "crops"
    prov_path = tmp_path / "m4_1" / "crops_provenance.jsonl"
    teams_path = tmp_path / "m4_3" / "team_classifications.jsonl"
    jersey_path = tmp_path / "m4_4" / "jersey_reads.jsonl"
    out_dir = tmp_path / "m4_5_out"

    # Colors chosen so known pairs match closely while cross-team pair intentionally checks diagnostic
    tracklet_specs = [
        # (track_id, team, bgr, quality_scores)
        (5, "team_b", (40, 120, 220), [0.92, 0.85]),
        (158, "team_b", (42, 118, 218), [0.88, 0.80]),
        (22, "team_b", (20, 90, 230), [0.90, 0.78]),
        (118, "team_b", (25, 92, 228), [0.86, 0.79]),
        (20, "team_a", (210, 80, 40), [0.91, 0.82]),
        (70, "team_a", (205, 82, 42), [0.89, 0.80]),
        (11, "team_a", (200, 60, 20), [0.87, 0.81]),
        # Deliberately dissimilar partner to trigger low-similarity failure diagnostic honestly
        (45, "team_a", (10, 220, 10), [0.85, 0.77]),
        # Tracklet with only low-quality crops -> no centroid
        (99, "team_a", (100, 100, 100), [0.05, 0.08]),
    ]

    prov_rows = []
    team_rows = []
    for tid, team, bgr, quals in tracklet_specs:
        tracklet_id = f"seg000_trk{tid:06d}"
        team_rows.append({"tracklet_id": tracklet_id, "team_label": team})
        for idx, q in enumerate(quals):
            crop_id = f"{tracklet_id}_f{1800 + idx * 10:06d}"
            crop_file = crops_dir / tracklet_id / f"{crop_id}.png"
            _write_solid_crop(crop_file, bgr)
            prov_rows.append(
                {
                    "crop_id": crop_id,
                    "tracklet_id": tracklet_id,
                    "scene_segment_id": 0,
                    "track_id": tid,
                    "source_frame_index": 1800 + idx * 10,
                    "timestamp_sec": (1800 + idx * 10) / 30.0,
                    "saved_path": str(crop_file),
                    "selected_for_tracklet": True,
                    "quality": {"quality_score": q},
                }
            )

    prov_path.parent.mkdir(parents=True, exist_ok=True)
    prov_path.write_text("\n".join(json.dumps(r) for r in prov_rows) + "\n", encoding="utf-8")
    teams_path.parent.mkdir(parents=True, exist_ok=True)
    teams_path.write_text("\n".join(json.dumps(r) for r in team_rows) + "\n", encoding="utf-8")
    jersey_path.parent.mkdir(parents=True, exist_ok=True)
    jersey_path.write_text(
        json.dumps(
            {
                "tracklet_id": "seg000_trk000005",
                "all_reads": [{"crop_id": "seg000_trk000005_f001800", "parsed_number": 27}],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    prov_bytes_before = prov_path.read_bytes()
    teams_bytes_before = teams_path.read_bytes()
    jersey_bytes_before = jersey_path.read_bytes()

    summary = extract_reid_embeddings(
        crops_provenance_jsonl=prov_path,
        output_dir=out_dir,
        embedder=_DeterministicMockEmbedder(512),
        config=ReIDConfig(
            model_name="mock_osnet_x1_0",
            min_crop_quality=0.15,
            known_pair_low_sim_warning=0.80,
            save_contact_sheet=True,
        ),
        team_classifications_jsonl=teams_path,
        jersey_reads_jsonl=jersey_path,
        known_pairs=DEFAULT_KNOWN_FRAGMENTED_PAIRS,
    )

    # Read-only input integrity
    assert prov_path.read_bytes() == prov_bytes_before
    assert teams_path.read_bytes() == teams_bytes_before
    assert jersey_path.read_bytes() == jersey_bytes_before

    # Expected artifacts exist
    npz_path = out_dir / "tracklet_embeddings.npz"
    prov_out = out_dir / "reid_provenance.jsonl"
    sim_out = out_dir / "reid_similarity_report.json"
    sum_out = out_dir / "reid_summary.json"
    sheet_out = out_dir / "reid_pair_comparison.jpg"
    for p in (npz_path, prov_out, sim_out, sum_out, sheet_out):
        assert p.exists(), f"Missing output artifact: {p}"

    # Multi-crop embeddings preserved (18 crops across 9 tracklets, 8 centroids)
    data = np.load(npz_path, allow_pickle=False)
    assert data["crop_embeddings"].shape == (18, 512)
    assert data["tracklet_centroids"].shape == (8, 512)
    assert np.allclose(np.linalg.norm(data["crop_embeddings"], axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(data["tracklet_centroids"], axis=1), 1.0, atol=1e-5)

    # Coverage and viewpoint provenance check
    assert summary["coverage"]["tracklets_with_centroid"] == 8
    assert summary["coverage"]["tracklets_without_centroid"] == 1
    assert summary["coverage"]["crops_excluded_low_quality"] == 2
    assert summary["coverage"]["viewpoint_counts"]["back"] == 1
    assert summary["coverage"]["viewpoint_counts"]["unknown"] == 17

    # Known pairs evaluated and honest failure cases reported
    sim_report = json.loads(sim_out.read_text(encoding="utf-8"))
    assert sim_report["pair_counts"]["same_team"] > 0
    assert sim_report["pair_counts"]["cross_team"] > 0
    known_by_pair = {(p["track_id_a"], p["track_id_b"]): p for p in sim_report["known_fragmented_pairs"]}
    assert known_by_pair[(5, 158)]["centroid_cosine_sim"] > 0.99
    assert known_by_pair[(22, 118)]["centroid_cosine_sim"] > 0.99
    assert known_by_pair[(20, 70)]["centroid_cosine_sim"] > 0.99
    assert known_by_pair[(11, 45)]["centroid_cosine_sim"] < 0.80

    failure_types = {f["type"] for f in sim_report["failure_cases"]}
    assert "known_pair_low_similarity" in failure_types
    assert "tracklet_without_centroid" in failure_types
