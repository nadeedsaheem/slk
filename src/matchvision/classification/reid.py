"""Phase M4.5: Appearance-based player ReID using lazily loaded OSNet embeddings.

This module produces appearance evidence only. It does NOT assign global player
identities and never modifies upstream M2, M3, or M4.1-M4.4 output files.
"""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)

VALID_VIEWPOINTS = frozenset({"front", "back", "side", "unknown"})
TEAM_LABELS = frozenset({"team_a", "team_b"})

DEFAULT_KNOWN_FRAGMENTED_PAIRS: tuple[tuple[int, int, str], ...] = (
    (5, 158, "T5 <-> T158 (jersey #27, team_b)"),
    (22, 118, "T22 <-> T118 (Odegaard, team_b)"),
    (20, 70, "T20 <-> T70 (Rummenigge, team_a)"),
    (11, 45, "T11 <-> T45 (Rijkaard, team_a)"),
)


class ReIDDependencyError(RuntimeError):
    """Raised when optional GPU/ReID dependencies (torch/torchreid) are missing."""


@dataclass(frozen=True)
class ReIDConfig:
    """Configuration for OSNet appearance embedding extraction and diagnostics."""

    model_name: str = "osnet_x1_0"
    pretrained: bool = True
    embedding_dim: int = 512
    embedding_version: str = "osnet_v1"
    input_size_hw: tuple[int, int] = (256, 128)
    imagenet_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    min_crop_quality: float = 0.15
    max_crops_per_tracklet: int = 12
    batch_size: int = 32
    device: str = "auto"
    top_k_crop_sim: int = 3
    high_sim_diagnostic_threshold: float = 0.75
    known_pair_low_sim_warning: float = 0.50
    top_pairs_limit: int = 15
    save_contact_sheet: bool = True

    def preprocessing_dict(self) -> dict[str, Any]:
        return {
            "color_space": "RGB",
            "input_size_hw": list(self.input_size_hw),
            "pixel_scale": "0..1",
            "mean": list(self.imagenet_mean),
            "std": list(self.imagenet_std),
            "l2_normalized": True,
        }


@dataclass(frozen=True)
class CropEmbeddingRecord:
    """Provenance record for a single crop appearance embedding."""

    crop_id: str
    tracklet_id: str
    scene_segment_id: int
    track_id: int
    source_frame_index: int
    timestamp_sec: float
    crop_path: str
    quality_score: float
    viewpoint: str
    included_in_centroid: bool
    centroid_weight: float
    embedding_index: int
    model_name: str
    pretrained: bool
    embedding_version: str
    embedding_dim: int
    preprocessing: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TrackletReIDRecord:
    """Tracklet-level embedding coverage summary (appearance evidence only)."""

    tracklet_id: str
    scene_segment_id: int
    track_id: int
    team_label: str
    crops_total: int
    crops_embedded: int
    crops_included_in_centroid: int
    crops_excluded_low_quality: int
    crops_missing_file: int
    viewpoint_counts: dict[str, int]
    has_centroid: bool
    centroid_norm: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ReIDEmbedder(Protocol):
    """Modular appearance embedder interface for CPU mocks or GPU OSNet."""

    @property
    def model_name(self) -> str: ...

    @property
    def pretrained(self) -> bool: ...

    @property
    def embedding_dim(self) -> int: ...

    @property
    def embedding_version(self) -> str: ...

    @property
    def device_used(self) -> str: ...

    def embed_batch(self, images_bgr: Sequence[np.ndarray]) -> np.ndarray:
        """Return float32 L2-normalized embeddings of shape (N, embedding_dim)."""
        ...


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize a 1D vector or 2D batch of vectors along the last axis."""
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe_norms = np.maximum(norms, eps)
    return (arr / safe_norms).astype(np.float32, copy=False)


def preprocess_crop_for_osnet(
    image_bgr: np.ndarray,
    input_size_hw: tuple[int, int] = (256, 128),
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Convert BGR crop to normalized CHW float32 tensor array for OSNet."""
    target_h, target_w = int(input_size_hw[0]), int(input_size_hw[1])
    resized = cv2.resize(image_bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    normalized = (rgb - mean_arr) / std_arr
    return np.transpose(normalized, (2, 0, 1)).astype(np.float32, copy=False)


class OSNetEmbedder:
    """Lazily loaded OSNet feature extractor backed by PyTorch + TorchReID."""

    def __init__(self, config: ReIDConfig | None = None) -> None:
        self._config = config or ReIDConfig()
        self._model: Any = None
        self._torch: Any = None
        self._device_used: str = "uninitialized"

    @property
    def model_name(self) -> str:
        return self._config.model_name

    @property
    def pretrained(self) -> bool:
        return self._config.pretrained

    @property
    def embedding_dim(self) -> int:
        return self._config.embedding_dim

    @property
    def embedding_version(self) -> str:
        return self._config.embedding_version

    @property
    def device_used(self) -> str:
        return self._device_used

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            import torchreid
        except ImportError as exc:
            raise ReIDDependencyError(
                "OSNet ReID requires PyTorch and TorchReID. Install in Google Colab with: "
                "pip install torchreid gdown"
            ) from exc

        if self._config.device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = self._config.device

        logger.info(
            "Loading OSNet model=%s pretrained=%s on device=%s",
            self._config.model_name,
            self._config.pretrained,
            device,
        )
        model = torchreid.models.build_model(
            name=self._config.model_name,
            num_classes=1,
            loss="softmax",
            pretrained=self._config.pretrained,
        )
        model.eval()
        model.to(device)
        self._torch = torch
        self._model = model
        self._device_used = device

    def embed_batch(self, images_bgr: Sequence[np.ndarray]) -> np.ndarray:
        if not images_bgr:
            return np.zeros((0, self._config.embedding_dim), dtype=np.float32)

        self._ensure_loaded()
        preprocessed = np.stack(
            [
                preprocess_crop_for_osnet(
                    img,
                    input_size_hw=self._config.input_size_hw,
                    mean=self._config.imagenet_mean,
                    std=self._config.imagenet_std,
                )
                for img in images_bgr
            ],
            axis=0,
        )
        tensor = self._torch.from_numpy(preprocessed).to(self._device_used)
        with self._torch.no_grad():
            features = self._model(tensor)
            if isinstance(features, (tuple, list)):
                features = features[0]
            emb = features.detach().cpu().numpy().astype(np.float32)
        if emb.ndim != 2 or emb.shape[1] != self._config.embedding_dim:
            raise ValueError(
                f"Expected OSNet embeddings shape (N, {self._config.embedding_dim}), got {emb.shape}"
            )
        return l2_normalize(emb)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def _load_team_map(team_classifications_jsonl: str | Path | None) -> dict[str, str]:
    if not team_classifications_jsonl:
        return {}
    path = Path(team_classifications_jsonl)
    if not path.exists():
        raise FileNotFoundError(f"Team classifications file not found: {path}")
    return {
        str(row["tracklet_id"]): str(row.get("team_label", "unknown"))
        for row in _read_jsonl(path)
    }


def _load_back_view_crop_hints(jersey_reads_jsonl: str | Path | None) -> set[str]:
    """Read-only helper: crops where a valid jersey digit was read are tagged 'back'."""
    if not jersey_reads_jsonl:
        return set()
    path = Path(jersey_reads_jsonl)
    if not path.exists():
        return set()
    back_crops: set[str] = set()
    for row in _read_jsonl(path):
        for read in row.get("all_reads", []):
            if read.get("parsed_number") is not None and read.get("crop_id"):
                back_crops.add(str(read["crop_id"]))
    return back_crops


def infer_viewpoint_hint(crop_row: dict[str, Any], back_view_crop_ids: set[str]) -> str:
    """Assign an honest viewpoint tag without fabricating front/side labels."""
    explicit = crop_row.get("viewpoint")
    if isinstance(explicit, str) and explicit.lower() in VALID_VIEWPOINTS:
        return explicit.lower()
    crop_id = str(crop_row.get("crop_id", ""))
    if crop_id in back_view_crop_ids:
        return "back"
    return "unknown"


def _compute_quality_weighted_centroid(
    embeddings: np.ndarray,
    qualities: np.ndarray,
    min_quality: float,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    """Return (renormalized_centroid_or_None, included_mask, normalized_weights)."""
    qual = np.asarray(qualities, dtype=np.float32)
    included = qual >= float(min_quality)
    weights = np.zeros_like(qual, dtype=np.float32)
    if not np.any(included):
        return None, included, weights
    raw_w = np.maximum(qual[included], 0.0)
    total_w = float(raw_w.sum())
    if total_w <= 1e-12:
        return None, included, weights
    norm_w = raw_w / total_w
    weights[included] = norm_w
    weighted_sum = np.sum(embeddings[included] * norm_w[:, None], axis=0)
    centroid_norm = float(np.linalg.norm(weighted_sum))
    if centroid_norm <= 1e-12:
        return None, included, weights
    centroid = (weighted_sum / centroid_norm).astype(np.float32)
    return centroid, included, weights


def _distribution_stats(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "p10": None,
            "median": None,
            "mean": None,
            "p90": None,
            "p95": None,
            "max": None,
        }
    arr = np.asarray(values, dtype=np.float32)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "median": round(float(np.median(arr)), 4),
        "mean": round(float(np.mean(arr)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _select_diverse_top_crops(
    rows: list[dict[str, Any]],
    max_crops: int,
) -> list[dict[str, Any]]:
    """Keep top-quality crops spread across frames rather than tightly clustered ones."""
    if len(rows) <= max_crops:
        return sorted(rows, key=lambda r: int(r.get("source_frame_index", 0)))
    ordered = sorted(rows, key=lambda r: int(r.get("source_frame_index", 0)))
    indices = np.linspace(0, len(ordered) - 1, num=max_crops, dtype=int)
    selected = [ordered[int(i)] for i in indices]
    return selected


def _resolve_crop_path(crop_row: dict[str, Any], provenance_dir: Path) -> Path | None:
    raw = crop_row.get("saved_path") or crop_row.get("crop_path")
    if not raw:
        return None
    path = Path(str(raw).strip())
    if path.exists():
        return path
    rel_to_prov = provenance_dir / path
    if rel_to_prov.exists():
        return rel_to_prov
    if not path.is_absolute():
        return rel_to_prov
    return path


def _extract_crop_quality_score(crop_row: dict[str, Any]) -> float:
    nested = crop_row.get("quality")
    if isinstance(nested, dict) and "quality_score" in nested:
        return float(nested["quality_score"])
    return float(crop_row.get("quality_score", crop_row.get("overall_quality", 0.0)))


def _compute_crop_pairwise_scores(
    emb_a: np.ndarray,
    emb_b: np.ndarray,
    top_k: int,
) -> tuple[float, float, int, int]:
    """Return (max_sim, top_k_mean_sim, best_idx_a, best_idx_b) on L2-normed matrices."""
    sim_mat = emb_a @ emb_b.T  # (Na, Nb)
    flat_idx = int(np.argmax(sim_mat))
    best_a, best_b = divmod(flat_idx, sim_mat.shape[1])
    max_sim = float(sim_mat[best_a, best_b])
    flat_vals = sim_mat.ravel()
    k = min(max(int(top_k), 1), flat_vals.size)
    top_k_vals = np.partition(flat_vals, -k)[-k:]
    top_k_mean = float(np.mean(top_k_vals))
    return max_sim, top_k_mean, best_a, best_b


def compute_cross_tracklet_similarity(
    tracklet_records: Sequence[TrackletReIDRecord],
    tracklet_centroids: dict[str, np.ndarray],
    tracklet_crop_embeddings: dict[str, np.ndarray],
    tracklet_crop_records: dict[str, list[CropEmbeddingRecord]],
    config: ReIDConfig | None = None,
    known_pairs: Sequence[tuple[int, int, str]] = DEFAULT_KNOWN_FRAGMENTED_PAIRS,
) -> dict[str, Any]:
    """Compute same-team, cross-team, and known-pair cosine similarity diagnostics."""
    cfg = config or ReIDConfig()
    rec_by_id = {r.tracklet_id: r for r in tracklet_records}
    ids_with_centroid = sorted(tracklet_centroids.keys())

    # Index by numeric track_id for known-pair lookup (preferring seg000 when multiple exist).
    by_track_num: dict[int, list[str]] = defaultdict(list)
    for tid in ids_with_centroid:
        by_track_num[rec_by_id[tid].track_id].append(tid)

    same_team_pairs: list[dict[str, Any]] = []
    cross_team_pairs: list[dict[str, Any]] = []
    other_pairs: list[dict[str, Any]] = []

    pair_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    same_team_ranks: dict[str, list[tuple[float, str]]] = defaultdict(list)

    for i in range(len(ids_with_centroid)):
        tid_a = ids_with_centroid[i]
        rec_a = rec_by_id[tid_a]
        cent_a = tracklet_centroids[tid_a]
        inc_idx_a = [k for k, c in enumerate(tracklet_crop_records[tid_a]) if c.included_in_centroid]
        emb_a = tracklet_crop_embeddings[tid_a][inc_idx_a]

        for j in range(i + 1, len(ids_with_centroid)):
            tid_b = ids_with_centroid[j]
            rec_b = rec_by_id[tid_b]
            cent_b = tracklet_centroids[tid_b]
            inc_idx_b = [k for k, c in enumerate(tracklet_crop_records[tid_b]) if c.included_in_centroid]
            emb_b = tracklet_crop_embeddings[tid_b][inc_idx_b]

            centroid_sim = float(np.dot(cent_a, cent_b))
            max_crop_sim, top_k_sim, best_a_rel, best_b_rel = _compute_crop_pairwise_scores(
                emb_a, emb_b, top_k=cfg.top_k_crop_sim
            )
            best_crop_a = tracklet_crop_records[tid_a][inc_idx_a[best_a_rel]].crop_id
            best_crop_b = tracklet_crop_records[tid_b][inc_idx_b[best_b_rel]].crop_id

            team_a = rec_a.team_label
            team_b = rec_b.team_label
            if team_a in TEAM_LABELS and team_b in TEAM_LABELS:
                category = "same_team" if team_a == team_b else "cross_team"
            else:
                category = "other"

            entry = {
                "tracklet_a": tid_a,
                "tracklet_b": tid_b,
                "track_id_a": rec_a.track_id,
                "track_id_b": rec_b.track_id,
                "team_a": team_a,
                "team_b": team_b,
                "category": category,
                "centroid_cosine_sim": round(centroid_sim, 4),
                "max_crop_cosine_sim": round(max_crop_sim, 4),
                "top_k_mean_crop_sim": round(top_k_sim, 4),
                "best_crop_a": best_crop_a,
                "best_crop_b": best_crop_b,
            }
            pair_lookup[(tid_a, tid_b)] = entry
            pair_lookup[(tid_b, tid_a)] = entry

            if category == "same_team":
                same_team_pairs.append(entry)
                same_team_ranks[tid_a].append((centroid_sim, tid_b))
                same_team_ranks[tid_b].append((centroid_sim, tid_a))
            elif category == "cross_team":
                cross_team_pairs.append(entry)
            else:
                other_pairs.append(entry)

    same_team_pairs.sort(key=lambda p: p["centroid_cosine_sim"], reverse=True)
    cross_team_pairs.sort(key=lambda p: p["centroid_cosine_sim"], reverse=True)
    other_pairs.sort(key=lambda p: p["centroid_cosine_sim"], reverse=True)

    for tid in same_team_ranks:
        same_team_ranks[tid].sort(key=lambda x: x[0], reverse=True)

    def _rank_in_same_team(src: str, dst: str) -> int | None:
        ranking = same_team_ranks.get(src, [])
        for idx, (_, other_tid) in enumerate(ranking, start=1):
            if other_tid == dst:
                return idx
        return None

    known_pair_results: list[dict[str, Any]] = []
    failure_cases: list[dict[str, Any]] = []

    for num_a, num_b, label in known_pairs:
        cands_a = sorted(by_track_num.get(num_a, []))
        cands_b = sorted(by_track_num.get(num_b, []))
        if not cands_a or not cands_b:
            item = {
                "label": label,
                "track_id_a": num_a,
                "track_id_b": num_b,
                "status": "missing_tracklet_or_centroid",
                "found_a": cands_a,
                "found_b": cands_b,
            }
            known_pair_results.append(item)
            failure_cases.append(
                {
                    "type": "known_pair_missing",
                    "label": label,
                    "detail": f"Missing centroid for T{num_a} ({cands_a}) or T{num_b} ({cands_b}).",
                }
            )
            continue

        tid_a, tid_b = cands_a[0], cands_b[0]
        pair_entry = pair_lookup.get((tid_a, tid_b))
        if pair_entry is None:
            continue
        rank_a_to_b = _rank_in_same_team(tid_a, tid_b)
        rank_b_to_a = _rank_in_same_team(tid_b, tid_a)
        same_team_pool = len(same_team_ranks.get(tid_a, []))
        result = {
            "label": label,
            "status": "evaluated",
            **pair_entry,
            "same_team_rank_a_to_b": rank_a_to_b,
            "same_team_rank_b_to_a": rank_b_to_a,
            "same_team_pool_size": same_team_pool,
        }
        known_pair_results.append(result)
        if pair_entry["centroid_cosine_sim"] < cfg.known_pair_low_sim_warning:
            failure_cases.append(
                {
                    "type": "known_pair_low_similarity",
                    "label": label,
                    "centroid_cosine_sim": pair_entry["centroid_cosine_sim"],
                    "max_crop_cosine_sim": pair_entry["max_crop_cosine_sim"],
                    "detail": (
                        f"Centroid similarity {pair_entry['centroid_cosine_sim']:.4f} "
                        f"is below diagnostic warning {cfg.known_pair_low_sim_warning:.2f}."
                    ),
                }
            )

    high_cross_team = [
        p for p in cross_team_pairs if p["centroid_cosine_sim"] >= cfg.high_sim_diagnostic_threshold
    ]
    for p in high_cross_team[:10]:
        failure_cases.append(
            {
                "type": "high_cross_team_similarity",
                "tracklet_a": p["tracklet_a"],
                "tracklet_b": p["tracklet_b"],
                "centroid_cosine_sim": p["centroid_cosine_sim"],
                "detail": "Cross-team pair scored above diagnostic false-similarity threshold.",
            }
        )

    for rec in tracklet_records:
        if not rec.has_centroid:
            failure_cases.append(
                {
                    "type": "tracklet_without_centroid",
                    "tracklet_id": rec.tracklet_id,
                    "crops_total": rec.crops_total,
                    "crops_embedded": rec.crops_embedded,
                    "crops_excluded_low_quality": rec.crops_excluded_low_quality,
                    "crops_missing_file": rec.crops_missing_file,
                    "detail": "No valid quality-filtered crop embedding available for centroid.",
                }
            )

    return {
        "metric": "cosine_similarity",
        "diagnostic_only_note": (
            "Cosine similarity scores are appearance evidence only. No global identities "
            "are assigned and no thresholds were tuned to force known pairs to match."
        ),
        "distributions": {
            "same_team_centroid": _distribution_stats([p["centroid_cosine_sim"] for p in same_team_pairs]),
            "same_team_max_crop": _distribution_stats([p["max_crop_cosine_sim"] for p in same_team_pairs]),
            "cross_team_centroid": _distribution_stats([p["centroid_cosine_sim"] for p in cross_team_pairs]),
            "cross_team_max_crop": _distribution_stats([p["max_crop_cosine_sim"] for p in cross_team_pairs]),
            "other_centroid": _distribution_stats([p["centroid_cosine_sim"] for p in other_pairs]),
        },
        "pair_counts": {
            "same_team": len(same_team_pairs),
            "cross_team": len(cross_team_pairs),
            "other": len(other_pairs),
            "high_cross_team_above_threshold": len(high_cross_team),
        },
        "known_fragmented_pairs": known_pair_results,
        "top_same_team_pairs": same_team_pairs[: cfg.top_pairs_limit],
        "top_cross_team_pairs": cross_team_pairs[: cfg.top_pairs_limit],
        "failure_cases": failure_cases,
    }


def _load_thumb(path_str: str, size_wh: tuple[int, int] = (72, 144)) -> np.ndarray:
    canvas = np.full((size_wh[1], size_wh[0], 3), 38, dtype=np.uint8)
    path = Path(path_str)
    if not path.exists():
        cv2.putText(canvas, "NO IMG", (8, size_wh[1] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 120, 220), 1)
        return canvas
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return canvas
    h, w = img.shape[:2]
    scale = min(size_wh[0] / max(w, 1), size_wh[1] / max(h, 1))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    y0 = (size_wh[1] - nh) // 2
    x0 = (size_wh[0] - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def render_reid_pair_comparison_sheet(
    similarity_report: dict[str, Any],
    crop_records_by_tracklet: dict[str, list[CropEmbeddingRecord]],
    output_path: str | Path,
) -> Path | None:
    """Render visual comparison sheet for known pairs, top same-team, and cross-team diagnostics."""
    sections: list[tuple[str, tuple[int, int, int], list[dict[str, Any]]]] = [
        (
            "KNOWN FRAGMENTED PAIRS",
            (255, 215, 80),
            [p for p in similarity_report.get("known_fragmented_pairs", []) if p.get("status") == "evaluated"],
        ),
        (
            "TOP SAME-TEAM PAIRS (HIGHEST COSINE SIM)",
            (100, 230, 120),
            similarity_report.get("top_same_team_pairs", [])[:5],
        ),
        (
            "TOP CROSS-TEAM PAIRS (FALSE-SIMILARITY DIAGNOSTICS)",
            (90, 140, 255),
            similarity_report.get("top_cross_team_pairs", [])[:4],
        ),
    ]

    thumb_w, thumb_h = 68, 132
    crops_per_side = 2
    row_h = thumb_h + 40
    header_h = 34
    side_w = crops_per_side * (thumb_w + 6)
    mid_w = 210
    canvas_w = 24 + side_w + mid_w + side_w + 24

    total_rows = sum(len(items) for _, _, items in sections)
    if total_rows == 0:
        return None
    canvas_h = 18 + sum(header_h + len(items) * row_h + 14 for _, _, items in sections if items)
    canvas = np.full((canvas_h, canvas_w, 3), 24, dtype=np.uint8)

    y = 18
    for title, color, items in sections:
        if not items:
            continue
        cv2.putText(canvas, title, (18, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.68, color, 2, cv2.LINE_AA)
        y += header_h
        for pair in items:
            tid_a = pair["tracklet_a"]
            tid_b = pair["tracklet_b"]
            recs_a = sorted(crop_records_by_tracklet.get(tid_a, []), key=lambda c: c.quality_score, reverse=True)
            recs_b = sorted(crop_records_by_tracklet.get(tid_b, []), key=lambda c: c.quality_score, reverse=True)

            # Left crops (Tracklet A)
            for idx in range(crops_per_side):
                x = 18 + idx * (thumb_w + 6)
                if idx < len(recs_a):
                    canvas[y : y + thumb_h, x : x + thumb_w] = _load_thumb(recs_a[idx].crop_path, (thumb_w, thumb_h))
                cv2.rectangle(canvas, (x, y), (x + thumb_w, y + thumb_h), (80, 80, 80), 1)
            cv2.putText(
                canvas,
                f"T{pair['track_id_a']} [{pair['team_a']}]",
                (18, y + thumb_h + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )

            # Middle score card
            mx = 18 + side_w + 10
            cv2.rectangle(canvas, (mx, y + 18), (mx + mid_w - 20, y + thumb_h - 14), (42, 42, 48), -1)
            cv2.rectangle(canvas, (mx, y + 18), (mx + mid_w - 20, y + thumb_h - 14), color, 1)
            cv2.putText(
                canvas,
                f"cent: {pair['centroid_cosine_sim']:.3f}",
                (mx + 12, y + 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"maxC: {pair['max_crop_cosine_sim']:.3f}",
                (mx + 12, y + 74),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (210, 220, 230),
                1,
                cv2.LINE_AA,
            )
            rank_str = ""
            if pair.get("same_team_rank_a_to_b") is not None:
                rank_str = f"rank: #{pair['same_team_rank_a_to_b']}/{pair['same_team_pool_size']}"
            else:
                rank_str = pair["category"]
            cv2.putText(
                canvas,
                rank_str,
                (mx + 12, y + 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

            # Right crops (Tracklet B)
            bx0 = 18 + side_w + mid_w
            for idx in range(crops_per_side):
                x = bx0 + idx * (thumb_w + 6)
                if idx < len(recs_b):
                    canvas[y : y + thumb_h, x : x + thumb_w] = _load_thumb(recs_b[idx].crop_path, (thumb_w, thumb_h))
                cv2.rectangle(canvas, (x, y), (x + thumb_w, y + thumb_h), (80, 80, 80), 1)
            cv2.putText(
                canvas,
                f"T{pair['track_id_b']} [{pair['team_b']}]",
                (bx0, y + thumb_h + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )
            y += row_h
        y += 14

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return out


def extract_reid_embeddings(
    crops_provenance_jsonl: str | Path,
    output_dir: str | Path,
    embedder: ReIDEmbedder | None = None,
    config: ReIDConfig | None = None,
    team_classifications_jsonl: str | Path | None = None,
    jersey_reads_jsonl: str | Path | None = None,
    known_pairs: Sequence[tuple[int, int, str]] = DEFAULT_KNOWN_FRAGMENTED_PAIRS,
) -> dict[str, Any]:
    """Extract OSNet embeddings for M4.1 crops and write M4.5 appearance artifacts."""
    cfg = config or ReIDConfig()
    prov_path = Path(crops_provenance_jsonl)
    if not prov_path.exists():
        raise FileNotFoundError(f"Crops provenance file not found: {prov_path}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    active_embedder: ReIDEmbedder = embedder or OSNetEmbedder(cfg)
    team_map = _load_team_map(team_classifications_jsonl)
    back_view_crop_ids = _load_back_view_crop_hints(jersey_reads_jsonl)

    raw_rows = _read_jsonl(prov_path)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        if "selected_for_tracklet" in row and not row["selected_for_tracklet"]:
            continue
        if "selected" in row and not row["selected"]:
            continue
        if not (row.get("saved_path") or row.get("crop_path")):
            continue
        grouped[str(row["tracklet_id"])].append(row)

    all_crop_embs: list[np.ndarray] = []
    all_crop_records: list[CropEmbeddingRecord] = []
    crop_records_by_tracklet: dict[str, list[CropEmbeddingRecord]] = {}
    crop_embs_by_tracklet: dict[str, np.ndarray] = {}
    tracklet_centroids: dict[str, np.ndarray] = {}
    tracklet_records: list[TrackletReIDRecord] = []

    preprocessing_meta = cfg.preprocessing_dict()
    total_missing_files = 0
    total_excluded_low_quality = 0
    viewpoint_totals: Counter[str] = Counter()

    for tracklet_id in sorted(grouped.keys()):
        rows = _select_diverse_top_crops(grouped[tracklet_id], cfg.max_crops_per_tracklet)
        first = rows[0]
        scene_seg_id = int(first.get("scene_segment_id", 0))
        track_id = int(first.get("track_id", 0))
        team_label = team_map.get(tracklet_id, "unknown")

        loaded_rows: list[dict[str, Any]] = []
        loaded_imgs: list[np.ndarray] = []
        missing_count = 0
        for row in rows:
            img_path = _resolve_crop_path(row, prov_path.parent)
            if img_path is None or not img_path.exists():
                missing_count += 1
                continue
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                missing_count += 1
                continue
            loaded_rows.append({**row, "_resolved_path": str(img_path)})
            loaded_imgs.append(img)

        total_missing_files += missing_count
        if not loaded_imgs:
            tracklet_records.append(
                TrackletReIDRecord(
                    tracklet_id=tracklet_id,
                    scene_segment_id=scene_seg_id,
                    track_id=track_id,
                    team_label=team_label,
                    crops_total=len(rows),
                    crops_embedded=0,
                    crops_included_in_centroid=0,
                    crops_excluded_low_quality=0,
                    crops_missing_file=missing_count,
                    viewpoint_counts={},
                    has_centroid=False,
                    centroid_norm=0.0,
                )
            )
            continue

        # Run batched embedding extraction
        batch_chunks: list[np.ndarray] = []
        for start in range(0, len(loaded_imgs), max(1, cfg.batch_size)):
            chunk = active_embedder.embed_batch(loaded_imgs[start : start + max(1, cfg.batch_size)])
            batch_chunks.append(l2_normalize(chunk))
        embs = np.vstack(batch_chunks).astype(np.float32)

        qualities = np.asarray(
            [_extract_crop_quality_score(r) for r in loaded_rows],
            dtype=np.float32,
        )
        centroid, included_mask, weights = _compute_quality_weighted_centroid(
            embs, qualities, min_quality=cfg.min_crop_quality
        )

        trk_crop_recs: list[CropEmbeddingRecord] = []
        vp_counter: Counter[str] = Counter()
        for local_i, row in enumerate(loaded_rows):
            emb_idx = len(all_crop_embs)
            all_crop_embs.append(embs[local_i])
            vp = infer_viewpoint_hint(row, back_view_crop_ids)
            vp_counter[vp] += 1
            viewpoint_totals[vp] += 1
            inc = bool(included_mask[local_i])
            if not inc:
                total_excluded_low_quality += 1
            rec = CropEmbeddingRecord(
                crop_id=str(row.get("crop_id", f"{tracklet_id}_idx{local_i}")),
                tracklet_id=tracklet_id,
                scene_segment_id=scene_seg_id,
                track_id=track_id,
                source_frame_index=int(row.get("source_frame_index", 0)),
                timestamp_sec=float(row.get("timestamp_sec", 0.0)),
                crop_path=str(row["_resolved_path"]),
                quality_score=round(float(qualities[local_i]), 4),
                viewpoint=vp,
                included_in_centroid=inc,
                centroid_weight=round(float(weights[local_i]), 6),
                embedding_index=emb_idx,
                model_name=active_embedder.model_name,
                pretrained=active_embedder.pretrained,
                embedding_version=active_embedder.embedding_version,
                embedding_dim=active_embedder.embedding_dim,
                preprocessing=preprocessing_meta,
            )
            all_crop_records.append(rec)
            trk_crop_recs.append(rec)

        crop_records_by_tracklet[tracklet_id] = trk_crop_recs
        crop_embs_by_tracklet[tracklet_id] = embs
        if centroid is not None:
            tracklet_centroids[tracklet_id] = centroid

        tracklet_records.append(
            TrackletReIDRecord(
                tracklet_id=tracklet_id,
                scene_segment_id=scene_seg_id,
                track_id=track_id,
                team_label=team_label,
                crops_total=len(rows),
                crops_embedded=len(loaded_rows),
                crops_included_in_centroid=int(np.sum(included_mask)),
                crops_excluded_low_quality=int(np.sum(~included_mask)),
                crops_missing_file=missing_count,
                viewpoint_counts=dict(vp_counter),
                has_centroid=centroid is not None,
                centroid_norm=round(float(np.linalg.norm(centroid)), 6) if centroid is not None else 0.0,
            )
        )

    # Save provenance JSONL
    provenance_out = out_dir / "reid_provenance.jsonl"
    with provenance_out.open("w", encoding="utf-8") as fh:
        for rec in all_crop_records:
            fh.write(json.dumps(rec.to_dict()) + "\n")

    # Save NPZ archive (per-crop embeddings + quality-weighted tracklet centroids)
    centroid_ids = sorted(tracklet_centroids.keys())
    crop_emb_arr = (
        np.vstack(all_crop_embs).astype(np.float32)
        if all_crop_embs
        else np.zeros((0, active_embedder.embedding_dim), dtype=np.float32)
    )
    centroid_arr = (
        np.vstack([tracklet_centroids[tid] for tid in centroid_ids]).astype(np.float32)
        if centroid_ids
        else np.zeros((0, active_embedder.embedding_dim), dtype=np.float32)
    )
    npz_meta = {
        "model_name": active_embedder.model_name,
        "pretrained": active_embedder.pretrained,
        "embedding_dim": active_embedder.embedding_dim,
        "embedding_version": active_embedder.embedding_version,
        "device_used": active_embedder.device_used,
        "min_crop_quality": cfg.min_crop_quality,
        "preprocessing": preprocessing_meta,
    }
    npz_out = out_dir / "tracklet_embeddings.npz"
    np.savez_compressed(
        npz_out,
        crop_embeddings=crop_emb_arr,
        crop_ids=np.asarray([r.crop_id for r in all_crop_records], dtype=str),
        crop_tracklet_ids=np.asarray([r.tracklet_id for r in all_crop_records], dtype=str),
        crop_qualities=np.asarray([r.quality_score for r in all_crop_records], dtype=np.float32),
        crop_viewpoints=np.asarray([r.viewpoint for r in all_crop_records], dtype=str),
        tracklet_centroids=centroid_arr,
        tracklet_ids=np.asarray(centroid_ids, dtype=str),
        tracklet_teams=np.asarray([team_map.get(tid, "unknown") for tid in centroid_ids], dtype=str),
        metadata_json=np.asarray(json.dumps(npz_meta)),
    )

    # Cross-tracklet similarity report
    similarity_report = compute_cross_tracklet_similarity(
        tracklet_records=tracklet_records,
        tracklet_centroids=tracklet_centroids,
        tracklet_crop_embeddings=crop_embs_by_tracklet,
        tracklet_crop_records=crop_records_by_tracklet,
        config=cfg,
        known_pairs=known_pairs,
    )
    sim_out = out_dir / "reid_similarity_report.json"
    sim_out.write_text(json.dumps(similarity_report, indent=2), encoding="utf-8")

    # Visual comparison sheet
    sheet_path: Path | None = None
    if cfg.save_contact_sheet:
        sheet_path = render_reid_pair_comparison_sheet(
            similarity_report=similarity_report,
            crop_records_by_tracklet=crop_records_by_tracklet,
            output_path=out_dir / "reid_pair_comparison.jpg",
        )

    team_counts = Counter(r.team_label for r in tracklet_records)
    summary = {
        "phase": "M4.5",
        "role": "appearance_evidence_only_no_global_id_assignment",
        "model": npz_meta,
        "coverage": {
            "tracklets_total": len(tracklet_records),
            "tracklets_with_centroid": len(centroid_ids),
            "tracklets_without_centroid": len(tracklet_records) - len(centroid_ids),
            "crops_embedded": len(all_crop_records),
            "crops_included_in_centroid": len(all_crop_records) - total_excluded_low_quality,
            "crops_excluded_low_quality": total_excluded_low_quality,
            "crops_missing_file": total_missing_files,
            "viewpoint_counts": dict(viewpoint_totals),
            "team_counts": dict(team_counts),
        },
        "similarity_distributions": similarity_report["distributions"],
        "pair_counts": similarity_report["pair_counts"],
        "known_fragmented_pairs": similarity_report["known_fragmented_pairs"],
        "failure_cases_count": len(similarity_report["failure_cases"]),
        "output_paths": {
            "tracklet_embeddings_npz": str(npz_out),
            "reid_provenance_jsonl": str(provenance_out),
            "reid_similarity_report_json": str(sim_out),
            "reid_pair_comparison_jpg": str(sheet_path) if sheet_path else None,
        },
    }
    summary_out = out_dir / "reid_summary.json"
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    logger.info(
        "M4.5 ReID complete | model=%s | tracklets=%d/%d | crops=%d | known_pairs=%d | failures=%d",
        active_embedder.model_name,
        len(centroid_ids),
        len(tracklet_records),
        len(all_crop_records),
        len(similarity_report["known_fragmented_pairs"]),
        len(similarity_report["failure_cases"]),
    )
    return summary
