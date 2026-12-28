"""General broadcast-ready team classifier (Phase M4.3).

Design guarantees:
  - Uses ONLY torso appearance features from multiple quality-ranked crops per tracklet.
  - Zero dependency on game-specific floating name labels or OCR annotations.
  - Grass masking is green-kit safe: preserves original unmasked torso features and
    falls back to the inner torso core if masking removes too much of the ROI.
  - Validates whether K=2 clustering actually finds two distinct groups (silhouette
    score + inter-centroid distance). When separation is weak, conservatively emits
    `unknown` rather than forcing arbitrary team assignments.
  - Flags distant appearances as `outlier` (NEVER auto-labeling them as goalkeeper/referee).
  - Fits once globally across all tracklets and orders cluster IDs deterministically so
    `team_a` / `team_b` never swap between batches or reruns.
"""

from __future__ import annotations

import json
import logging
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger("matchvision.classification.team_classifier")


@dataclass(frozen=True)
class TeamClassifierConfig:
    # Torso ROI relative to player crop [0..1]
    torso_y_range: tuple[float, float] = (0.14, 0.56)
    torso_x_range: tuple[float, float] = (0.18, 0.82)
    # Inner core fallback ROI when grass masking strips too much (protects green kits)
    core_y_range: tuple[float, float] = (0.20, 0.48)
    core_x_range: tuple[float, float] = (0.30, 0.70)
    # HSV bounds for pitch-green background masking (OpenCV H in [0, 179])
    hsv_green_low: tuple[int, int, int] = (32, 35, 35)
    hsv_green_high: tuple[int, int, int] = (88, 255, 255)
    # If more than this fraction of torso is masked as green, fall back to inner core
    max_grass_mask_fraction: float = 0.82
    min_valid_pixels: int = 20
    # Feature weighting in CIELAB [L*, a*, b*] (downweight L* for lighting invariance)
    lab_weights: tuple[float, float, float] = (0.35, 1.0, 1.0)
    # Minimum crop suitability & crops per tracklet
    min_crop_quality: float = 0.15
    max_crops_per_tracklet: int = 12
    # Two-cluster validation gates (do NOT blindly assume K=2!)
    min_tracklets_for_clustering: int = 4
    min_cluster_silhouette: float = 0.25
    min_inter_centroid_distance: float = 14.0
    # Assignment confidence & outlier gates
    min_team_confidence: float = 0.58
    min_distance_margin: float = 0.12
    # Outlier & minority-cluster gates (prevents referees/GKs from hijacking a team centroid)
    outlier_distance_abs: float = 38.0
    outlier_spread_multiplier: float = 2.8
    # When checking K=3, any cluster smaller than this fraction of tracklets is treated
    # as a minority/outlier group so the 2 dominant outfield kits become team_a & team_b.
    min_team_cluster_ratio: float = 0.15
    # Deterministic K-means iterations
    kmeans_max_iter: int = 50
    random_seed: int = 42


@dataclass(frozen=True)
class CropTorsoFeatures:
    crop_id: str
    crop_quality: float
    masked_lab: list[float]
    raw_lab: list[float]
    raw_bgr_mean: list[float]
    green_pixel_fraction: float
    used_unmasked_fallback: bool
    valid_pixel_count: int


@dataclass(frozen=True)
class TrackletTeamResult:
    tracklet_id: str
    scene_segment_id: int
    track_id: int
    team_label: str  # "team_a" | "team_b" | "outlier" | "unknown"
    confidence: float
    crops_used: int
    feature_lab: list[float] | None
    raw_feature_lab: list[float] | None
    representative_bgr: list[int] | None
    mean_green_fraction: float
    green_fallback_crops: int
    dist_to_team_a: float | None
    dist_to_team_b: float | None
    nearest_distance: float | None
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_torso_features(
    crop_bgr: np.ndarray,
    crop_id: str,
    crop_quality: float,
    config: TeamClassifierConfig,
) -> CropTorsoFeatures | None:
    """Extract grass-masked AND unmasked torso CIELAB features from a player crop."""
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.ndim != 3:
        return None

    h, w = crop_bgr.shape[:2]
    ty1 = int(round(config.torso_y_range[0] * h))
    ty2 = max(ty1 + 2, int(round(config.torso_y_range[1] * h)))
    tx1 = int(round(config.torso_x_range[0] * w))
    tx2 = max(tx1 + 2, int(round(config.torso_x_range[1] * w)))
    torso = crop_bgr[ty1:ty2, tx1:tx2]
    if torso.size == 0:
        return None

    torso_lab = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB).astype(np.float64)
    torso_hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)

    raw_pixels_lab = torso_lab.reshape(-1, 3)
    raw_lab = np.median(raw_pixels_lab, axis=0)
    raw_bgr_mean = torso.reshape(-1, 3).mean(axis=0)

    green_low = np.asarray(config.hsv_green_low, dtype=np.uint8)
    green_high = np.asarray(config.hsv_green_high, dtype=np.uint8)
    green_mask = cv2.inRange(torso_hsv, green_low, green_high) > 0
    green_fraction = float(green_mask.mean())
    non_green_pixels = torso_lab[~green_mask]

    used_fallback = False
    if (
        green_fraction > config.max_grass_mask_fraction
        or non_green_pixels.shape[0] < config.min_valid_pixels
    ):
        # Green-kit safe fallback: keep the inner torso core unmasked so green jerseys
        # are preserved instead of being erased as "pitch background".
        cy1 = int(round(config.core_y_range[0] * h))
        cy2 = max(cy1 + 2, int(round(config.core_y_range[1] * h)))
        cx1 = int(round(config.core_x_range[0] * w))
        cx2 = max(cx1 + 2, int(round(config.core_x_range[1] * w)))
        core_bgr = crop_bgr[cy1:cy2, cx1:cx2]
        if core_bgr.size == 0:
            return None
        core_lab = cv2.cvtColor(core_bgr, cv2.COLOR_BGR2LAB).astype(np.float64).reshape(-1, 3)
        selected_pixels = core_lab
        used_fallback = True
    else:
        selected_pixels = non_green_pixels

    if selected_pixels.shape[0] < max(4, config.min_valid_pixels // 2):
        return None

    masked_lab = np.median(selected_pixels, axis=0)
    return CropTorsoFeatures(
        crop_id=crop_id,
        crop_quality=float(crop_quality),
        masked_lab=[round(float(v), 3) for v in masked_lab],
        raw_lab=[round(float(v), 3) for v in raw_lab],
        raw_bgr_mean=[round(float(v), 2) for v in raw_bgr_mean],
        green_pixel_fraction=round(green_fraction, 4),
        used_unmasked_fallback=used_fallback,
        valid_pixel_count=int(selected_pixels.shape[0]),
    )


def _weighted_distance(a: np.ndarray, b: np.ndarray, weights: np.ndarray) -> float:
    diff = (a - b) * weights
    return float(np.sqrt(np.dot(diff, diff)))


def _deterministic_kmeans_k(
    features: np.ndarray,
    weights: np.ndarray,
    k: int = 2,
    max_iter: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic K-means++ style clustering using median centroids."""
    n = features.shape[0]
    k = max(1, min(k, n))
    weighted = features * weights

    # First centroid: point closest to global median (robust against extreme outliers!).
    global_med = np.median(weighted, axis=0)
    first_idx = int(np.argmin(np.linalg.norm(weighted - global_med, axis=1)))
    chosen = [first_idx]

    # Subsequent centroids: farthest point from nearest chosen centroid.
    while len(chosen) < k:
        dists = np.min(
            np.stack(
                [np.linalg.norm(weighted - weighted[c], axis=1) for c in chosen],
                axis=1,
            ),
            axis=1,
        )
        for c in chosen:
            dists[c] = -1.0
        chosen.append(int(np.argmax(dists)))

    centroids = features[chosen].copy()
    labels = np.zeros(n, dtype=np.int32)

    for step in range(max_iter):
        dist_mat = np.stack(
            [np.linalg.norm((features - centroids[ci]) * weights, axis=1) for ci in range(k)],
            axis=1,
        )
        new_labels = np.argmin(dist_mat, axis=1).astype(np.int32)
        if step > 0 and np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            if np.any(labels == ci):
                centroids[ci] = np.median(features[labels == ci], axis=0)

    return centroids, labels


def _select_two_dominant_team_centroids(
    features: np.ndarray,
    weights: np.ndarray,
    config: TeamClassifierConfig,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Identify the two dominant outfield kit centroids, resisting minority outliers.

    Farthest-pair K=2 fails when a small group of bright referees/GKs sits far from
    both outfield teams (one team gets swallowed with the other). Instead, when enough
    tracklets exist, we run deterministic K=3 and take the two largest clusters as the
    candidate outfield kits (ignoring the small outlier cluster when placing centroids).
    Returns (centroids_2x3, nearest_team_labels, used_k3_outlier_guard).
    """
    n = features.shape[0]
    used_k3 = False

    if n >= max(12, config.min_tracklets_for_clustering * 3):
        c3, lbl3 = _deterministic_kmeans_k(features, weights, k=3, max_iter=config.kmeans_max_iter)
        sizes = [(int(np.sum(lbl3 == ci)), ci) for ci in range(3)]
        sizes.sort(reverse=True)
        smallest_ratio = sizes[2][0] / float(n)
        second_ratio = sizes[1][0] / float(n)

        # If there are 2 dominant groups and 1 smaller outlier group, use the 2 largest!
        if second_ratio >= config.min_team_cluster_ratio and smallest_ratio < 0.25:
            top2 = [sizes[0][1], sizes[1][1]]
            c_a, c_b = c3[top2[0]].copy(), c3[top2[1]].copy()
            used_k3 = True
        else:
            c2, _ = _deterministic_kmeans_k(features, weights, k=2, max_iter=config.kmeans_max_iter)
            c_a, c_b = c2[0].copy(), c2[1].copy()
    else:
        c2, _ = _deterministic_kmeans_k(features, weights, k=2, max_iter=config.kmeans_max_iter)
        c_a, c_b = c2[0].copy(), c2[1].copy()

    # Canonical ordering: sort by (a*, b*, L*) so team_a/team_b never swap across runs.
    key_a = (float(c_a[1]), float(c_a[2]), float(c_a[0]))
    key_b = (float(c_b[1]), float(c_b[2]), float(c_b[0]))
    if key_b < key_a:
        c_a, c_b = c_b, c_a

    d_a = np.linalg.norm((features - c_a) * weights, axis=1)
    d_b = np.linalg.norm((features - c_b) * weights, axis=1)
    labels = (d_b < d_a).astype(np.int32)
    return np.vstack([c_a, c_b]), labels, used_k3


def compute_silhouette_score(
    features: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Pure-NumPy mean silhouette score for 2-cluster validation in [-1, 1]."""
    n = features.shape[0]
    if n < 3 or len(np.unique(labels)) < 2:
        return 0.0

    wf = features * weights
    dist_mat = np.linalg.norm(wf[:, None, :] - wf[None, :, :], axis=2)
    scores: list[float] = []
    for idx in range(n):
        own = labels == labels[idx]
        other = labels != labels[idx]
        own_count = int(own.sum()) - 1
        if own_count <= 0 or not np.any(other):
            scores.append(0.0)
            continue
        a = float(dist_mat[idx, own].sum() / own_count)
        b = float(dist_mat[idx, other].mean())
        denom = max(a, b)
        scores.append((b - a) / denom if denom > 0.0 else 0.0)
    return float(np.mean(scores))


def classify_tracklet_features(
    tracklet_features: dict[str, dict[str, Any]],
    config: TeamClassifierConfig,
) -> tuple[list[TrackletTeamResult], dict[str, Any]]:
    """Cluster aggregated tracklet torso features with K=2 validation & outlier rejection."""
    weights = np.asarray(config.lab_weights, dtype=np.float64)
    eligible_ids: list[str] = []
    eligible_labs: list[np.ndarray] = []

    for tid in sorted(tracklet_features.keys()):
        entry = tracklet_features[tid]
        if entry["crops_used"] > 0 and entry["feature_lab"] is not None:
            eligible_ids.append(tid)
            eligible_labs.append(np.asarray(entry["feature_lab"], dtype=np.float64))

    results: list[TrackletTeamResult] = []
    cluster_meta: dict[str, Any] = {
        "eligible_tracklets": len(eligible_ids),
        "two_distinct_clusters_supported": False,
        "silhouette_score": 0.0,
        "inter_centroid_distance": 0.0,
        "team_a_centroid_lab": None,
        "team_b_centroid_lab": None,
        "team_a_spread": 0.0,
        "team_b_spread": 0.0,
        "notes": [],
    }

    # Not enough tracklets to validate two groups -> mark all unknown safely.
    if len(eligible_ids) < config.min_tracklets_for_clustering:
        cluster_meta["notes"].append(
            f"Too few eligible tracklets ({len(eligible_ids)} < {config.min_tracklets_for_clustering})."
        )
        for tid in sorted(tracklet_features.keys()):
            e = tracklet_features[tid]
            results.append(
                TrackletTeamResult(
                    tracklet_id=tid,
                    scene_segment_id=e["scene_segment_id"],
                    track_id=e["track_id"],
                    team_label="unknown",
                    confidence=0.0,
                    crops_used=e["crops_used"],
                    feature_lab=e["feature_lab"],
                    raw_feature_lab=e["raw_feature_lab"],
                    representative_bgr=e["representative_bgr"],
                    mean_green_fraction=e["mean_green_fraction"],
                    green_fallback_crops=e["green_fallback_crops"],
                    dist_to_team_a=None,
                    dist_to_team_b=None,
                    nearest_distance=None,
                    reasons=["insufficient_tracklets_for_clustering"],
                )
            )
        return results, cluster_meta

    X = np.vstack(eligible_labs)
    centroids, labels, used_k3_guard = _select_two_dominant_team_centroids(X, weights, config)
    c_a, c_b = centroids[0], centroids[1]

    dists_a = np.array([_weighted_distance(x, c_a, weights) for x in X])
    dists_b = np.array([_weighted_distance(x, c_b, weights) for x in X])
    nearest_all = np.minimum(dists_a, dists_b)
    # Compute robust inlier spreads first so extreme outliers don't inflate thresholds
    # or distort silhouette quality of the actual two outfield teams.
    spread_a = float(np.median(dists_a[labels == 0])) if np.any(labels == 0) else 0.0
    spread_b = float(np.median(dists_b[labels == 1])) if np.any(labels == 1) else 0.0
    thresh_a = max(config.outlier_distance_abs, config.outlier_spread_multiplier * max(spread_a, 6.0))
    thresh_b = max(config.outlier_distance_abs, config.outlier_spread_multiplier * max(spread_b, 6.0))

    inlier_mask = np.array(
        [
            (dists_a[i] <= thresh_a) if labels[i] == 0 else (dists_b[i] <= thresh_b)
            for i in range(X.shape[0])
        ],
        dtype=bool,
    )
    inter_dist = _weighted_distance(c_a, c_b, weights)
    if np.sum(inlier_mask) >= 3 and len(np.unique(labels[inlier_mask])) == 2:
        silhouette = compute_silhouette_score(X[inlier_mask], labels[inlier_mask], weights)
    else:
        silhouette = compute_silhouette_score(X, labels, weights)

    supported = (
        silhouette >= config.min_cluster_silhouette
        and inter_dist >= config.min_inter_centroid_distance
    )
    cluster_meta.update(
        {
            "two_distinct_clusters_supported": supported,
            "used_k3_outlier_guard": used_k3_guard,
            "silhouette_score": round(silhouette, 4),
            "inter_centroid_distance": round(inter_dist, 3),
            "team_a_centroid_lab": [round(float(v), 2) for v in c_a],
            "team_b_centroid_lab": [round(float(v), 2) for v in c_b],
            "team_a_spread": round(spread_a, 3),
            "team_b_spread": round(spread_b, 3),
            "inlier_tracklets_count": int(np.sum(inlier_mask)),
        }
    )

    if not supported:
        cluster_meta["notes"].append(
            f"K=2 separation insufficient (silhouette={silhouette:.3f} < {config.min_cluster_silhouette}, "
            f"inter_dist={inter_dist:.2f} < {config.min_inter_centroid_distance}). "
            "Conservative fallback: marking tracklets as unknown."
        )

    feat_lookup = {tid: idx for idx, tid in enumerate(eligible_ids)}

    for tid in sorted(tracklet_features.keys()):
        e = tracklet_features[tid]
        if tid not in feat_lookup:
            results.append(
                TrackletTeamResult(
                    tracklet_id=tid,
                    scene_segment_id=e["scene_segment_id"],
                    track_id=e["track_id"],
                    team_label="unknown",
                    confidence=0.0,
                    crops_used=e["crops_used"],
                    feature_lab=None,
                    raw_feature_lab=None,
                    representative_bgr=None,
                    mean_green_fraction=0.0,
                    green_fallback_crops=0,
                    dist_to_team_a=None,
                    dist_to_team_b=None,
                    nearest_distance=None,
                    reasons=["no_valid_torso_crops"],
                )
            )
            continue

        idx = feat_lookup[tid]
        da = float(dists_a[idx])
        db = float(dists_b[idx])
        nearest = min(da, db)
        other = max(da, db)
        margin = (other - nearest) / max(1e-6, other + nearest)
        conf = other / max(1e-6, da + db)

        if not supported:
            label = "unknown"
            reasons = ["weak_two_cluster_separation"]
        else:
            cand_label = "team_a" if da <= db else "team_b"
            cand_thresh = thresh_a if cand_label == "team_a" else thresh_b
            if nearest > cand_thresh:
                # Explicitly labeled `outlier` — NEVER auto-labeled goalkeeper/referee!
                label = "outlier"
                reasons = ["exceeds_cluster_outlier_distance"]
            elif conf < config.min_team_confidence or margin < config.min_distance_margin:
                label = "unknown"
                reasons = ["ambiguous_distance_to_both_teams"]
            else:
                label = cand_label
                reasons = ["ok"]

        results.append(
            TrackletTeamResult(
                tracklet_id=tid,
                scene_segment_id=e["scene_segment_id"],
                track_id=e["track_id"],
                team_label=label,
                confidence=round(conf, 4),
                crops_used=e["crops_used"],
                feature_lab=e["feature_lab"],
                raw_feature_lab=e["raw_feature_lab"],
                representative_bgr=e["representative_bgr"],
                mean_green_fraction=e["mean_green_fraction"],
                green_fallback_crops=e["green_fallback_crops"],
                dist_to_team_a=round(da, 3),
                dist_to_team_b=round(db, 3),
                nearest_distance=round(nearest, 3),
                reasons=reasons,
            )
        )

    return results, cluster_meta


def _build_grouped_contact_sheet(
    results: list[TrackletTeamResult],
    sample_crop_paths: dict[str, str],
    output_path: Path,
    max_per_group: int = 16,
    tile_w: int = 84,
    tile_h: int = 132,
) -> Path | None:
    """Render a contact sheet grouped into sections: team_a, team_b, outlier, unknown."""
    groups = ("team_a", "team_b", "outlier", "unknown")
    by_group: dict[str, list[TrackletTeamResult]] = defaultdict(list)
    for r in results:
        if r.tracklet_id in sample_crop_paths and Path(sample_crop_paths[r.tracklet_id]).exists():
            by_group[r.team_label].append(r)

    if not any(by_group.values()):
        return None

    cols = 8
    pad = 8
    header_h = 30
    row_sections: list[np.ndarray] = []
    sheet_w = cols * tile_w + (cols + 1) * pad

    group_colors = {
        "team_a": (0, 140, 255),
        "team_b": (255, 160, 40),
        "outlier": (0, 220, 255),
        "unknown": (170, 170, 170),
    }

    for grp in groups:
        items = sorted(by_group.get(grp, []), key=lambda x: x.confidence, reverse=True)[:max_per_group]
        if not items:
            continue
        rows = math.ceil(len(items) / cols)
        sec_h = header_h + rows * tile_h + (rows + 1) * pad
        sec = np.full((sec_h, sheet_w, 3), 24, dtype=np.uint8)
        g_color = group_colors.get(grp, (255, 255, 255))
        cv2.putText(
            sec,
            f"{grp.upper()}  (showing {len(items)} / {len(by_group[grp])})",
            (10, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            g_color,
            2,
            cv2.LINE_AA,
        )
        for i, item in enumerate(items):
            r_idx, c_idx = divmod(i, cols)
            x = pad + c_idx * (tile_w + pad)
            y = header_h + pad + r_idx * (tile_h + pad)
            img = cv2.imread(sample_crop_paths[item.tracklet_id])
            if img is None:
                continue
            resized = cv2.resize(img, (tile_w, tile_h - 18), interpolation=cv2.INTER_AREA)
            sec[y : y + tile_h - 18, x : x + tile_w] = resized
            cv2.putText(
                sec,
                f"T{item.track_id} ({item.confidence:.2f})",
                (x + 2, y + tile_h - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                g_color,
                1,
                cv2.LINE_AA,
            )
        row_sections.append(sec)

    if not row_sections:
        return None

    sheet = np.vstack(row_sections)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return output_path


def run_team_classification(
    crops_provenance_jsonl: str | Path,
    output_dir: str | Path,
    config: TeamClassifierConfig,
    tracklets_jsonl_path: str | Path | None = None,
    save_contact_sheet: bool = True,
) -> dict[str, Any]:
    """Run global team classification over M4.1 saved player crops (strictly read-only)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Seed tracklet map so tracklets with 0 accepted crops still appear as `unknown`.
    tracklet_meta: dict[str, tuple[int, int]] = {}
    if tracklets_jsonl_path is not None and Path(tracklets_jsonl_path).exists():
        with Path(tracklets_jsonl_path).open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                t = json.loads(line)
                tracklet_meta[str(t["tracklet_id"])] = (int(t["scene_segment_id"]), int(t["track_id"]))

    crops_by_tracklet: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with Path(crops_provenance_jsonl).open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            tid = str(rec["tracklet_id"])
            tracklet_meta.setdefault(tid, (int(rec["scene_segment_id"]), int(rec["track_id"])))
            if rec.get("selected_for_tracklet") and rec.get("saved_path"):
                crops_by_tracklet[tid].append(rec)

    aggregated: dict[str, dict[str, Any]] = {}
    best_crop_path: dict[str, str] = {}

    for tid, (seg_id, trk_id) in sorted(tracklet_meta.items()):
        cands = sorted(
            crops_by_tracklet.get(tid, []),
            key=lambda r: float(r["quality"]["quality_score"]),
            reverse=True,
        )[: config.max_crops_per_tracklet]

        feats: list[CropTorsoFeatures] = []
        for c in cands:
            q_score = float(c["quality"]["quality_score"])
            if q_score < config.min_crop_quality:
                continue
            img = cv2.imread(str(c["saved_path"]))
            if img is None:
                continue
            feat = extract_torso_features(img, str(c["crop_id"]), q_score, config)
            if feat is not None:
                feats.append(feat)
                if tid not in best_crop_path:
                    best_crop_path[tid] = str(c["saved_path"])

        if not feats:
            aggregated[tid] = {
                "scene_segment_id": seg_id,
                "track_id": trk_id,
                "crops_used": 0,
                "feature_lab": None,
                "raw_feature_lab": None,
                "representative_bgr": None,
                "mean_green_fraction": 0.0,
                "green_fallback_crops": 0,
            }
            continue

        # Quality-weighted median/mean aggregation across diverse viewpoints.
        w_arr = np.asarray([max(0.05, f.crop_quality) for f in feats], dtype=np.float64)
        w_arr /= w_arr.sum()
        masked_mat = np.asarray([f.masked_lab for f in feats], dtype=np.float64)
        raw_mat = np.asarray([f.raw_lab for f in feats], dtype=np.float64)
        bgr_mat = np.asarray([f.raw_bgr_mean for f in feats], dtype=np.float64)

        agg_lab = (masked_mat * w_arr[:, None]).sum(axis=0)
        agg_raw_lab = (raw_mat * w_arr[:, None]).sum(axis=0)
        agg_bgr = (bgr_mat * w_arr[:, None]).sum(axis=0)

        aggregated[tid] = {
            "scene_segment_id": seg_id,
            "track_id": trk_id,
            "crops_used": len(feats),
            "feature_lab": [round(float(v), 3) for v in agg_lab],
            "raw_feature_lab": [round(float(v), 3) for v in agg_raw_lab],
            "representative_bgr": [int(round(v)) for v in agg_bgr],
            "mean_green_fraction": round(float(np.mean([f.green_pixel_fraction for f in feats])), 4),
            "green_fallback_crops": sum(1 for f in feats if f.used_unmasked_fallback),
        }

    results, cluster_meta = classify_tracklet_features(aggregated, config)

    jsonl_path = out_dir / "team_classifications.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for res in results:
            fh.write(json.dumps(res.to_dict()) + "\n")

    contact_sheet_path: Path | None = None
    if save_contact_sheet:
        contact_sheet_path = _build_grouped_contact_sheet(
            results, best_crop_path, out_dir / "team_contact_sheet.jpg"
        )

    counts = Counter(r.team_label for r in results)
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_tracklets": len(results),
        "team_counts": dict(counts),
        "cluster_quality": cluster_meta,
        "output_paths": {
            "team_classifications_jsonl": str(jsonl_path),
            "team_contact_sheet": str(contact_sheet_path) if contact_sheet_path else None,
        },
        "note": (
            "Outlier tracklets are NOT automatically classified as goalkeepers or referees. "
            "No floating name labels or OCR annotations were used."
        ),
    }
    (out_dir / "team_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Team classification complete | total=%d | counts=%s | silhouette=%.3f | supported=%s",
        len(results),
        dict(counts),
        cluster_meta["silhouette_score"],
        cluster_meta["two_distinct_clusters_supported"],
    )
    return summary
