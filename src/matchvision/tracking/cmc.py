"""Sparse optical-flow affine Camera Motion Compensation (CMC) for BoT-SORT.

Design guarantees:
  - Estimates camera motion strictly from consecutive normalized frames
    (`frame_index == prev_frame_index + 1`).
  - Excludes player detection regions (dilated) and configured HUD masks so
    moving foreground players and static mobile UI do not corrupt camera motion.
  - Enforces reliability checks: minimum feature count, RANSAC inliers & ratio,
    max translation / rotation / scale limits, finite & non-degenerate affine matrix.
  - Falls back safely to identity (ordinary Kalman prediction) when confidence is
    insufficient and records every success/fallback reason.
  - `reset()` clears previous-frame state on every tracker reset, gap, or scene cut.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from matchvision.config import HudMaskRegion, TrackingConfig


@dataclass(frozen=True)
class CMCResult:
    """Result of one consecutive-frame camera motion estimation step."""

    applied: bool
    reason: str
    matrix: np.ndarray  # 2x3 affine matrix in full-resolution pixel coordinates
    num_features_tracked: int = 0
    num_inliers: int = 0
    inlier_ratio: float = 0.0
    tx_px: float = 0.0
    ty_px: float = 0.0
    rotation_deg: float = 0.0
    scale: float = 1.0


def _identity_matrix() -> np.ndarray:
    return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)


def validate_affine_matrix(
    matrix: np.ndarray,
    max_translation_px: float,
    max_rotation_deg: float,
    scale_min: float,
    scale_max: float,
) -> tuple[bool, str, float, float, float, float]:
    """Validate a 2x3 affine matrix against physical camera motion limits.

    Returns (is_valid, reason, tx, ty, rotation_deg, scale).
    """
    if matrix is None or matrix.shape != (2, 3) or not np.isfinite(matrix).all():
        return False, "non_finite_or_invalid_shape", 0.0, 0.0, 0.0, 1.0

    a, b, tx = float(matrix[0, 0]), float(matrix[0, 1]), float(matrix[0, 2])
    c, d, ty = float(matrix[1, 0]), float(matrix[1, 1]), float(matrix[1, 2])

    det = a * d - b * c
    if not math.isfinite(det) or det <= 1e-4:
        return False, "degenerate_determinant", tx, ty, 0.0, 0.0

    scale_x = math.hypot(a, c)
    scale_y = math.hypot(b, d)
    scale = 0.5 * (scale_x + scale_y)
    rotation_deg = math.degrees(math.atan2(c, a))
    translation = math.hypot(tx, ty)

    if translation > max_translation_px:
        return False, "exceeds_max_translation", tx, ty, rotation_deg, scale
    if abs(rotation_deg) > max_rotation_deg:
        return False, "exceeds_max_rotation", tx, ty, rotation_deg, scale
    if not (scale_min <= scale <= scale_max):
        return False, "exceeds_scale_bounds", tx, ty, rotation_deg, scale

    return True, "ok", tx, ty, rotation_deg, scale


def apply_affine_to_box_xyxy(
    xyxy: list[float] | np.ndarray,
    matrix: np.ndarray,
) -> list[float]:
    """Warp a bounding box [x1, y1, x2, y2] using a 2x3 affine transform."""
    x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
    corners = np.array(
        [[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]],
        dtype=np.float64,
    )
    warped = corners @ matrix.T
    nx1 = float(warped[:, 0].min())
    ny1 = float(warped[:, 1].min())
    nx2 = float(warped[:, 0].max())
    ny2 = float(warped[:, 1].max())
    return [nx1, ny1, max(nx1 + 1.0, nx2), max(ny1 + 1.0, ny2)]


class SparseOpticalFlowCMC:
    """Estimates inter-frame affine camera motion from background keypoints."""

    def __init__(
        self,
        config: TrackingConfig,
        hud_masks: list[HudMaskRegion] | None = None,
    ) -> None:
        self.config = config
        self.hud_masks = hud_masks or []
        self._prev_gray: np.ndarray | None = None
        self._prev_frame_idx: int | None = None
        self._prev_scale: float = 1.0
        self.stats: Counter[str] = Counter()
        self.tx_history: list[float] = []
        self.ty_history: list[float] = []

    def reset(self) -> None:
        """Clear previous-frame state so CMC never spans a gap, reset, or scene cut."""
        self._prev_gray = None
        self._prev_frame_idx = None
        self._prev_scale = 1.0

    def _downscale_gray(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        h, w = gray.shape[:2]
        downscale = max(1.0, float(self.config.cmc_downscale))
        if downscale <= 1.0 or w <= 64 or h <= 64:
            return gray, 1.0
        new_w = max(32, int(round(w / downscale)))
        new_h = max(32, int(round(h / downscale)))
        scale_x = float(w) / float(new_w)
        small = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return small, scale_x

    def _build_background_mask(
        self,
        small_shape: tuple[int, int],
        full_shape: tuple[int, int],
        player_boxes_xyxy: list[list[float]] | None = None,
    ) -> np.ndarray:
        """Create uint8 mask (255 = valid background, 0 = excluded player/HUD region)."""
        sh, sw = small_shape
        fh, fw = full_shape
        sx = sw / float(max(1, fw))
        sy = sh / float(max(1, fh))
        mask = np.full((sh, sw), 255, dtype=np.uint8)

        # Exclude static HUD regions (e.g., mobile joystick/buttons).
        for hud in self.hud_masks:
            x1, y1, x2, y2 = hud.box_norm
            px1 = max(0, int(math.floor(x1 * sw)))
            py1 = max(0, int(math.floor(y1 * sh)))
            px2 = min(sw, int(math.ceil(x2 * sw)))
            py2 = min(sh, int(math.ceil(y2 * sh)))
            if px2 > px1 and py2 > py1:
                mask[py1:py2, px1:px2] = 0

        # Exclude detected player regions (with small margin so moving edges don't leak in).
        pad_px = max(2, int(self.config.cmc_box_mask_padding_px))
        if player_boxes_xyxy:
            for box in player_boxes_xyxy:
                x1, y1, x2, y2 = box
                px1 = max(0, int(math.floor((x1 - pad_px) * sx)))
                py1 = max(0, int(math.floor((y1 - pad_px) * sy)))
                px2 = min(sw, int(math.ceil((x2 + pad_px) * sx)))
                py2 = min(sh, int(math.ceil((y2 + pad_px) * sy)))
                if px2 > px1 and py2 > py1:
                    mask[py1:py2, px1:px2] = 0

        return mask

    def estimate(
        self,
        frame: np.ndarray,
        frame_index: int,
        exclude_boxes_xyxy: list[list[float]] | None = None,
    ) -> CMCResult:
        """Estimate affine warp from previous frame to current frame (consecutive only)."""
        small_gray, scale_factor = self._downscale_gray(frame)
        full_shape = frame.shape[:2]

        def _fallback(reason: str, n_feat: int = 0, n_inl: int = 0, ratio: float = 0.0) -> CMCResult:
            self._prev_gray = small_gray
            self._prev_frame_idx = frame_index
            self._prev_scale = scale_factor
            self.stats[f"fallback:{reason}"] += 1
            return CMCResult(
                applied=False,
                reason=reason,
                matrix=_identity_matrix(),
                num_features_tracked=n_feat,
                num_inliers=n_inl,
                inlier_ratio=round(ratio, 4),
            )

        if self._prev_gray is None or self._prev_frame_idx is None:
            return _fallback("first_frame_after_reset")

        if frame_index != self._prev_frame_idx + 1:
            return _fallback("non_consecutive_frame")

        if self._prev_gray.shape != small_gray.shape:
            return _fallback("frame_shape_changed")

        bg_mask = self._build_background_mask(small_gray.shape, full_shape, exclude_boxes_xyxy)
        valid_bg_fraction = float(np.count_nonzero(bg_mask)) / float(bg_mask.size)
        if valid_bg_fraction < 0.05:
            return _fallback("insufficient_background_area")

        prev_pts = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=self.config.cmc_max_features,
            qualityLevel=0.01,
            minDistance=8,
            mask=bg_mask,
        )
        if prev_pts is None or len(prev_pts) < self.config.cmc_min_features:
            count = 0 if prev_pts is None else len(prev_pts)
            return _fallback("too_few_keypoints", n_feat=count)

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray,
            small_gray,
            prev_pts,
            None,
            winSize=(21, 21),
            maxLevel=3,
        )
        if next_pts is None or status is None:
            return _fallback("optical_flow_failed")

        good_mask = status.ravel() == 1
        good_prev = prev_pts[good_mask].reshape(-1, 2)
        good_next = next_pts[good_mask].reshape(-1, 2)
        n_tracked = int(good_prev.shape[0])

        if n_tracked < self.config.cmc_min_features:
            return _fallback("too_few_tracked_features", n_feat=n_tracked)

        affine_small, inliers = cv2.estimateAffinePartial2D(
            good_prev,
            good_next,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.config.cmc_ransac_reproj_thresh,
        )
        if affine_small is None or inliers is None:
            return _fallback("ransac_failed", n_feat=n_tracked)

        n_inliers = int(np.count_nonzero(inliers))
        inlier_ratio = n_inliers / float(n_tracked) if n_tracked > 0 else 0.0
        if (
            n_inliers < self.config.cmc_min_inliers
            or inlier_ratio < self.config.cmc_min_inlier_ratio
        ):
            return _fallback("low_ransac_inliers", n_feat=n_tracked, n_inl=n_inliers, ratio=inlier_ratio)

        # Convert translation from downscaled coords back to full-resolution pixels.
        matrix_full = affine_small.astype(np.float64).copy()
        matrix_full[0, 2] *= scale_factor
        matrix_full[1, 2] *= scale_factor

        valid, v_reason, tx, ty, rot_deg, scale = validate_affine_matrix(
            matrix_full,
            max_translation_px=self.config.cmc_max_translation_px,
            max_rotation_deg=self.config.cmc_max_rotation_deg,
            scale_min=self.config.cmc_scale_min,
            scale_max=self.config.cmc_scale_max,
        )
        if not valid:
            return _fallback(
                f"invalid_affine:{v_reason}",
                n_feat=n_tracked,
                n_inl=n_inliers,
                ratio=inlier_ratio,
            )

        self._prev_gray = small_gray
        self._prev_frame_idx = frame_index
        self._prev_scale = scale_factor
        self.stats["applied"] += 1
        self.tx_history.append(tx)
        self.ty_history.append(ty)

        return CMCResult(
            applied=True,
            reason="ok",
            matrix=matrix_full,
            num_features_tracked=n_tracked,
            num_inliers=n_inliers,
            inlier_ratio=round(inlier_ratio, 4),
            tx_px=round(tx, 3),
            ty_px=round(ty, 3),
            rotation_deg=round(rot_deg, 3),
            scale=round(scale, 4),
        )

    def get_summary_stats(self) -> dict[str, object]:
        total = int(sum(self.stats.values()))
        applied = int(self.stats.get("applied", 0))
        fallbacks = {k.replace("fallback:", ""): int(v) for k, v in self.stats.items() if k.startswith("fallback:")}
        mags = [math.hypot(x, y) for x, y in zip(self.tx_history, self.ty_history, strict=False)]
        return {
            "total_calls": total,
            "applied_count": applied,
            "applied_ratio": round(applied / total, 4) if total > 0 else 0.0,
            "fallback_count": total - applied,
            "fallback_reasons": fallbacks,
            "shift_magnitude_px": {
                "median": round(float(np.median(mags)), 2) if mags else 0.0,
                "p95": round(float(np.percentile(mags, 95)), 2) if mags else 0.0,
                "max": round(float(np.max(mags)), 2) if mags else 0.0,
            },
        }
