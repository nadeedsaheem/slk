"""BoT-SORT short-term tracker: ByteTrack association + Camera Motion Compensation (CMC).

Extends the ByteTrack baseline with sparse optical-flow affine CMC on strictly
consecutive normalized video frames (never across gaps, resets, or scene cuts).
Preserves ByteTracker completely unchanged for apples-to-apples comparisons.
"""

from __future__ import annotations

import numpy as np

from matchvision.config import HudMaskRegion, TrackingConfig
from matchvision.tracking.bytetrack import ByteTracker
from matchvision.tracking.cmc import CMCResult, SparseOpticalFlowCMC, apply_affine_to_box_xyxy
from matchvision.tracking.kalman import xyxy_to_cxcywh
from matchvision.tracking.models import TrackRecord


class BoTSORTTracker(ByteTracker):
    """ByteTrack-style two-stage tracker augmented with background-masked affine CMC."""

    def __init__(
        self,
        config: TrackingConfig,
        fps: float,
        hud_masks: list[HudMaskRegion] | None = None,
    ) -> None:
        super().__init__(config=config, fps=fps)
        self.cmc: SparseOpticalFlowCMC | None = (
            SparseOpticalFlowCMC(config=config, hud_masks=hud_masks)
            if config.cmc_enabled
            else None
        )
        self.last_cmc_result: CMCResult | None = None

    def reset(self) -> int:
        """Reset active/lost tracks AND clear CMC previous-frame state."""
        if self.cmc is not None:
            self.cmc.reset()
        self.last_cmc_result = None
        return super().reset()

    def _apply_cmc_to_tracks(self, matrix: np.ndarray) -> None:
        """Warp every active/lost Kalman box state by the validated camera affine matrix."""
        rot_scale = matrix[:2, :2]
        for track in self._tracks:
            warped_xyxy = apply_affine_to_box_xyxy(track.kalman.xyxy, matrix)
            track.kalman.mean[:4] = xyxy_to_cxcywh(warped_xyxy)
            # Rotate velocity vector to match camera rotation/scale.
            vel = track.kalman.mean[4:6]
            track.kalman.mean[4:6] = rot_scale @ vel

    def update(
        self,
        detections: list[dict],
        frame_index: int,
        timestamp_sec: float,
        scene_segment_id: int,
        allow_new_tracks: bool = True,
        include_lost: bool = True,
        frame: np.ndarray | None = None,
    ) -> list[TrackRecord]:
        """Run optional CMC warp (consecutive normalized frame only), then ByteTrack update."""
        if self.cmc is not None and frame is not None and self._tracks:
            exclude_boxes = [list(d["xyxy"]) for d in detections]
            cmc_res = self.cmc.estimate(
                frame=frame,
                frame_index=frame_index,
                exclude_boxes_xyxy=exclude_boxes,
            )
            self.last_cmc_result = cmc_res
            if cmc_res.applied:
                self._apply_cmc_to_tracks(cmc_res.matrix)
        elif self.cmc is not None and frame is not None:
            # Prime previous-frame buffer even before first track exists, without warping.
            exclude_boxes = [list(d["xyxy"]) for d in detections]
            self.last_cmc_result = self.cmc.estimate(
                frame=frame,
                frame_index=frame_index,
                exclude_boxes_xyxy=exclude_boxes,
            )

        return super().update(
            detections=detections,
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            scene_segment_id=scene_segment_id,
            allow_new_tracks=allow_new_tracks,
            include_lost=include_lost,
        )

    def get_cmc_summary(self) -> dict[str, object] | None:
        if self.cmc is None:
            return None
        return self.cmc.get_summary_stats()
