"""OpenCV bounding-box and HUD mask overlay renderer for Milestone 2 previews."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from matchvision.config import HudMaskRegion
from matchvision.detection.models import Detection

logger = logging.getLogger("matchvision.visualization.annotator")

CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "person": (60, 220, 60),
    "sports_ball": (0, 215, 255),
}
HUD_FILTERED_COLOR_BGR = (120, 120, 120)
HUD_ZONE_COLOR_BGR = (0, 140, 255)


def draw_annotations(
    frame: np.ndarray,
    detections: list[Detection],
    frame_index: int,
    timestamp_sec: float,
    scene_state: str,
    hud_masks: list[HudMaskRegion] | None = None,
    draw_hud_masks: bool = False,
) -> np.ndarray:
    """Draw detections, optional HUD mask zones, and frame metadata onto a copy of frame."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    if draw_hud_masks and hud_masks:
        overlay = canvas.copy()
        for mask in hud_masks:
            x1, y1, x2, y2 = mask.box_norm
            pt1 = (int(round(x1 * w)), int(round(y1 * h)))
            pt2 = (int(round(x2 * w)), int(round(y2 * h)))
            cv2.rectangle(overlay, pt1, pt2, HUD_ZONE_COLOR_BGR, -1)
            cv2.rectangle(canvas, pt1, pt2, HUD_ZONE_COLOR_BGR, 1)
            cv2.putText(
                canvas,
                f"HUD:{mask.name}",
                (pt1[0] + 4, pt1[1] + 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                HUD_ZONE_COLOR_BGR,
                1,
                cv2.LINE_AA,
            )
        cv2.addWeighted(overlay, 0.14, canvas, 0.86, 0, canvas)

    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det.xyxy)
        if det.filtered_by_hud:
            color = HUD_FILTERED_COLOR_BGR
            label = f"{det.class_name} {det.confidence:.2f} [HUD]"
        else:
            color = CLASS_COLORS_BGR.get(det.class_name, (255, 180, 0))
            label = f"{det.class_name} {det.confidence:.2f}"

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            canvas,
            label,
            (x1, max(14, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    banner = f"#{frame_index} | {timestamp_sec:06.2f}s | {scene_state}"
    cv2.rectangle(canvas, (0, 0), (min(w, 420), 24), (0, 0, 0), -1)
    cv2.putText(
        canvas,
        banner,
        (8, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


class AnnotatedVideoWriter:
    """Thin context-managed wrapper around `cv2.VideoWriter` for preview MP4s."""

    def __init__(self, output_path: str | Path, fps: float, width: int, height: int) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(self.output_path), fourcc, max(1.0, fps), (width, height))
        if not self._writer.isOpened():
            raise OSError(f"Could not open annotated VideoWriter for: {self.output_path}")
        self.frames_written = 0

    def write(self, frame: np.ndarray) -> None:
        self._writer.write(frame)
        self.frames_written += 1

    def close(self) -> None:
        self._writer.release()
        logger.info("Wrote %d annotated frame(s) to %s", self.frames_written, self.output_path)

    def __enter__(self) -> AnnotatedVideoWriter:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()
