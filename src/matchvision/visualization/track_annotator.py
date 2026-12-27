"""Track visualization renderer with deterministic ID colors and rolling movement trails."""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from matchvision.ingestion.video_reader import VideoReader
from matchvision.tracking.models import FrameTracks, TrackRecord

logger = logging.getLogger("matchvision.visualization.track_annotator")


def track_color_bgr(track_id: int) -> tuple[int, int, int]:
    """Deterministic, high-contrast BGR color derived from `track_id`."""
    hue = int((track_id * 37) % 180)
    hsv_pixel = np.uint8([[[hue, 220, 240]]])
    bgr = cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def draw_tracks_on_frame(
    frame: np.ndarray,
    frame_tracks: FrameTracks,
    trails: dict[int, deque[tuple[int, int]]],
    draw_lost_tracks: bool = False,
) -> np.ndarray:
    """Draw bounding boxes, track IDs, movement trails, and banner onto a copy of frame."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    active_count = 0
    for tr in frame_tracks.tracks:
        if tr.state == "lost" and not draw_lost_tracks:
            continue
        if tr.state == "active":
            active_count += 1

        color = track_color_bgr(tr.track_id)
        x1, y1, x2, y2 = (int(round(v)) for v in tr.xyxy)
        thickness = 1 if tr.state == "lost" else 2
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        label = f"ID:{tr.track_id}"
        if tr.state == "lost":
            label += " [LOST]"
        elif tr.state == "new":
            label += " [NEW]"
        cv2.putText(
            canvas,
            label,
            (x1, max(14, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )

        # Draw rolling movement trail using bounding-box centers.
        pts = trails.get(tr.track_id)
        if pts and len(pts) >= 2:
            arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [arr], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

    banner = (
        f"#{frame_tracks.frame_index} | {frame_tracks.timestamp_sec:06.2f}s | "
        f"{frame_tracks.scene_state} | seg={frame_tracks.scene_segment_id} | "
        f"active={active_count}"
    )
    if frame_tracks.reset_reason:
        banner += f" | RESET:{frame_tracks.reset_reason}"

    cv2.rectangle(canvas, (0, 0), (min(w, 600), 26), (0, 0, 0), -1)
    cv2.putText(
        canvas,
        banner,
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def render_tracked_video(
    video_path: str | Path,
    frame_tracks_by_idx: dict[int, FrameTracks],
    output_path: str | Path,
    start_frame: int = 0,
    max_frames: int | None = 900,
    trail_length: int = 30,
    draw_lost_tracks: bool = False,
) -> Path:
    """Render tracked preview MP4 with IDs, movement trails, and scene/reset banner."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    trails: dict[int, deque[tuple[int, int]]] = defaultdict(
        lambda: deque(maxlen=max(1, trail_length))
    )
    last_segment_id: int | None = None
    frames_written = 0

    with VideoReader(video_path) as reader:
        meta = reader.metadata
        fps = meta.fps if meta.fps > 0 else 30.0
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(target), fourcc, max(1.0, fps), (meta.width, meta.height))
        if not writer.isOpened():
            raise OSError(f"Could not open tracked VideoWriter for: {target}")

        try:
            frame_idx = max(0, int(start_frame))
            first_read = True
            while True:
                if max_frames is not None and frames_written >= max_frames:
                    break
                if first_read and frame_idx > 0:
                    ret, frame = reader.read_frame_at(frame_idx)
                    first_read = False
                else:
                    first_read = False
                    ret, frame = reader.read_next()
                if not ret or frame is None:
                    break

                ft = frame_tracks_by_idx.get(frame_idx)
                if ft is None:
                    frame_idx += 1
                    continue

                if last_segment_id is not None and ft.scene_segment_id != last_segment_id:
                    trails.clear()
                last_segment_id = ft.scene_segment_id

                if trail_length > 0:
                    for tr in ft.tracks:
                        if tr.state == "active" and not tr.is_predicted:
                            cx, cy = (int(round(v)) for v in tr.center_xy)
                            trails[tr.track_id].append((cx, cy))

                annotated = draw_tracks_on_frame(
                    frame=frame,
                    frame_tracks=ft,
                    trails=trails,
                    draw_lost_tracks=draw_lost_tracks,
                )
                writer.write(annotated)
                frames_written += 1
                frame_idx += 1
        finally:
            writer.release()

    logger.info("Wrote %d tracked preview frame(s) to %s", frames_written, target)
    return target
