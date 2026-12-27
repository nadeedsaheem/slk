"""Shared pytest fixtures generating tiny synthetic MP4 videos in temp directories."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

# Ensure `src/` is importable even if package is not installed editable yet.
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


def _write_synthetic_video(
    path: Path,
    frames: list[np.ndarray],
    fps: float = 10.0,
) -> Path:
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    if not writer.isOpened():
        pytest.skip("OpenCV mp4v VideoWriter is unavailable in this environment.")
    for frame in frames:
        writer.write(frame)
    writer.release()
    return path


def _make_textured_frame(width: int, height: int, seed: int) -> np.ndarray:
    """Create a synthetic green-pitch-like frame with moderate texture and brightness."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = (40, 120, 40)  # BGR pitch green
    # Draw moving white marker bar so consecutive frames differ and have variance.
    x = (seed * 12) % max(1, width - 20)
    cv2.rectangle(frame, (x, 10), (x + 16, height - 10), (240, 240, 240), -1)
    cv2.line(frame, (0, height // 2), (width, height // 2), (255, 255, 255), 1)
    return frame


@pytest.fixture()
def sample_video_path(tmp_path: Path) -> Path:
    """Create a 20-frame 160x90 synthetic MP4 at 10 FPS with normal + low-info frames."""
    frames: list[np.ndarray] = []
    for i in range(20):
        if i in (0, 1):
            # Solid black frames -> suspicious (low-info), NOT corrupted.
            frames.append(np.zeros((90, 160, 3), dtype=np.uint8))
        elif i == 19:
            # Solid white frame -> suspicious (very_bright + low_variance), NOT corrupted.
            frames.append(np.full((90, 160, 3), 255, dtype=np.uint8))
        else:
            frames.append(_make_textured_frame(160, 90, seed=i))

    return _write_synthetic_video(tmp_path / "synthetic_match.mp4", frames, fps=10.0)


@pytest.fixture()
def clean_video_path(tmp_path: Path) -> Path:
    """Create a 12-frame 160x90 synthetic MP4 with only normal textured frames."""
    frames = [_make_textured_frame(160, 90, seed=i) for i in range(12)]
    return _write_synthetic_video(tmp_path / "clean_match.mp4", frames, fps=6.0)
