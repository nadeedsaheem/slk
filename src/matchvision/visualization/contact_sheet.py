"""Contact sheet generator for visual inspection of sampled video frames."""

from __future__ import annotations

import logging
import math
from pathlib import Path

import cv2
import numpy as np

from matchvision.config import ContactSheetConfig
from matchvision.ingestion.models import FrameSample

logger = logging.getLogger("matchvision.visualization.contact_sheet")


def _format_timestamp(seconds: float) -> str:
    minutes, secs = divmod(max(0.0, seconds), 60.0)
    hours, minutes = divmod(int(minutes), 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:05.2f}"
    return f"{minutes:02d}:{secs:05.2f}"


def _resize_to_tile(image: np.ndarray, tile_width: int, tile_height: int) -> np.ndarray:
    """Resize an image preserving aspect ratio, letterboxed onto a tile canvas."""
    h, w = image.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((tile_height, tile_width, 3), dtype=np.uint8)

    scale = min(tile_width / float(w), tile_height / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    if resized.ndim == 2:
        resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)

    tile = np.zeros((tile_height, tile_width, 3), dtype=np.uint8)
    y_off = (tile_height - new_h) // 2
    x_off = (tile_width - new_w) // 2
    tile[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return tile


def build_contact_sheet(
    samples: list[FrameSample],
    config: ContactSheetConfig,
) -> np.ndarray:
    """Build a BGR grid image summarizing the sampled frames."""
    if not samples:
        raise ValueError("Cannot build a contact sheet with zero sampled frames.")

    first_h, first_w = samples[0].image.shape[:2]
    aspect = (first_h / float(first_w)) if first_w > 0 else (9.0 / 16.0)
    tile_w = config.tile_width
    tile_h = max(16, int(round(tile_w * aspect)))

    cols = min(config.columns, len(samples))
    rows = math.ceil(len(samples) / cols)
    pad = config.padding

    sheet_w = cols * tile_w + (cols + 1) * pad
    sheet_h = rows * tile_h + (rows + 1) * pad

    bg = tuple(int(c) for c in config.background_color)
    canvas = np.full((sheet_h, sheet_w, 3), bg, dtype=np.uint8)

    for idx, sample in enumerate(samples):
        row = idx // cols
        col = idx % cols
        x = pad + col * (tile_w + pad)
        y = pad + row * (tile_h + pad)

        tile = _resize_to_tile(sample.image, tile_w, tile_h)

        if config.overlay_text:
            label = f"#{sample.frame_index}  {_format_timestamp(sample.timestamp_sec)}"
            if sample.is_suspicious:
                label += " [LOW-INFO]"
            # Draw subtle dark banner behind label for legibility across bright/dark scenes.
            overlay = tile.copy()
            banner_h = min(24, tile_h)
            cv2.rectangle(overlay, (0, 0), (tile_w, banner_h), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.55, tile, 0.45, 0, tile)
            text_color = (0, 215, 255) if sample.is_suspicious else (255, 255, 255)
            cv2.putText(
                tile,
                label,
                (6, 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                text_color,
                1,
                cv2.LINE_AA,
            )

        canvas[y : y + tile_h, x : x + tile_w] = tile

    return canvas


def save_contact_sheet(
    samples: list[FrameSample],
    config: ContactSheetConfig,
    output_path: str | Path,
) -> Path:
    """Render and write a contact sheet image to `output_path`."""
    sheet = build_contact_sheet(samples, config)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    ext = target.suffix.lower()
    params: list[int] = []
    if ext in {".jpg", ".jpeg"}:
        params = [cv2.IMWRITE_JPEG_QUALITY, int(config.jpeg_quality)]

    ok = cv2.imwrite(str(target), sheet, params)
    if not ok:
        raise OSError(f"Failed to write contact sheet image to: {target}")

    logger.info("Saved contact sheet (%dx%d) to %s", sheet.shape[1], sheet.shape[0], target)
    return target
