"""Configurable frame sampling and corruption vs. low-information quality checks."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from matchvision.config import QualityChecksConfig, SamplingConfig
from matchvision.ingestion.models import FrameAnomalyRecord, FrameSample, FrameSegment
from matchvision.ingestion.video_reader import VideoReader

logger = logging.getLogger("matchvision.ingestion.frame_extractor")


@dataclass
class FrameExtractionResult:
    """Outputs and counters from frame extraction and integrity inspection."""

    sampled_frames: list[FrameSample] = field(default_factory=list)
    failed_frames: list[FrameAnomalyRecord] = field(default_factory=list)
    suspicious_frames: list[FrameAnomalyRecord] = field(default_factory=list)
    failed_segments: list[FrameSegment] = field(default_factory=list)
    suspicious_segments: list[FrameSegment] = field(default_factory=list)
    frames_checked: int = 0
    successfully_decoded_frames: int = 0
    total_failed_frames: int = 0
    total_suspicious_frames: int = 0
    requested_indices: list[int] = field(default_factory=list)
    failed_records_truncated: bool = False
    suspicious_records_truncated: bool = False


def compute_sample_indices(
    frame_count: int,
    fps: float,
    sampling: SamplingConfig,
) -> list[int]:
    """Compute sorted, unique 0-based frame indices according to sampling config."""
    if frame_count <= 0:
        return []

    max_index = frame_count - 1

    if sampling.strategy == "interval":
        step = max(1, sampling.interval_frames)
        return list(range(0, frame_count, step))

    if sampling.strategy == "uniform_count":
        count = min(sampling.num_frames, frame_count)
        if count <= 1:
            return [0]
        raw = np.linspace(0, max_index, num=count, dtype=int)
        return sorted({int(idx) for idx in raw})

    if sampling.strategy == "timestamps":
        if fps <= 0:
            logger.warning("FPS is %.4f; cannot convert timestamps to frame indices.", fps)
            return []
        indices = set()
        for ts in sampling.timestamps_sec:
            idx = int(round(ts * fps))
            if 0 <= idx <= max_index:
                indices.add(idx)
            else:
                logger.warning(
                    "Requested timestamp %.3fs maps to frame %d outside [0, %d]; skipping.",
                    ts,
                    idx,
                    max_index,
                )
        return sorted(indices)

    raise ValueError(f"Unsupported sampling strategy: {sampling.strategy}")


def assess_frame_integrity(
    ret: bool,
    frame: np.ndarray | None,
    expected_shape: tuple[int, int] | None = None,
) -> list[str]:
    """Check whether a frame suffers from an actual decode or structural corruption.

    Returns a list of corruption reasons; an empty list means the frame is valid.
    Low-brightness or flat frames are intentionally NOT treated as corrupted here.
    """
    if not ret or frame is None:
        return ["decode_failure"]
    if not isinstance(frame, np.ndarray):
        return ["invalid_buffer_type"]
    if frame.size == 0:
        return ["empty_frame"]
    if frame.ndim not in (2, 3):
        return [f"invalid_dimensions_{frame.ndim}d"]
    h, w = frame.shape[:2]
    if h == 0 or w == 0:
        return ["zero_spatial_dimension"]
    if expected_shape is not None and (h, w) != expected_shape:
        exp_h, exp_w = expected_shape
        return [f"unexpected_shape_{w}x{h}_expected_{exp_w}x{exp_h}"]
    if np.issubdtype(frame.dtype, np.floating) and not np.isfinite(frame).all():
        return ["non_finite_values"]
    return []


def compute_brightness_stats(frame: np.ndarray) -> tuple[float, float]:
    """Compute (mean, std) luminance statistics using grayscale conversion."""
    if frame.ndim == 3 and frame.shape[2] == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame
    mean_val = float(gray.mean())
    std_val = float(gray.std())
    return mean_val, std_val


def assess_frame_quality(
    mean_brightness: float,
    std_brightness: float,
    thresholds: QualityChecksConfig,
) -> list[str]:
    """Flag validly decoded frames that look suspicious / low-information.

    These frames (e.g., fades to black, white flashes, static slates) are reported
    separately as suspicious and are NOT automatically classified as corrupted.
    """
    reasons: list[str] = []
    if mean_brightness <= thresholds.low_mean_brightness:
        reasons.append("very_dark")
    elif mean_brightness >= thresholds.high_mean_brightness:
        reasons.append("very_bright")
    if std_brightness <= thresholds.low_std_variance:
        reasons.append("low_variance")
    return reasons


def _maybe_resize(frame: np.ndarray, resize_width: int | None) -> np.ndarray:
    """Resize a frame proportionally if resize_width is set and smaller than current width."""
    if resize_width is None:
        return frame
    h, w = frame.shape[:2]
    if w <= resize_width:
        return frame
    scale = resize_width / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (resize_width, new_h), interpolation=cv2.INTER_AREA)


def _record_anomaly(
    target: list[FrameAnomalyRecord],
    record: FrameAnomalyRecord,
    cap: int,
) -> bool:
    """Append anomaly record if under cap. Returns True if truncated."""
    if len(target) < cap:
        target.append(record)
        return False
    return True


def group_contiguous_records(
    records: list[FrameAnomalyRecord],
    fps: float,
) -> list[FrameSegment]:
    """Group consecutive frame anomaly records into contiguous FrameSegments.

    Records are grouped when frame indices are strictly consecutive (`idx == prev + 1`)
    and share the same category. Reasons within a segment are preserved as a sorted
    unique union.
    """
    if not records:
        return []

    ordered = sorted(records, key=lambda r: (r.frame_index, r.category))
    segments: list[FrameSegment] = []

    seg_start = ordered[0].frame_index
    seg_end = ordered[0].frame_index
    seg_category = ordered[0].category
    seg_reasons: set[str] = set(ordered[0].reasons)

    for rec in ordered[1:]:
        if rec.frame_index == seg_end + 1 and rec.category == seg_category:
            seg_end = rec.frame_index
            seg_reasons.update(rec.reasons)
        else:
            segments.append(
                FrameSegment(
                    start_frame=seg_start,
                    end_frame=seg_end,
                    start_sec=_frame_timestamp(seg_start, fps),
                    end_sec=_frame_timestamp(seg_end, fps),
                    frame_count=seg_end - seg_start + 1,
                    category=seg_category,
                    reasons=sorted(seg_reasons),
                )
            )
            seg_start = rec.frame_index
            seg_end = rec.frame_index
            seg_category = rec.category
            seg_reasons = set(rec.reasons)

    segments.append(
        FrameSegment(
            start_frame=seg_start,
            end_frame=seg_end,
            start_sec=_frame_timestamp(seg_start, fps),
            end_sec=_frame_timestamp(seg_end, fps),
            frame_count=seg_end - seg_start + 1,
            category=seg_category,
            reasons=sorted(seg_reasons),
        )
    )
    return segments


def _frame_timestamp(frame_index: int, fps: float) -> float | None:
    if fps <= 0:
        return None
    return round(frame_index / fps, 4)


def extract_and_check_frames(
    reader: VideoReader,
    sampling: SamplingConfig,
    quality: QualityChecksConfig,
) -> FrameExtractionResult:
    """Extract sampled frames and detect corrupted vs. suspicious frames.

    When `quality.scan_all_frames` is True, reads sequentially through every frame
    in the video for thorough integrity verification while keeping only requested
    sample frames in memory. Otherwise, seeks directly to sampled indices.
    """
    meta = reader.metadata
    sample_indices = compute_sample_indices(meta.frame_count, meta.fps, sampling)
    sample_set = set(sample_indices)
    expected_shape: tuple[int, int] | None = (
        (meta.height, meta.width) if meta.width > 0 and meta.height > 0 else None
    )

    result = FrameExtractionResult(requested_indices=sample_indices)

    if quality.scan_all_frames:
        logger.info("Scanning all frames sequentially (estimated total: %d).", meta.frame_count)
        frame_idx = 0
        # Stop only once EOF is reached AND we haven't missed expected frames.
        while True:
            ret, frame = reader.read_next()
            if not ret and frame_idx >= meta.frame_count and meta.frame_count > 0:
                break
            if not ret and meta.frame_count <= 0:
                break

            result.frames_checked += 1
            ts = _frame_timestamp(frame_idx, meta.fps)
            corrupt_reasons = assess_frame_integrity(ret, frame, expected_shape=expected_shape)

            if corrupt_reasons:
                result.total_failed_frames += 1
                truncated = _record_anomaly(
                    result.failed_frames,
                    FrameAnomalyRecord(
                        frame_index=frame_idx,
                        timestamp_sec=ts,
                        category="corrupted",
                        reasons=corrupt_reasons,
                    ),
                    quality.max_recorded_anomalies,
                )
                result.failed_records_truncated = result.failed_records_truncated or truncated
                frame_idx += 1
                # Guard against infinite loop if container reports inflated frame count past EOF.
                if not ret and frame_idx >= meta.frame_count:
                    break
                continue

            assert frame is not None
            result.successfully_decoded_frames += 1
            mean_b, std_b = compute_brightness_stats(frame)
            susp_reasons = assess_frame_quality(mean_b, std_b, quality)

            if susp_reasons:
                result.total_suspicious_frames += 1
                truncated = _record_anomaly(
                    result.suspicious_frames,
                    FrameAnomalyRecord(
                        frame_index=frame_idx,
                        timestamp_sec=ts,
                        category="suspicious",
                        reasons=susp_reasons,
                        mean_brightness=round(mean_b, 3),
                        std_brightness=round(std_b, 3),
                    ),
                    quality.max_recorded_anomalies,
                )
                result.suspicious_records_truncated = (
                    result.suspicious_records_truncated or truncated
                )

            if frame_idx in sample_set:
                processed = _maybe_resize(frame, sampling.resize_width)
                result.sampled_frames.append(
                    FrameSample(
                        frame_index=frame_idx,
                        timestamp_sec=ts if ts is not None else 0.0,
                        image=processed,
                        mean_brightness=round(mean_b, 3),
                        std_brightness=round(std_b, 3),
                        is_suspicious=bool(susp_reasons),
                        suspicion_reasons=susp_reasons,
                    )
                )

            frame_idx += 1
    else:
        logger.info("Inspecting %d sampled frames (seek mode).", len(sample_indices))
        for frame_idx in sample_indices:
            ret, frame = reader.read_frame_at(frame_idx)
            result.frames_checked += 1
            ts = _frame_timestamp(frame_idx, meta.fps)
            corrupt_reasons = assess_frame_integrity(ret, frame, expected_shape=expected_shape)

            if corrupt_reasons:
                result.total_failed_frames += 1
                truncated = _record_anomaly(
                    result.failed_frames,
                    FrameAnomalyRecord(
                        frame_index=frame_idx,
                        timestamp_sec=ts,
                        category="corrupted",
                        reasons=corrupt_reasons,
                    ),
                    quality.max_recorded_anomalies,
                )
                result.failed_records_truncated = result.failed_records_truncated or truncated
                continue

            assert frame is not None
            result.successfully_decoded_frames += 1
            mean_b, std_b = compute_brightness_stats(frame)
            susp_reasons = assess_frame_quality(mean_b, std_b, quality)

            if susp_reasons:
                result.total_suspicious_frames += 1
                truncated = _record_anomaly(
                    result.suspicious_frames,
                    FrameAnomalyRecord(
                        frame_index=frame_idx,
                        timestamp_sec=ts,
                        category="suspicious",
                        reasons=susp_reasons,
                        mean_brightness=round(mean_b, 3),
                        std_brightness=round(std_b, 3),
                    ),
                    quality.max_recorded_anomalies,
                )
                result.suspicious_records_truncated = (
                    result.suspicious_records_truncated or truncated
                )

            processed = _maybe_resize(frame, sampling.resize_width)
            result.sampled_frames.append(
                FrameSample(
                    frame_index=frame_idx,
                    timestamp_sec=ts if ts is not None else 0.0,
                    image=processed,
                    mean_brightness=round(mean_b, 3),
                    std_brightness=round(std_b, 3),
                    is_suspicious=bool(susp_reasons),
                    suspicion_reasons=susp_reasons,
                )
            )

    result.failed_segments = group_contiguous_records(result.failed_frames, meta.fps)
    result.suspicious_segments = group_contiguous_records(result.suspicious_frames, meta.fps)

    logger.info(
        "Checked %d frame(s): %d decoded, %d failed (corrupted), %d suspicious, %d sampled.",
        result.frames_checked,
        result.successfully_decoded_frames,
        result.total_failed_frames,
        result.total_suspicious_frames,
        len(result.sampled_frames),
    )
    return result
