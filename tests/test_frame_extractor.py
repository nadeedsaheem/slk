"""Unit tests for frame sampling and corruption vs. suspicious frame checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from matchvision.config import QualityChecksConfig, SamplingConfig
from matchvision.ingestion.frame_extractor import (
    assess_frame_integrity,
    assess_frame_quality,
    compute_brightness_stats,
    compute_sample_indices,
    extract_and_check_frames,
)
from matchvision.ingestion.video_reader import VideoReader


def test_compute_sample_indices_interval() -> None:
    cfg = SamplingConfig(strategy="interval", interval_frames=5)
    assert compute_sample_indices(frame_count=20, fps=10.0, sampling=cfg) == [0, 5, 10, 15]


def test_compute_sample_indices_uniform_count() -> None:
    cfg = SamplingConfig(strategy="uniform_count", num_frames=5)
    indices = compute_sample_indices(frame_count=20, fps=10.0, sampling=cfg)
    assert indices[0] == 0
    assert indices[-1] == 19
    assert len(indices) == 5


def test_compute_sample_indices_timestamps() -> None:
    cfg = SamplingConfig(strategy="timestamps", timestamps_sec=[0.0, 0.5, 1.5, 99.0])
    assert compute_sample_indices(frame_count=20, fps=10.0, sampling=cfg) == [0, 5, 15]


def test_black_frame_is_not_classified_as_corrupted() -> None:
    black = np.zeros((90, 160, 3), dtype=np.uint8)
    assert assess_frame_integrity(True, black, expected_shape=(90, 160)) == []

    mean_b, std_b = compute_brightness_stats(black)
    reasons = assess_frame_quality(mean_b, std_b, QualityChecksConfig())
    assert "very_dark" in reasons
    assert "low_variance" in reasons


def test_assess_frame_integrity_detects_real_corruption() -> None:
    assert "decode_failure" in assess_frame_integrity(False, None)
    assert "empty_frame" in assess_frame_integrity(True, np.array([], dtype=np.uint8))
    wrong_shape = np.zeros((50, 50, 3), dtype=np.uint8)
    assert any(
        r.startswith("unexpected_shape_")
        for r in assess_frame_integrity(True, wrong_shape, expected_shape=(90, 160))
    )
    nan_frame = np.full((10, 10, 3), np.nan, dtype=np.float32)
    assert "non_finite_values" in assess_frame_integrity(True, nan_frame)


def test_scan_all_frames_separates_suspicious_from_corrupted(sample_video_path: Path) -> None:
    sampling = SamplingConfig(strategy="uniform_count", num_frames=6, save_frames=False)
    quality = QualityChecksConfig(scan_all_frames=True)

    with VideoReader(sample_video_path) as reader:
        result = extract_and_check_frames(reader, sampling, quality)

    assert result.frames_checked == 20
    assert result.successfully_decoded_frames == 20
    assert result.total_failed_frames == 0
    # Frames 0, 1 (solid black) and 19 (solid white) are suspicious, NOT corrupted.
    assert result.total_suspicious_frames == 3
    assert {r.frame_index for r in result.suspicious_frames} == {0, 1, 19}
    assert all(r.category == "suspicious" for r in result.suspicious_frames)
    assert len(result.sampled_frames) == 6
