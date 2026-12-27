"""Unit tests for Milestone 2.1 frame-rate probing and CFR normalization."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from matchvision.config import PreprocessingConfig
from matchvision.preprocessing.models import FrameRateProbeResult
from matchvision.preprocessing.normalizer import (
    PreprocessingError,
    analyze_pts_deltas,
    build_ffmpeg_cfr_command,
    map_processed_to_source_frame,
    normalize_video,
    should_normalize_video,
)


def test_analyze_pts_deltas_detects_cfr_and_vfr() -> None:
    cfr_pts = [i * (1.0 / 30.0) for i in range(60)]
    _, _, jitter_cfr, is_vfr_cfr = analyze_pts_deltas(cfr_pts, jitter_threshold_ratio=0.05)
    assert is_vfr_cfr is False
    assert jitter_cfr is not None and jitter_cfr < 0.01

    vfr_pts = [0.0]
    for i in range(40):
        dt = 0.016 if i % 2 == 0 else 0.033
        vfr_pts.append(vfr_pts[-1] + dt)
    _, _, jitter_vfr, is_vfr = analyze_pts_deltas(vfr_pts, jitter_threshold_ratio=0.05)
    assert is_vfr is True
    assert jitter_vfr is not None and jitter_vfr > 0.2


def test_header_mismatch_alone_does_not_force_vfr_when_pts_is_constant() -> None:
    probe = FrameRateProbeResult(
        r_frame_rate=60.0,
        avg_frame_rate=30.0,
        header_rate_mismatch=True,
        pts_samples_count=100,
        median_pts_delta_sec=0.0333,
        pts_delta_std_sec=0.0001,
        pts_jitter_ratio=0.003,
        is_vfr_confirmed=False,
        probe_method="ffprobe_pts_and_headers",
    )
    cfg = PreprocessingConfig(target_fps=30.0, fps_tolerance=0.25)
    needs, reason = should_normalize_video(source_fps=30.0, probe=probe, config=cfg)
    assert needs is False
    assert reason == "already_matches_target_cfr"


def test_should_normalize_when_vfr_confirmed() -> None:
    probe = FrameRateProbeResult(
        r_frame_rate=30.0,
        avg_frame_rate=30.0,
        header_rate_mismatch=False,
        pts_samples_count=100,
        median_pts_delta_sec=0.017,
        pts_delta_std_sec=0.005,
        pts_jitter_ratio=0.29,
        is_vfr_confirmed=True,
        probe_method="ffprobe_pts_and_headers",
    )
    needs, reason = should_normalize_video(30.0, probe, PreprocessingConfig(target_fps=30.0))
    assert needs is True
    assert reason == "vfr_confirmed_by_pts_jitter"


def test_build_ffmpeg_cfr_command_preserves_source_and_flags() -> None:
    cmd = build_ffmpeg_cfr_command(
        Path("in.mp4"),
        Path("out_30fps_cfr.mp4"),
        PreprocessingConfig(target_fps=30.0, crf=18, preset="fast", strip_audio=True),
    )
    assert "-vsync" in cmd and "cfr" in cmd
    assert "-r" in cmd and "30" in cmd
    assert "-an" in cmd
    assert cmd[-1] == "out_30fps_cfr.mp4"


def test_map_processed_to_source_frame() -> None:
    src_idx, ts = map_processed_to_source_frame(
        processed_frame_index=30,
        source_fps=60.0,
        output_fps=30.0,
        source_frame_count=600,
    )
    assert ts == 1.0
    assert src_idx == 60


def test_normalize_video_skips_when_already_matching_cfr(
    clean_video_path: Path,
    tmp_path: Path,
) -> None:
    cfg = PreprocessingConfig(target_fps=6.0, fps_tolerance=0.25)
    with patch("matchvision.preprocessing.normalizer.shutil.which", return_value=None):
        manifest = normalize_video(clean_video_path, tmp_path / "prep_out", cfg)

    assert manifest.conversion_performed is False
    assert manifest.output_video == str(clean_video_path.resolve())
    assert manifest.frame_mapping["identity_mapping"] is True
    assert (tmp_path / "prep_out" / "preprocess_manifest.json").exists()


def test_normalize_video_raises_clearly_if_ffmpeg_missing_when_needed(
    clean_video_path: Path,
    tmp_path: Path,
) -> None:
    cfg = PreprocessingConfig(target_fps=30.0)
    with patch("matchvision.preprocessing.normalizer.shutil.which", return_value=None):
        with pytest.raises(PreprocessingError, match="ffmpeg"):
            normalize_video(clean_video_path, tmp_path / "prep_out", cfg)


def test_normalize_video_invokes_ffmpeg_mocked(
    clean_video_path: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "prep_out"
    expected_out = out_dir / "clean_match_30fps_cfr.mp4"

    def _fake_run(cmd: list[str], capture_output: bool, text: bool, check: bool) -> MagicMock:
        # Simulate ffmpeg creating the output file by copying input bytes.
        expected_out.write_bytes(clean_video_path.read_bytes())
        return MagicMock(returncode=0, stdout="", stderr="")

    with (
        patch(
            "matchvision.preprocessing.normalizer.shutil.which",
            side_effect=lambda name: name if name == "ffmpeg" else None,
        ),
        patch("matchvision.preprocessing.normalizer.subprocess.run", side_effect=_fake_run),
    ):
        manifest = normalize_video(clean_video_path, out_dir, PreprocessingConfig(target_fps=30.0))

    assert manifest.conversion_performed is True
    assert Path(manifest.output_video) == expected_out.resolve()
    assert (out_dir / "preprocess_manifest.json").exists()
