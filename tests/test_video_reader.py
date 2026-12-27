"""Unit tests for VideoReader metadata extraction and error handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from matchvision.ingestion.video_reader import VideoReader, VideoReadError


def test_reads_valid_video_metadata(clean_video_path: Path) -> None:
    with VideoReader(clean_video_path) as reader:
        assert reader.is_open
        meta = reader.metadata
        assert meta.file_name == "clean_match.mp4"
        assert meta.width == 160
        assert meta.height == 90
        assert meta.frame_count == 12
        assert meta.fps == pytest.approx(6.0, abs=0.1)
        assert meta.duration_sec == pytest.approx(2.0, abs=0.1)
        assert meta.aspect_ratio == pytest.approx(160 / 90, abs=0.01)
        assert meta.file_size_bytes > 0
    assert not reader.is_open


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(VideoReadError, match="not found"):
        with VideoReader(tmp_path / "missing.mp4"):
            pass


def test_corrupted_non_video_file_raises(tmp_path: Path) -> None:
    fake = tmp_path / "corrupt.mp4"
    fake.write_bytes(b"not a real video stream")
    with pytest.raises(VideoReadError, match="could not open"):
        with VideoReader(fake):
            pass


def test_strict_mp4_rejects_other_extension(tmp_path: Path) -> None:
    other = tmp_path / "clip.avi"
    other.write_bytes(b"placeholder")
    with pytest.raises(VideoReadError, match="Expected an MP4"):
        with VideoReader(other, strict_mp4=True):
            pass
