"""Unit tests for contiguous anomaly segment grouping (Milestone 2.0)."""

from __future__ import annotations

from pathlib import Path

from matchvision.config import MatchVisionConfig
from matchvision.ingestion.frame_extractor import group_contiguous_records
from matchvision.ingestion.inspector import inspect_video
from matchvision.ingestion.models import FrameAnomalyRecord


def test_group_contiguous_records_merges_consecutive_and_splits_gaps() -> None:
    records = [
        FrameAnomalyRecord(0, 0.0, "suspicious", ["very_dark"]),
        FrameAnomalyRecord(1, 0.1, "suspicious", ["very_dark", "low_variance"]),
        FrameAnomalyRecord(2, 0.2, "suspicious", ["very_dark"]),
        # Gap at frame 3
        FrameAnomalyRecord(4, 0.4, "suspicious", ["very_bright"]),
        # Category change at frame 5
        FrameAnomalyRecord(5, 0.5, "corrupted", ["decode_failure"]),
    ]

    segments = group_contiguous_records(records, fps=10.0)
    assert len(segments) == 3

    assert segments[0].start_frame == 0
    assert segments[0].end_frame == 2
    assert segments[0].frame_count == 3
    assert segments[0].start_sec == 0.0
    assert segments[0].end_sec == 0.2
    assert segments[0].category == "suspicious"
    assert segments[0].reasons == ["low_variance", "very_dark"]

    assert segments[1].start_frame == 4
    assert segments[1].end_frame == 4
    assert segments[1].frame_count == 1
    assert segments[1].category == "suspicious"

    assert segments[2].start_frame == 5
    assert segments[2].end_frame == 5
    assert segments[2].category == "corrupted"


def test_inspector_report_includes_contiguous_segments(
    sample_video_path: Path,
    tmp_path: Path,
) -> None:
    cfg = MatchVisionConfig()
    cfg.sampling.num_frames = 4
    cfg.sampling.save_frames = False
    cfg.quality_checks.scan_all_frames = True
    cfg.contact_sheet.enabled = False

    report = inspect_video(sample_video_path, config=cfg, output_dir=tmp_path / "out")
    payload = report.to_dict()

    assert payload["summary"]["suspicious_segments_count"] == 2
    assert payload["summary"]["failed_segments_count"] == 0
    assert len(payload["suspicious_segments"]) == 2
    assert payload["suspicious_segments"][0]["start_frame"] == 0
    assert payload["suspicious_segments"][0]["end_frame"] == 1
    assert payload["suspicious_segments"][1]["start_frame"] == 19
    assert payload["suspicious_segments"][1]["end_frame"] == 19
