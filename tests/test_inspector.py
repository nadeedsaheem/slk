"""End-to-end unit tests for the inspection orchestrator, contact sheet, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

from matchvision.cli import main as cli_main
from matchvision.config import MatchVisionConfig
from matchvision.ingestion.inspector import inspect_video


def test_inspect_video_outputs_complete_report_and_contact_sheet(
    sample_video_path: Path,
    tmp_path: Path,
) -> None:
    cfg = MatchVisionConfig()
    cfg.sampling.strategy = "uniform_count"
    cfg.sampling.num_frames = 6
    cfg.sampling.save_frames = True
    cfg.quality_checks.scan_all_frames = True
    cfg.contact_sheet.enabled = True
    cfg.contact_sheet.columns = 3
    cfg.contact_sheet.tile_width = 160

    out_dir = tmp_path / "inspection_out"
    report = inspect_video(sample_video_path, config=cfg, output_dir=out_dir)

    report_path = out_dir / "inspection_report.json"
    cs_path = out_dir / "contact_sheet.jpg"
    frames_dir = out_dir / "frames"

    assert report_path.exists()
    assert cs_path.exists()
    assert frames_dir.exists()

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["processing_time_sec"] >= 0.0
    assert payload["video_metadata"]["file_name"] == "synthetic_match.mp4"
    assert payload["summary"]["successfully_decoded_frames"] == 20
    assert payload["summary"]["failed_frames_count"] == 0
    assert payload["summary"]["suspicious_frames_count"] == 3
    assert payload["summary"]["has_corrupted_frames"] is False
    assert payload["summary"]["has_suspicious_frames"] is True
    assert payload["sampling"]["strategy"] == "uniform_count"
    assert len(payload["sampling"]["sampled_frame_indices"]) == 6
    assert payload["output_paths"]["report_json"] == str(report_path)
    assert payload["output_paths"]["contact_sheet"] == str(cs_path)
    assert len(payload["output_paths"]["saved_frame_files"]) == 6
    assert len(report.suspicious_frames) == 3
    assert len(report.failed_frames) == 0


def test_cli_runs_cleanly_with_overrides(clean_video_path: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_out"
    exit_code = cli_main(
        [
            "--video",
            str(clean_video_path),
            "--config",
            str(Path(__file__).resolve().parent.parent / "configs" / "default.yaml"),
            "--output-dir",
            str(out_dir),
            "--strategy",
            "interval",
            "--interval",
            "4",
            "--no-save-frames",
        ]
    )
    assert exit_code == 0
    report = json.loads((out_dir / "inspection_report.json").read_text(encoding="utf-8"))
    assert report["sampling"]["strategy"] == "interval"
    assert report["sampling"]["sampled_frame_indices"] == [0, 4, 8]
    assert report["output_paths"]["saved_frame_files"] == []
    assert (out_dir / "contact_sheet.jpg").exists()


def test_cli_returns_nonzero_on_missing_video(tmp_path: Path) -> None:
    exit_code = cli_main(
        [
            "--video",
            str(tmp_path / "missing.mp4"),
            "--config",
            str(Path(__file__).resolve().parent.parent / "configs" / "default.yaml"),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert exit_code == 1
