"""Unit tests for Stage 2 tracking runner: sorting, single-reset boundaries, JSONL/CSV."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from matchvision.config import MatchVisionConfig
from matchvision.tracking.runner import load_detections_sorted, run_tracking


def _write_out_of_order_detections(path: Path) -> None:
    """Write synthetic detections intentionally out of order (simulating batched M2 runner)."""
    rows = [
        # Frames 0, 1 active
        {
            "frame_index": 0,
            "timestamp_sec": 0.0,
            "scene_state": "active_gameplay",
            "skipped": False,
            "detections": [
                {"xyxy": [10, 10, 30, 50], "confidence": 0.9, "class_name": "person", "filtered_by_hud": False},
                # Ball must be ignored in M3 person tracking
                {"xyxy": [50, 50, 58, 58], "confidence": 0.8, "class_name": "sports_ball", "filtered_by_hud": False},
                # HUD-filtered detection must be ignored by default
                {"xyxy": [1, 1, 8, 8], "confidence": 0.9, "class_name": "person", "filtered_by_hud": True},
            ],
        },
        # Out-of-order skipped segment (frames 2, 3, 4) written BEFORE frame 1!
        {"frame_index": 2, "timestamp_sec": 0.2, "scene_state": "non_gameplay", "skipped": True, "detections": []},
        {"frame_index": 3, "timestamp_sec": 0.3, "scene_state": "non_gameplay", "skipped": True, "detections": []},
        {"frame_index": 4, "timestamp_sec": 0.4, "scene_state": "non_gameplay", "skipped": True, "detections": []},
        {
            "frame_index": 1,
            "timestamp_sec": 0.1,
            "scene_state": "active_gameplay",
            "skipped": False,
            "detections": [
                {"xyxy": [12, 10, 32, 50], "confidence": 0.9, "class_name": "person", "filtered_by_hud": False}
            ],
        },
        # Resume after skipped gap at frame 5, 6
        {
            "frame_index": 5,
            "timestamp_sec": 0.5,
            "scene_state": "active_gameplay",
            "skipped": False,
            "detections": [
                {"xyxy": [12, 10, 32, 50], "confidence": 0.9, "class_name": "person", "filtered_by_hud": False}
            ],
        },
        {
            "frame_index": 6,
            "timestamp_sec": 0.6,
            "scene_state": "active_gameplay",
            "skipped": False,
            "detections": [
                {"xyxy": [14, 10, 34, 50], "confidence": 0.9, "class_name": "person", "filtered_by_hud": False}
            ],
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_load_detections_sorted_does_not_modify_source(tmp_path: Path) -> None:
    det_path = tmp_path / "detections.jsonl"
    _write_out_of_order_detections(det_path)
    original_text = det_path.read_text(encoding="utf-8")

    sorted_rows = load_detections_sorted(det_path)
    assert [r["frame_index"] for r in sorted_rows] == [0, 1, 2, 3, 4, 5, 6]
    assert det_path.read_text(encoding="utf-8") == original_text


def test_runner_resets_once_per_skipped_segment_and_keeps_unique_ids(tmp_path: Path) -> None:
    det_path = tmp_path / "detections.jsonl"
    _write_out_of_order_detections(det_path)

    cfg = MatchVisionConfig()
    cfg.evaluation.domain = "efootball"
    cfg.tracking.min_hits = 1
    cfg.tracking.track_buffer_sec = 1.0
    cfg.tracking.save_annotated_video = False

    out_dir = tmp_path / "trk_out"
    summary = run_tracking(det_path, config=cfg, output_dir=out_dir)

    assert summary.total_frames_in_output == 7
    assert summary.frames_tracked == 4
    assert summary.frames_skipped == 3
    # Reset ONLY ONCE on entering frames 2..4, NOT 3 times!
    assert summary.resets_by_reason == {"skipped_gap": 1}
    assert summary.scene_segments_count == 2
    # Globally unique IDs across the reset (ID 1 before gap, ID 2 after gap).
    assert summary.total_unique_track_ids == 2

    lines = [
        json.loads(line)
        for line in (out_dir / "tracks.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [l["frame_index"] for l in lines] == [0, 1, 2, 3, 4, 5, 6]
    assert lines[2]["reset_reason"] == "skipped_gap"
    assert lines[3]["reset_reason"] is None
    assert lines[4]["reset_reason"] is None
    assert lines[0]["tracks"][0]["track_id"] == 1
    assert lines[5]["tracks"][0]["track_id"] == 2
    # Ball and HUD-filtered detections excluded from tracks
    assert all(t["class_name"] == "person" for l in lines for t in l["tracks"])

    with (out_dir / "trajectories.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    assert rows[0]["track_id"] == "1"
    assert rows[2]["track_id"] == "2"


def test_runner_resets_when_max_uncertain_duration_exceeded(tmp_path: Path) -> None:
    det_path = tmp_path / "detections.jsonl"
    rows = [
        {
            "frame_index": 0,
            "timestamp_sec": 0.0,
            "scene_state": "active_gameplay",
            "skipped": False,
            "detections": [{"xyxy": [10, 10, 30, 50], "confidence": 0.9, "class_name": "person"}],
        },
        {
            "frame_index": 1,
            "timestamp_sec": 0.5,
            "scene_state": "uncertain",
            "skipped": False,
            "detections": [{"xyxy": [10, 10, 30, 50], "confidence": 0.9, "class_name": "person"}],
        },
        {
            "frame_index": 2,
            "timestamp_sec": 3.0,  # exceeds max_uncertain_duration_sec=2.0
            "scene_state": "uncertain",
            "skipped": False,
            "detections": [{"xyxy": [10, 10, 30, 50], "confidence": 0.9, "class_name": "person"}],
        },
    ]
    det_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    cfg = MatchVisionConfig()
    cfg.tracking.min_hits = 1
    cfg.tracking.max_uncertain_duration_sec = 2.0
    cfg.tracking.max_frame_gap = 5
    cfg.tracking.save_annotated_video = False

    out_dir = tmp_path / "uncertain_out"
    summary = run_tracking(det_path, config=cfg, output_dir=out_dir)
    assert summary.resets_by_reason == {"max_uncertain_exceeded": 1}
