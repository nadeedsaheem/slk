"""Unit tests for Stage 3 track visualization and movement trails."""

from __future__ import annotations

import json
from pathlib import Path

from matchvision.config import MatchVisionConfig
from matchvision.tracking.runner import run_tracking
from matchvision.visualization.track_annotator import track_color_bgr


def test_track_color_bgr_is_deterministic() -> None:
    c1 = track_color_bgr(7)
    c2 = track_color_bgr(7)
    assert c1 == c2
    assert len(c1) == 3
    assert all(0 <= ch <= 255 for ch in c1)


def test_runner_renders_tracked_preview_video_with_trails(
    clean_video_path: Path,
    tmp_path: Path,
) -> None:
    det_path = tmp_path / "detections.jsonl"
    rows = []
    for i in range(12):
        # Move person horizontally across 160x90 synthetic video
        x1 = 20.0 + i * 4.0
        rows.append(
            {
                "frame_index": i,
                "timestamp_sec": round(i / 6.0, 4),
                "scene_state": "active_gameplay",
                "skipped": False,
                "detections": [
                    {
                        "xyxy": [x1, 20.0, x1 + 20.0, 65.0],
                        "confidence": 0.9,
                        "class_name": "person",
                        "filtered_by_hud": False,
                    }
                ],
            }
        )
    det_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    cfg = MatchVisionConfig()
    cfg.tracking.min_hits = 1
    cfg.tracking.save_annotated_video = True
    cfg.tracking.annotated_max_frames = 10
    cfg.tracking.trail_length = 6

    out_dir = tmp_path / "viz_out"
    summary = run_tracking(
        detections_jsonl_path=det_path,
        config=cfg,
        output_dir=out_dir,
        video_path=clean_video_path,
        render_video=True,
    )

    video_out = out_dir / "tracked_preview.mp4"
    assert video_out.exists()
    assert video_out.stat().st_size > 0
    assert summary.output_paths["annotated_video"] == str(video_out)
