"""CPU-only unit tests for Milestone 2.3 detection runner, HUD filter, and annotator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from matchvision.config import HudMaskRegion, MatchVisionConfig
from matchvision.detection.models import Detection
from matchvision.detection.runner import run_detection


class _FakeDetector:
    """Mock detector returning one pitch person, one HUD false positive, and one ball."""

    device = "cpu-mock"

    def predict_batch(self, frames: list[np.ndarray]) -> tuple[list[list[Detection]], float]:
        batch: list[list[Detection]] = []
        for _ in frames:
            batch.append(
                [
                    Detection([60.0, 20.0, 85.0, 70.0], 0.91, 0, "person"),
                    # Inside left_joystick mask on 160x90 frame
                    Detection([10.0, 58.0, 30.0, 86.0], 0.65, 0, "person"),
                    Detection([95.0, 42.0, 102.0, 49.0], 0.77, 32, "sports_ball"),
                ]
            )
        return batch, 12.0 * len(frames)


def test_run_detection_preserves_person_label_and_filters_hud(
    clean_video_path: Path,
    tmp_path: Path,
) -> None:
    cfg = MatchVisionConfig()
    cfg.evaluation.domain = "efootball"
    cfg.detection.batch_size = 4
    cfg.detection.save_annotated_video = True
    cfg.detection.annotated_max_frames = 6
    cfg.detection.filter_hud_detections = True
    cfg.scene_filter.hud_masks = [
        HudMaskRegion(name="left_joystick", box_norm=(0.0, 0.6, 0.25, 1.0))
    ]

    decisions_file = tmp_path / "decisions.jsonl"
    with decisions_file.open("w", encoding="utf-8") as fh:
        for i in range(12):
            state = "non_gameplay" if i in (0, 1) else ("uncertain" if i == 2 else "active_gameplay")
            fh.write(json.dumps({"frame_index": i, "state": state}) + "\n")

    out_dir = tmp_path / "det_out"
    summary = run_detection(
        video_path=clean_video_path,
        config=cfg,
        output_dir=out_dir,
        scene_decisions_path=decisions_file,
        detector=_FakeDetector(),
    )

    assert summary.domain == "efootball"
    assert summary.frames_processed == 10  # skips frames 0, 1; keeps uncertain frame 2
    assert summary.frames_skipped_scene_filter == 2
    assert summary.kept_detections_by_class == {"person": 10, "sports_ball": 10}
    assert summary.hud_filtered_detections_count == 10
    assert (out_dir / "detections.jsonl").exists()
    assert (out_dir / "detection_summary.json").exists()
    assert (out_dir / "annotated_preview.mp4").exists()

    lines = [
        json.loads(line)
        for line in (out_dir / "detections.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(lines) == 12
    assert lines[0]["skipped"] is True
    assert lines[2]["scene_state"] == "uncertain"
    assert lines[2]["skipped"] is False
    # Verify person label is NOT relabeled to player and HUD detections are retained with tag.
    names = {d["class_name"] for d in lines[2]["detections"]}
    assert "person" in names and "player" not in names
    assert any(d["filtered_by_hud"] is True for d in lines[2]["detections"])
