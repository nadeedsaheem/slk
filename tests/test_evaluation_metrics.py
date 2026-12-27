"""Unit tests for Milestone 2.4 detection evaluation metrics and domain separation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from matchvision.config import EvaluationConfig
from matchvision.evaluation.evaluator import (
    evaluate_detection_run,
    load_ground_truth_json,
    load_ground_truth_yolo_dir,
)
from matchvision.evaluation.metrics import (
    compute_iou,
    evaluate_class_detections,
    summarize_count_distribution,
)


def test_compute_iou_exact() -> None:
    assert compute_iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert compute_iou([0, 0, 10, 10], [20, 20, 30, 30]) == pytest.approx(0.0)
    # Overlap = 5x10=50, union = 100+100-50 = 150 -> 1/3
    assert compute_iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1.0 / 3.0)


def test_evaluate_class_detections_precision_recall_f1_ap() -> None:
    gt = {0: [[0, 0, 10, 10], [50, 50, 60, 60]]}
    preds = {
        0: [
            ([0, 0, 10, 10], 0.95),    # TP
            ([100, 100, 110, 110], 0.8),  # FP
            ([50, 50, 60, 60], 0.6),   # TP
        ]
    }
    res = evaluate_class_detections(gt, preds, iou_threshold=0.5)
    assert res["tp"] == 2
    assert res["fp"] == 1
    assert res["fn"] == 0
    assert res["precision"] == pytest.approx(2 / 3, abs=1e-3)
    assert res["recall"] == pytest.approx(1.0, abs=1e-3)
    assert res["f1"] == pytest.approx(0.8, abs=1e-3)
    assert res["ap"] > 0.8


def test_summarize_count_distribution() -> None:
    stats = summarize_count_distribution([5, 12, 14, 15, 30], expected_min=8, expected_max=26)
    assert stats["min"] == 5
    assert stats["max"] == 30
    assert stats["below_expected_count"] == 1
    assert stats["above_expected_count"] == 1


def test_load_ground_truth_yolo_dir(tmp_path: Path) -> None:
    (tmp_path / "frame_000010.txt").write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    gt = load_ground_truth_yolo_dir(
        tmp_path, frame_width=100, frame_height=100, class_map={0: "person"}
    )
    assert 10 in gt
    box = gt[10]["person"][0]
    assert box == pytest.approx([40.0, 30.0, 60.0, 70.0])


def test_evaluate_detection_run_with_gt_and_domain_guard(tmp_path: Path) -> None:
    det_file = tmp_path / "detections.jsonl"
    det_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "frame_index": 0,
                        "domain": "efootball",
                        "scene_state": "active_gameplay",
                        "skipped": False,
                        "detections": [
                            {
                                "xyxy": [10, 10, 30, 50],
                                "confidence": 0.9,
                                "class_id": 0,
                                "class_name": "person",
                                "filtered_by_hud": False,
                            }
                        ],
                    }
                )
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    gt_file = tmp_path / "gt.json"
    gt_file.write_text(
        json.dumps(
            {
                "frames": [
                    {
                        "frame_index": 0,
                        "boxes": [{"xyxy": [10, 10, 30, 50], "class_name": "person"}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    report = evaluate_detection_run(
        detections_jsonl_path=det_file,
        summary_json_path=None,
        config=EvaluationConfig(domain="efootball"),
        output_path=tmp_path / "eval.json",
        ground_truth=load_ground_truth_json(gt_file),
    )
    assert report["domain"] == "efootball"
    assert report["ground_truth_evaluated"] is True
    assert report["accuracy_metrics"]["map_at_iou"] == pytest.approx(1.0)

    # Blending real_broadcast config against efootball detections must fail loudly.
    with pytest.raises(ValueError, match="Domain mismatch"):
        evaluate_detection_run(
            detections_jsonl_path=det_file,
            summary_json_path=None,
            config=EvaluationConfig(domain="real_broadcast"),
            output_path=tmp_path / "bad_eval.json",
        )
