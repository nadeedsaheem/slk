"""Detection evaluator supporting runtime stats, manual GT loading, and domain isolation."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from matchvision.config import EvaluationConfig
from matchvision.evaluation.metrics import (
    evaluate_class_detections,
    summarize_count_distribution,
)

logger = logging.getLogger("matchvision.evaluation.evaluator")


def load_ground_truth_json(gt_path: str | Path) -> dict[int, dict[str, list[list[float]]]]:
    """Load manual ground-truth annotations from a JSON file.

    Expected schema:
    {
      "frames": [
        {
          "frame_index": 0,
          "boxes": [{"xyxy": [x1, y1, x2, y2], "class_name": "person"}]
        }
      ]
    }
    """
    path = Path(gt_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    gt: dict[int, dict[str, list[list[float]]]] = {}
    for frame in data.get("frames", []):
        fidx = int(frame["frame_index"])
        per_class: dict[str, list[list[float]]] = {}
        for box in frame.get("boxes", []):
            cname = str(box["class_name"])
            xyxy = [float(v) for v in box["xyxy"]]
            per_class.setdefault(cname, []).append(xyxy)
        gt[fidx] = per_class
    return gt


def load_ground_truth_yolo_dir(
    labels_dir: str | Path,
    frame_width: int,
    frame_height: int,
    class_map: dict[int, str],
) -> dict[int, dict[str, list[list[float]]]]:
    """Load manual YOLO-format `.txt` labels named like `frame_000123.txt`."""
    directory = Path(labels_dir)
    gt: dict[int, dict[str, list[list[float]]]] = {}
    for txt in sorted(directory.glob("*.txt")):
        digits = "".join(ch for ch in txt.stem if ch.isdigit())
        if not digits:
            continue
        fidx = int(digits)
        per_class: dict[str, list[list[float]]] = {}
        for raw_line in txt.read_text(encoding="utf-8").splitlines():
            parts = raw_line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            class_name = class_map.get(cls_id)
            if class_name is None:
                continue
            cx, cy, bw, bh = (float(v) for v in parts[1:5])
            x1 = (cx - bw / 2.0) * frame_width
            y1 = (cy - bh / 2.0) * frame_height
            x2 = (cx + bw / 2.0) * frame_width
            y2 = (cy + bh / 2.0) * frame_height
            per_class.setdefault(class_name, []).append([x1, y1, x2, y2])
        gt[fidx] = per_class
    return gt


def evaluate_detection_run(
    detections_jsonl_path: str | Path,
    summary_json_path: str | Path | None,
    config: EvaluationConfig,
    output_path: str | Path,
    ground_truth: dict[int, dict[str, list[list[float]]]] | None = None,
) -> dict[str, Any]:
    """Evaluate a detection run while strictly separating `efootball` and `real_broadcast`."""
    det_path = Path(detections_jsonl_path)
    summary_data: dict[str, Any] = {}
    if summary_json_path is not None and Path(summary_json_path).exists():
        summary_data = json.loads(Path(summary_json_path).read_text(encoding="utf-8"))
        run_domain = summary_data.get("domain")
        if run_domain is not None and run_domain != config.domain:
            raise ValueError(
                f"Domain mismatch: detection run is '{run_domain}' but evaluation config is "
                f"'{config.domain}'. Keep eFootball and real_broadcast evaluations separate."
            )

    person_counts_active: list[int] = []
    hud_filtered_count = 0
    preds_by_class: dict[str, dict[int, list[tuple[list[float], float]]]] = {}
    domains_seen: set[str] = set()
    total_frames = 0
    processed_frames = 0

    with det_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            total_frames += 1
            if "domain" in item:
                domains_seen.add(str(item["domain"]))
            if item.get("skipped"):
                continue
            processed_frames += 1
            fidx = int(item["frame_index"])
            p_count = 0
            for d in item.get("detections", []):
                if d.get("filtered_by_hud"):
                    hud_filtered_count += 1
                    continue
                cname = str(d["class_name"])
                if cname == "person":
                    p_count += 1
                preds_by_class.setdefault(cname, {}).setdefault(fidx, []).append(
                    ([float(v) for v in d["xyxy"]], float(d["confidence"]))
                )
            if item.get("scene_state") in {"active_gameplay", "unfiltered"}:
                person_counts_active.append(p_count)

    if len(domains_seen) > 1:
        raise ValueError(
            f"Mixed domains detected inside {det_path}: {sorted(domains_seen)}. "
            "Evaluate eFootball and real_broadcast separately."
        )
    if domains_seen and config.domain not in domains_seen:
        found = next(iter(domains_seen))
        raise ValueError(
            f"Domain mismatch: detections are '{found}', config expects '{config.domain}'."
        )

    runtime = {
        "model_name": summary_data.get("model_name"),
        "device": summary_data.get("device"),
        "processing_time_sec": summary_data.get("processing_time_sec"),
        "avg_inference_ms": summary_data.get("avg_inference_ms"),
        "p95_inference_ms": summary_data.get("p95_inference_ms"),
        "model_fps": summary_data.get("model_fps"),
        "effective_fps": summary_data.get("effective_fps"),
    }

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "domain": config.domain,
        "detections_jsonl": str(det_path),
        "frames_in_jsonl": total_frames,
        "frames_processed": processed_frames,
        "hud_filtered_detections_count": hud_filtered_count,
        "runtime": runtime,
        "person_count_distribution_active_gameplay": summarize_count_distribution(
            person_counts_active,
            expected_min=config.expected_min_persons,
            expected_max=config.expected_max_persons,
        ),
        "ground_truth_evaluated": ground_truth is not None,
        "accuracy_metrics": None,
    }

    if ground_truth is not None:
        eval_frames = set(ground_truth.keys())
        gt_by_class: dict[str, dict[int, list[list[float]]]] = {}
        all_classes: set[str] = set()
        for fidx, per_cls in ground_truth.items():
            for cname, boxes in per_cls.items():
                gt_by_class.setdefault(cname, {})[fidx] = boxes
                all_classes.add(cname)

        # Evaluate only on annotated frames so unannotated frames aren't counted as FPs.
        per_class_metrics: dict[str, Any] = {}
        ap50_list: list[float] = []
        map50_95_list: list[float] = []

        for cname in sorted(all_classes):
            filtered_preds = {
                fidx: items
                for fidx, items in preds_by_class.get(cname, {}).items()
                if fidx in eval_frames
            }
            m50 = evaluate_class_detections(
                gt_by_class.get(cname, {}),
                filtered_preds,
                iou_threshold=config.iou_threshold,
            )
            aps = [
                evaluate_class_detections(
                    gt_by_class.get(cname, {}),
                    filtered_preds,
                    iou_threshold=thr,
                )["ap"]
                for thr in config.map_iou_thresholds
            ]
            m50["map50_95"] = round(sum(aps) / len(aps), 4) if aps else 0.0
            per_class_metrics[cname] = m50
            ap50_list.append(m50["ap"])
            map50_95_list.append(m50["map50_95"])

        report["accuracy_metrics"] = {
            "annotated_frames_count": len(eval_frames),
            "iou_threshold": config.iou_threshold,
            "per_class": per_class_metrics,
            "map_at_iou": round(sum(ap50_list) / len(ap50_list), 4) if ap50_list else 0.0,
            "map50_95": round(sum(map50_95_list) / len(map50_95_list), 4) if map50_95_list else 0.0,
        }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    logger.info(
        "Evaluation complete | domain=%s | gt_evaluated=%s | saved=%s",
        config.domain,
        report["ground_truth_evaluated"],
        out_file,
    )
    return report
