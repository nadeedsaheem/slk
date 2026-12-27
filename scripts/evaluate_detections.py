"""CLI script for Milestone 2.4: evaluate detections (runtime + optional ground truth)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from matchvision.config import ConfigError, load_config  # noqa: E402
from matchvision.evaluation.evaluator import (  # noqa: E402
    evaluate_detection_run,
    load_ground_truth_json,
    load_ground_truth_yolo_dir,
)
from matchvision.utils.logging_config import setup_logging  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evaluate_detections",
        description="Evaluate detection outputs with separate eFootball vs. real_broadcast tags.",
    )
    parser.add_argument("--detections", required=True, help="Path to detections.jsonl.")
    parser.add_argument("--summary", default=None, help="Optional path to detection_summary.json.")
    parser.add_argument(
        "--config",
        default="configs/milestone2_efootball.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output path for evaluation_report.json.",
    )
    parser.add_argument("--gt-json", default=None, help="Optional manual ground-truth JSON file.")
    parser.add_argument(
        "--gt-yolo-dir",
        default=None,
        help="Optional directory of manual YOLO-format .txt label files.",
    )
    parser.add_argument("--frame-width", type=int, default=None, help="Required with --gt-yolo-dir.")
    parser.add_argument(
        "--frame-height", type=int, default=None, help="Required with --gt-yolo-dir."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        config.validate()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    logger = setup_logging(
        level=config.logging.level,
        log_to_file=config.logging.log_to_file,
        log_dir=config.paths.log_dir,
        log_filename=config.logging.log_filename,
    )

    gt = None
    try:
        if args.gt_json:
            gt = load_ground_truth_json(args.gt_json)
        elif args.gt_yolo_dir:
            if not args.frame_width or not args.frame_height:
                raise ValueError("--frame-width and --frame-height are required with --gt-yolo-dir.")
            gt = load_ground_truth_yolo_dir(
                args.gt_yolo_dir,
                frame_width=args.frame_width,
                frame_height=args.frame_height,
                class_map=config.detection.class_map,
            )

        out_path = (
            Path(args.output)
            if args.output
            else Path(args.detections).parent / "evaluation_report.json"
        )
        evaluate_detection_run(
            detections_jsonl_path=args.detections,
            summary_json_path=args.summary,
            config=config.evaluation,
            output_path=out_path,
            ground_truth=gt,
        )
    except (OSError, ValueError) as exc:
        logger.error("Evaluation failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
