"""CLI script for Milestone 2.3: pretrained YOLO detection + preview annotation."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from matchvision.config import ConfigError, load_config  # noqa: E402
from matchvision.detection.detector import DetectionDependencyError  # noqa: E402
from matchvision.detection.runner import run_detection  # noqa: E402
from matchvision.utils.logging_config import setup_logging  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_detection",
        description="Run pretrained YOLO11 detection (person, sports_ball) on preprocessed video.",
    )
    parser.add_argument("--video", required=True, help="Path to normalized MP4 video.")
    parser.add_argument(
        "--config",
        default="configs/milestone2_efootball.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument("--output-dir", default=None, help="Override output directory.")
    parser.add_argument(
        "--scene-decisions",
        default=None,
        help="Optional path to frame_scene_decisions.jsonl from Stage 2.2.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override YOLO model weights (e.g., yolo11n.pt, yolo11s.pt, yolo11m.pt).",
    )
    parser.add_argument("--imgsz", type=int, default=None, help="Override inference image size.")
    parser.add_argument("--conf", type=float, default=None, help="Override confidence threshold.")
    parser.add_argument("--stride", type=int, default=None, help="Override frame stride.")
    parser.add_argument(
        "--no-annotated-video",
        action="store_true",
        help="Skip rendering annotated_preview.mp4.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        if args.model is not None:
            config.detection.model_name = args.model
        if args.imgsz is not None:
            config.detection.imgsz = args.imgsz
        if args.conf is not None:
            config.detection.conf_threshold = args.conf
        if args.stride is not None:
            config.detection.frame_stride = args.stride
        if args.no_annotated_video:
            config.detection.save_annotated_video = False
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

    out_dir = Path(args.output_dir) if args.output_dir else Path(config.paths.output_dir) / "detection"
    try:
        run_detection(
            video_path=args.video,
            config=config,
            output_dir=out_dir,
            scene_decisions_path=args.scene_decisions,
        )
    except (DetectionDependencyError, OSError, ValueError) as exc:
        logger.error("Detection failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
