"""CLI script for Milestone 3: ByteTrack short-term multi-object tracking."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from matchvision.config import ConfigError, load_config  # noqa: E402
from matchvision.tracking.runner import run_tracking  # noqa: E402
from matchvision.utils.logging_config import setup_logging  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_tracking",
        description="Run ByteTrack short-term tracking on existing Milestone 2 detections.jsonl.",
    )
    parser.add_argument("--detections", required=True, help="Path to M2 detections.jsonl.")
    parser.add_argument(
        "--config",
        default="configs/milestone3_bytetrack_efootball.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument("--output-dir", default=None, help="Override output directory.")
    parser.add_argument("--summary", default=None, help="Optional M2 detection_summary.json.")
    parser.add_argument(
        "--scene-decisions",
        default=None,
        help="Optional M2 frame_scene_decisions.jsonl (enables scene-cut resets).",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Optional M2 preprocess_manifest.json (preserves frame_mapping).",
    )
    parser.add_argument(
        "--video",
        default=None,
        help="Optional normalized 30 FPS video for rendering tracked_preview.mp4.",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=None,
        help="Optional first frame index to track (for apples-to-apples comparisons).",
    )
    parser.add_argument(
        "--end-frame",
        type=int,
        default=None,
        help="Optional last frame index to track (inclusive).",
    )
    parser.add_argument(
        "--prefix",
        default="",
        help="Optional filename prefix for output files (e.g., 'botsort_').",
    )
    parser.add_argument(
        "--video-start-frame",
        type=int,
        default=None,
        help="Start frame index for tracked_preview.mp4 (e.g., 1800 for 1:00 at 30 FPS).",
    )
    parser.add_argument(
        "--video-max-frames",
        type=int,
        default=None,
        help="Maximum number of frames to render into tracked_preview.mp4.",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Skip rendering tracked_preview.mp4.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        if args.start_frame is not None:
            config.tracking.start_frame = args.start_frame
        if args.end_frame is not None:
            config.tracking.end_frame = args.end_frame
        if args.video_start_frame is not None:
            config.tracking.annotated_start_frame = args.video_start_frame
        if args.video_max_frames is not None:
            config.tracking.annotated_max_frames = args.video_max_frames
        if args.no_video:
            config.tracking.save_annotated_video = False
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

    out_dir = Path(args.output_dir) if args.output_dir else Path(config.paths.output_dir)
    try:
        run_tracking(
            detections_jsonl_path=args.detections,
            config=config,
            output_dir=out_dir,
            detection_summary_path=args.summary,
            scene_decisions_path=args.scene_decisions,
            preprocess_manifest_path=args.manifest,
            video_path=args.video,
            render_video=(False if args.no_video else None),
            output_prefix=args.prefix,
        )
    except (OSError, ValueError) as exc:
        logger.error("Tracking failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
