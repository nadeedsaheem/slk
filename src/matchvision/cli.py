"""Command-line interface for SLK MatchVision Milestone 1 video inspection."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from matchvision.config import ConfigError, load_config
from matchvision.ingestion.inspector import inspect_video
from matchvision.ingestion.video_reader import VideoReadError
from matchvision.utils.logging_config import setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="inspect_video",
        description=(
            "SLK MatchVision (Milestone 1): Inspect a football video, extract sampled frames, "
            "generate a contact sheet, and write a JSON inspection report."
        ),
    )
    parser.add_argument(
        "--video",
        required=True,
        help="Path to the input video file (MP4 recommended).",
    )
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to YAML configuration file (default: configs/default.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override output directory from the config file.",
    )
    parser.add_argument(
        "--strategy",
        choices=["interval", "uniform_count", "timestamps"],
        default=None,
        help="Override sampling strategy.",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=None,
        help="Override sampling.num_frames (for uniform_count strategy).",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=None,
        help="Override sampling.interval_frames (for interval strategy).",
    )
    parser.add_argument(
        "--scan-all",
        action="store_true",
        help="Scan every frame sequentially for full corruption checking.",
    )
    parser.add_argument(
        "--no-save-frames",
        action="store_true",
        help="Do not save individual extracted frame images to disk.",
    )
    parser.add_argument(
        "--no-contact-sheet",
        action="store_true",
        help="Skip generating the contact sheet image.",
    )
    parser.add_argument(
        "--strict-mp4",
        action="store_true",
        help="Reject input files whose extension is not .mp4.",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default=None,
        help="Override logging level.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        if args.strategy is not None:
            config.sampling.strategy = args.strategy
        if args.num_frames is not None:
            config.sampling.num_frames = args.num_frames
        if args.interval is not None:
            config.sampling.interval_frames = args.interval
        if args.scan_all:
            config.quality_checks.scan_all_frames = True
        if args.no_save_frames:
            config.sampling.save_frames = False
        if args.no_contact_sheet:
            config.contact_sheet.enabled = False
        if args.log_level is not None:
            config.logging.level = args.log_level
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

    try:
        report = inspect_video(
            video_path=Path(args.video),
            config=config,
            output_dir=args.output_dir,
            strict_mp4=args.strict_mp4,
        )
    except (VideoReadError, OSError, ValueError) as exc:
        logger.error("Video inspection failed: %s", exc)
        return 1
    except Exception:
        logger.exception("Unexpected error during video inspection.")
        return 1

    s = report.summary
    logger.info(
        "Summary | Checked=%d | Decoded=%d | Failed(corrupted)=%d | Suspicious=%d | Sampled=%d | "
        "Time=%.2fs",
        s["frames_checked"],
        s["successfully_decoded_frames"],
        s["failed_frames_count"],
        s["suspicious_frames_count"],
        s["sampled_frames_count"],
        report.processing_time_sec,
    )
    if report.warnings:
        for warning in report.warnings:
            logger.warning("Report warning: %s", warning)

    logging.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
