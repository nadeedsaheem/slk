"""CLI script for Milestone 2.1/2.2: CFR normalization + gameplay scene filtering."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from matchvision.config import ConfigError, load_config  # noqa: E402
from matchvision.preprocessing.normalizer import PreprocessingError, normalize_video  # noqa: E402
from matchvision.preprocessing.scene_filter import analyze_gameplay_scenes  # noqa: E402
from matchvision.utils.logging_config import setup_logging  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="preprocess_video",
        description="Normalize video frame rate (when needed) and classify gameplay scenes.",
    )
    parser.add_argument("--video", required=True, help="Path to source input video.")
    parser.add_argument(
        "--config",
        default="configs/milestone2_efootball.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument("--output-dir", default=None, help="Override output directory.")
    parser.add_argument("--target-fps", type=float, default=None, help="Override target FPS.")
    parser.add_argument(
        "--skip-normalize",
        action="store_true",
        help="Skip CFR normalization step and run scene filtering on the input video directly.",
    )
    parser.add_argument(
        "--skip-scene-filter",
        action="store_true",
        help="Skip gameplay scene filtering step.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = parser_args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        if parser_args.target_fps is not None:
            config.preprocessing.target_fps = parser_args.target_fps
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
    working_video = Path(args.video)

    try:
        if not args.skip_normalize:
            manifest = normalize_video(
                working_video,
                output_dir=out_dir / "preprocess",
                config=config.preprocessing,
            )
            working_video = Path(manifest.output_video)
        if not args.skip_scene_filter and config.scene_filter.enabled:
            analyze_gameplay_scenes(
                working_video,
                output_dir=out_dir / "scene_filter",
                config=config.scene_filter,
            )
    except (PreprocessingError, OSError, ValueError) as exc:
        logger.error("Preprocessing failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
