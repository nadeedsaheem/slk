"""CLI script for Phase M4.5: OSNet appearance-based player ReID embedding extraction."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from matchvision.classification.reid import (  # noqa: E402
    ReIDConfig,
    ReIDDependencyError,
    extract_reid_embeddings,
)
from matchvision.utils.logging_config import setup_logging  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="extract_reid_embeddings",
        description="M4.5: Extract L2-normalized 512-D OSNet appearance embeddings for M4.1 crops.",
    )
    parser.add_argument("--crops-provenance", required=True, help="Path to M4.1 crops_provenance.jsonl.")
    parser.add_argument("--teams", default=None, help="Optional path to M4.3 team_classifications.jsonl.")
    parser.add_argument(
        "--jersey-reads",
        default=None,
        help="Optional read-only path to M4.4 jersey_reads.jsonl (back-viewpoint hint only).",
    )
    parser.add_argument("--output-dir", required=True, help="Separate M4.5 output directory.")
    parser.add_argument("--model", default="osnet_x1_0", help="OSNet architecture (default: osnet_x1_0).")
    parser.add_argument("--device", default="auto", help="Device: auto, cuda, or cpu.")
    parser.add_argument("--max-crops", type=int, default=12, help="Max crops per tracklet.")
    parser.add_argument("--min-quality", type=float, default=0.15, help="Min crop quality for centroid.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-contact-sheet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logger = setup_logging(level="INFO")

    cfg = ReIDConfig(
        model_name=args.model,
        device=args.device,
        max_crops_per_tracklet=args.max_crops,
        min_crop_quality=args.min_quality,
        batch_size=args.batch_size,
        save_contact_sheet=not args.no_contact_sheet,
    )
    try:
        summary = extract_reid_embeddings(
            crops_provenance_jsonl=args.crops_provenance,
            output_dir=args.output_dir,
            config=cfg,
            team_classifications_jsonl=args.teams,
            jersey_reads_jsonl=args.jersey_reads,
        )
        print(json.dumps(summary, indent=2))
    except (ReIDDependencyError, OSError, ValueError) as exc:
        logger.error("M4.5 ReID extraction failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
