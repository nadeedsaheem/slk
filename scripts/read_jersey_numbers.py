"""CLI script for Phase M4.4: team-aware jersey number recognition."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from matchvision.classification.jersey_ocr import JerseyOCRConfig, run_jersey_ocr  # noqa: E402
from matchvision.classification.ocr_backend import OCRDependencyError, create_ocr_backend  # noqa: E402
from matchvision.classification.roster import load_roster  # noqa: E402
from matchvision.utils.logging_config import setup_logging  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="read_jersey_numbers",
        description="M4.4: Recognize jersey numbers using modular OCRBackend with team-aware voting.",
    )
    parser.add_argument("--crops-provenance", required=True, help="Path to M4.1 crops_provenance.jsonl.")
    parser.add_argument("--teams", default=None, help="Optional path to M4.3 team_classifications.jsonl.")
    parser.add_argument("--roster", default=None, help="Optional path to match roster JSON.")
    parser.add_argument("--output-dir", required=True, help="Separate M4.4 output directory.")
    parser.add_argument("--backend", default="easyocr", help="OCR backend ('easyocr' or 'paddleocr').")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--max-crops", type=int, default=10)
    parser.add_argument("--no-contact-sheet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logger = setup_logging(level="INFO")

    roster = None
    if args.roster and Path(args.roster).exists():
        roster = load_roster(args.roster, require_verified=False)

    try:
        ocr = create_ocr_backend(backend_name=args.backend, lang="en", use_gpu=not args.cpu, min_confidence=0.25)
        cfg = JerseyOCRConfig(
            max_crops_per_tracklet=args.max_crops,
            save_contact_sheet=not args.no_contact_sheet,
        )
        summary = run_jersey_ocr(
            crops_provenance_jsonl=args.crops_provenance,
            ocr_backend=ocr,
            output_dir=args.output_dir,
            config=cfg,
            team_classifications_jsonl=args.teams,
            roster=roster,
        )
        print(json.dumps(summary, indent=2))
    except (OCRDependencyError, OSError, ValueError) as exc:
        logger.error("Jersey OCR failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
