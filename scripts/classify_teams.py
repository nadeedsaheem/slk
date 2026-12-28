"""CLI script for Phase M4.3: general broadcast-ready team classification."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from matchvision.classification.team_classifier import (  # noqa: E402
    TeamClassifierConfig,
    run_team_classification,
)
from matchvision.utils.logging_config import setup_logging  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="classify_teams",
        description="M4.3: Unsupervised grass-safe torso team classification with outlier rejection.",
    )
    parser.add_argument("--crops-provenance", required=True, help="Path to M4.1 crops_provenance.jsonl.")
    parser.add_argument("--tracklets", default=None, help="Optional path to M4.1 tracklets.jsonl.")
    parser.add_argument("--output-dir", required=True, help="Separate M4.3 output directory.")
    parser.add_argument("--no-contact-sheet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(level="INFO")
    cfg = TeamClassifierConfig()
    summary = run_team_classification(
        crops_provenance_jsonl=args.crops_provenance,
        output_dir=args.output_dir,
        config=cfg,
        tracklets_jsonl_path=args.tracklets,
        save_contact_sheet=not args.no_contact_sheet,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
