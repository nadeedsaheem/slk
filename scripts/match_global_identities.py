"""CLI script for Phase M4.6: constrained global identity matching & LocalFileIdentityStore."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from matchvision.classification.global_matcher import (  # noqa: E402
    GlobalMatcherConfig,
    run_global_identity_matching,
)
from matchvision.classification.roster import load_roster  # noqa: E402
from matchvision.utils.logging_config import setup_logging  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="match_global_identities",
        description="M4.6: Run constrained multi-cue global player identity matching (no floating label deps).",
    )
    parser.add_argument("--tracklets", required=True, help="Path to M4.1 tracklets.jsonl.")
    parser.add_argument("--teams", required=True, help="Path to M4.3 team_classifications.jsonl.")
    parser.add_argument("--jersey-reads", required=True, help="Path to M4.4 jersey_reads.jsonl.")
    parser.add_argument("--reid-npz", required=True, help="Path to M4.5 tracklet_embeddings.npz.")
    parser.add_argument(
        "--crops-provenance",
        default=None,
        help="Optional read-only path to M4.1 crops_provenance.jsonl for border/overlap contamination checks.",
    )
    parser.add_argument("--roster", default=None, help="Optional path to match roster JSON.")
    parser.add_argument("--output-dir", required=True, help="Separate M4.6 output directory.")
    parser.add_argument("--min-gap-frames", type=int, default=1)
    parser.add_argument("--min-z-score", type=float, default=1.25)
    parser.add_argument("--min-margin", type=float, default=0.008)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logger = setup_logging(level="INFO")

    roster = None
    if args.roster and Path(args.roster).exists():
        roster = load_roster(args.roster, require_verified=False)

    cfg = GlobalMatcherConfig(
        min_temporal_gap_frames=args.min_gap_frames,
        min_within_team_z_score=args.min_z_score,
        min_rank_margin=args.min_margin,
    )
    try:
        summary = run_global_identity_matching(
            tracklets_jsonl=args.tracklets,
            team_classifications_jsonl=args.teams,
            jersey_reads_jsonl=args.jersey_reads,
            reid_embeddings_npz=args.reid_npz,
            output_dir=args.output_dir,
            config=cfg,
            roster=roster,
            crops_provenance_jsonl=args.crops_provenance,
        )
        print(json.dumps(summary, indent=2))
    except (OSError, ValueError) as exc:
        logger.error("M4.6 global identity matching failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
