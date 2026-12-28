"""CLI script to generate ByteTrack vs. BoT-SORT diagnostic comparison JSON."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from matchvision.tracking.comparison import generate_tracker_comparison  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="compare_trackers",
        description="Compare ByteTrack and BoT-SORT ground-truth-free continuity diagnostics.",
    )
    parser.add_argument("--bytetrack-tracks", required=True)
    parser.add_argument("--bytetrack-summary", required=True)
    parser.add_argument("--botsort-tracks", required=True)
    parser.add_argument("--botsort-summary", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--start-frame", type=int, default=1800)
    parser.add_argument("--end-frame", type=int, default=2699)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = generate_tracker_comparison(
        bytetrack_tracks_jsonl=args.bytetrack_tracks,
        bytetrack_summary_json=args.bytetrack_summary,
        botsort_tracks_jsonl=args.botsort_tracks,
        botsort_summary_json=args.botsort_summary,
        output_path=args.output,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
