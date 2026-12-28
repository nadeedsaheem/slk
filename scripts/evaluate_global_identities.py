"""CLI script for Phase M4.7: global identity evaluation and domain comparison reports."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from matchvision.evaluation.global_id_eval import (  # noqa: E402
    evaluate_global_identities,
    write_domain_comparison_report,
)
from matchvision.utils.logging_config import setup_logging  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="evaluate_global_identities",
        description="M4.7: Evaluate M4.6 global identities strictly against human_verified GT.",
    )
    p.add_argument("--domain", choices=["efootball", "real_broadcast"], required=True)
    p.add_argument("--predictions", required=True, help="Path to M4.6 global_identities.jsonl.")
    p.add_argument("--tracklets", required=True, help="Path to M4.1 tracklets.jsonl.")
    p.add_argument("--gt-json", required=True, help="Path to human-verified evaluation GT JSON.")
    p.add_argument("--review-queue", default=None, help="Optional path to M4.6 review_queue.jsonl.")
    p.add_argument("--roster", default=None, help="Optional path to verified match roster JSON.")
    p.add_argument("--frame-index-space", default="normalized_30fps_cfr")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--non-strict", action="store_true", help="Allow overlap warnings without failing.")
    p.add_argument(
        "--comparison-out",
        default=None,
        help="Optional path to write M4.7.3 comparison markdown alongside other domain report.",
    )
    p.add_argument("--other-report-json", default=None, help="Optional other-domain evaluation_report.json.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logger = setup_logging(level="INFO")
    try:
        report = evaluate_global_identities(
            predictions_jsonl=args.predictions,
            tracklets_jsonl=args.tracklets,
            gt_json=args.gt_json,
            domain=args.domain,
            output_dir=args.output_dir,
            review_queue_jsonl=args.review_queue,
            roster_json=args.roster,
            expected_frame_index_space=args.frame_index_space,
            strict_gt=not args.non_strict,
        )
        if args.comparison_out:
            other = (
                json.loads(Path(args.other_report_json).read_text(encoding="utf-8"))
                if args.other_report_json and Path(args.other_report_json).exists()
                else None
            )
            ef_rep = report if args.domain == "efootball" else other
            rb_rep = report if args.domain == "real_broadcast" else other
            if ef_rep is not None:
                write_domain_comparison_report(ef_rep, rb_rep, args.comparison_out)
        print(json.dumps(report, indent=2))
    except (OSError, ValueError) as exc:
        logger.error("M4.7 evaluation failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
