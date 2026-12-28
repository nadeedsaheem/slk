"""CLI script for Phase M4.1: validate roster, build tracklets, and extract quality-ranked crops.

All M2 and M3 inputs are opened strictly read-only. Outputs are written to a separate
M4 directory (`--output-dir`).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import yaml

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from matchvision.classification.crop_extractor import extract_tracklet_crops  # noqa: E402
from matchvision.classification.models import CropQualityConfig  # noqa: E402
from matchvision.classification.roster import load_roster  # noqa: E402
from matchvision.classification.tracklets import (  # noqa: E402
    build_tracklets_from_jsonl,
    summarize_tracklets,
)
from matchvision.config import HudMaskRegion  # noqa: E402
from matchvision.utils.logging_config import setup_logging  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_tracklets",
        description="M4.1: Build tracklets from BoT-SORT output and extract quality-ranked crops.",
    )
    parser.add_argument(
        "--tracks",
        required=True,
        help="Path to read-only M3 BoT-SORT tracks.jsonl (e.g., botsort_tracks.jsonl).",
    )
    parser.add_argument(
        "--config",
        default="configs/milestone4_efootball.yaml",
        help="Path to M4.1 YAML configuration.",
    )
    parser.add_argument(
        "--roster",
        default=None,
        help="Optional override path to match roster JSON.",
    )
    parser.add_argument(
        "--video",
        default=None,
        help="Optional path to ORIGINAL normalized video (never annotated preview) for crop extraction.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Separate output directory for M4.1 artifacts.",
    )
    parser.add_argument(
        "--no-save-crops",
        action="store_true",
        help="Run crop QA scoring and provenance JSONL without writing JPEG files.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logger = setup_logging(level="INFO")

    cfg_path = Path(args.config)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Validate roster (template allowed in M4.1, never flagged as verified GT).
    roster_path = args.roster or raw.get("roster_path")
    roster_summary: dict | None = None
    if roster_path:
        roster = load_roster(roster_path, require_verified=False)
        roster_summary = {
            "roster_path": str(roster_path),
            "match_id": roster.match_id,
            "domain": roster.domain,
            "is_template": roster.is_template,
            "verification_status": roster.verification_status,
            "teams_count": len(roster.teams),
            "players_count": len(roster.players),
            "timeline_events_count": len(roster.timeline_events),
        }
        logger.info(
            "Loaded roster '%s' (is_template=%s, players=%d)",
            roster.match_id,
            roster.is_template,
            len(roster.players),
        )

    # 2. Build tracklets keyed strictly by (scene_segment_id, track_id).
    trk_raw = raw.get("tracklets", {})
    tracklets, ignored_short, peer_boxes = build_tracklets_from_jsonl(
        tracks_jsonl_path=args.tracks,
        min_tracklet_frames=int(trk_raw.get("min_tracklet_frames", 6)),
        allowed_classes=set(trk_raw.get("allowed_classes", ["person"])),
        include_predicted=bool(trk_raw.get("include_predicted", False)),
    )

    tracklets_jsonl = out_dir / "tracklets.jsonl"
    with tracklets_jsonl.open("w", encoding="utf-8") as fh:
        for t in tracklets:
            fh.write(json.dumps(t.to_summary_dict()) + "\n")

    ignored_path = out_dir / "ignored_short_tracklets.json"
    ignored_path.write_text(json.dumps(ignored_short, indent=2), encoding="utf-8")

    # 3. Optional crop extraction (requires ORIGINAL normalized video).
    crop_summary: dict | None = None
    if args.video:
        qa_raw = raw.get("crop_qa", {})
        qa_cfg = CropQualityConfig(
            min_width_px=int(qa_raw.get("min_width_px", 16)),
            min_height_px=int(qa_raw.get("min_height_px", 36)),
            min_laplacian_var=float(qa_raw.get("min_laplacian_var", 25.0)),
            blur_norm_ref=float(qa_raw.get("blur_norm_ref", 200.0)),
            border_margin_px=int(qa_raw.get("border_margin_px", 2)),
            max_peer_overlap_iou=float(qa_raw.get("max_peer_overlap_iou", 0.45)),
            max_hud_ioa=float(qa_raw.get("max_hud_ioa", 0.35)),
            crop_padding_ratio=float(qa_raw.get("crop_padding_ratio", 0.05)),
            max_crops_per_tracklet=int(qa_raw.get("max_crops_per_tracklet", 12)),
            temporal_bins=int(qa_raw.get("temporal_bins", 4)),
            save_crops=not args.no_save_crops and bool(qa_raw.get("save_crops", True)),
            jpeg_quality=int(qa_raw.get("jpeg_quality", 92)),
        )
        hud_masks = [
            HudMaskRegion(name=str(m["name"]), box_norm=tuple(float(v) for v in m["box_norm"]))
            for m in raw.get("hud_masks", []) or []
        ]
        crop_summary = extract_tracklet_crops(
            video_path=args.video,
            tracklets=tracklets,
            peer_boxes_by_frame=peer_boxes,
            output_dir=out_dir,
            config=qa_cfg,
            hud_masks=hud_masks,
            candidates_per_tracklet=int(qa_raw.get("candidates_per_tracklet", 24)),
        )
    else:
        logger.info("No --video supplied; skipped crop extraction (tracklets built cleanly).")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "domain": raw.get("domain", "efootball"),
        "source_tracks_jsonl": str(Path(args.tracks).resolve()),
        "roster": roster_summary,
        "tracklet_summary": summarize_tracklets(tracklets, ignored_short),
        "crop_summary": crop_summary,
        "output_paths": {
            "output_dir": str(out_dir),
            "tracklets_jsonl": str(tracklets_jsonl),
            "ignored_short_tracklets_json": str(ignored_path),
            "crops_summary_json": str(out_dir / "crops_summary.json") if crop_summary else None,
            "crops_provenance_jsonl": str(out_dir / "crops_provenance.jsonl") if crop_summary else None,
        },
    }
    report_path = out_dir / "m4_1_summary.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("M4.1 complete. Summary written to %s", report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
