"""CLI script for Phase M4.2: isolated eFootball floating name-label OCR helper."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from matchvision.classification.ocr_backend import OCRDependencyError, create_ocr_backend  # noqa: E402
from matchvision.classification.roster import load_roster  # noqa: E402
from matchvision.classification.tracklets import build_tracklets_from_jsonl  # noqa: E402
from matchvision.config import HudMaskRegion  # noqa: E402
from matchvision.efootball.name_label_reader import NameLabelConfig, read_efootball_name_labels  # noqa: E402
from matchvision.utils.logging_config import setup_logging  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="read_efootball_labels",
        description="M4.2 (isolated eFootball helper): OCR floating player-name labels & assist GT.",
    )
    parser.add_argument("--tracks", required=True, help="Read-only M3 BoT-SORT tracks.jsonl.")
    parser.add_argument(
        "--video",
        required=True,
        help="Path to ORIGINAL full-quality normalized video (never annotated preview).",
    )
    parser.add_argument("--output-dir", required=True, help="Separate M4.2 output directory.")
    parser.add_argument("--config", default="configs/milestone4_efootball.yaml")
    parser.add_argument("--roster", default=None, help="Optional roster JSON for fuzzy validation.")
    parser.add_argument("--backend", default="paddleocr", help="OCR backend name (default: paddleocr).")
    parser.add_argument("--cpu", action="store_true", help="Force OCR backend to CPU.")
    parser.add_argument("--stride", type=int, default=5, help="Scan every Nth active frame.")
    parser.add_argument("--start-frame", type=int, default=1800)
    parser.add_argument("--end-frame", type=int, default=2699)
    parser.add_argument("--max-debug-frames", type=int, default=12)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logger = setup_logging(level="INFO")

    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    hud_masks = [
        HudMaskRegion(name=str(m["name"]), box_norm=tuple(float(v) for v in m["box_norm"]))
        for m in raw.get("hud_masks", []) or []
    ]

    roster = None
    roster_path = args.roster or raw.get("roster_path")
    if roster_path and Path(roster_path).exists():
        roster = load_roster(roster_path, require_verified=False)

    trk_raw = raw.get("tracklets", {})
    tracklets, _, _ = build_tracklets_from_jsonl(
        tracks_jsonl_path=args.tracks,
        min_tracklet_frames=int(trk_raw.get("min_tracklet_frames", 6)),
        allowed_classes=set(trk_raw.get("allowed_classes", ["person"])),
        include_predicted=bool(trk_raw.get("include_predicted", False)),
    )

    try:
        ocr = create_ocr_backend(
            backend_name=args.backend,
            lang="en",
            use_gpu=not args.cpu,
            min_confidence=0.35,
        )
        cfg = NameLabelConfig(
            sample_stride=args.stride,
            max_debug_frames=args.max_debug_frames,
        )
        summary = read_efootball_name_labels(
            video_path=args.video,
            tracklets=tracklets,
            ocr_backend=ocr,
            output_dir=args.output_dir,
            config=cfg,
            roster=roster,
            hud_masks=hud_masks,
            start_frame=args.start_frame,
            end_frame=args.end_frame,
        )
        print(json.dumps(summary, indent=2))
    except (OCRDependencyError, OSError, ValueError) as exc:
        logger.error("eFootball name-label reader failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
