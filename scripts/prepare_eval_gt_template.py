"""Generate unverified M4.7 evaluation ground-truth templates (never auto-promotes to human_verified)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="prepare_eval_gt_template",
        description="Create an unverified GT annotation template for M4.7 evaluation.",
    )
    p.add_argument("--domain", choices=["efootball", "real_broadcast"], required=True)
    p.add_argument("--tracklets", required=True, help="Path to M4.1 tracklets.jsonl (read-only).")
    p.add_argument(
        "--assisted-gt",
        default=None,
        help="Optional read-only M4.2 assisted_tracklet_gt.json (efootball only; kept unverified_assisted!).",
    )
    p.add_argument("--frame-index-space", default="normalized_30fps_cfr")
    p.add_argument("--output", required=True, help="Output JSON template path.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tracklets = _read_jsonl(Path(args.tracklets))
    assisted_map: dict[str, dict] = {}
    if args.assisted_gt:
        if args.domain != "efootball":
            raise SystemExit("assisted-gt is allowed only for efootball domain templates.")
        raw = json.loads(Path(args.assisted_gt).read_text(encoding="utf-8"))
        if isinstance(raw, list):
            for item in raw:
                assisted_map[str(item.get("tracklet_id", ""))] = item
        elif isinstance(raw, dict):
            # Support both dict-keyed-by-tracklet and {"tracklets": [...]}
            if "tracklets" in raw and isinstance(raw["tracklets"], list):
                for item in raw["tracklets"]:
                    assisted_map[str(item.get("tracklet_id", ""))] = item
            else:
                for k, v in raw.items():
                    if isinstance(v, dict):
                        assisted_map[str(k)] = v

    annotations = []
    for t in sorted(tracklets, key=lambda r: str(r["tracklet_id"])):
        tid = str(t["tracklet_id"])
        assist = assisted_map.get(tid)
        suggested_name = None
        if assist:
            suggested_name = assist.get("top_name") or assist.get("suggested_name") or assist.get("name")
        annotations.append(
            {
                "tracklet_id": tid,
                "scene_segment_id": int(t.get("scene_segment_id", 0)),
                "track_id": int(t.get("track_id", 0)),
                "start_frame": int(t["start_frame"]),
                "end_frame": int(t["end_frame"]),
                "source_timestamps_sec": [round(float(t.get("start_sec", 0.0)), 4), round(float(t.get("end_sec", 0.0)), 4)],
                "gt_player_id": None,
                "roster_player_id": None,
                "team_label": None,
                "visible_jersey_number": None,
                "scenario_tags": [],
                "assisted_hint_unverified": suggested_name,
                # NEVER auto-promoted! Human must manually change to "human_verified".
                "verification_status": "unverified_assisted" if assist else "unverified",
                "include_in_formal_eval": False,
                "notes": "Requires human verification before formal M4.7 evaluation.",
            }
        )

    payload = {
        "schema_version": "m4_7_eval_gt_v1",
        "domain": args.domain,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "frame_index_space": args.frame_index_space,
        "source_timestamps_note": "Normalized frame indices are used for IDF1; source_timestamps_sec are preserved separately.",
        "verification_policy": "NEVER auto-promote unverified_assisted labels. Human reviewer must fill gt_player_id and set verification_status='human_verified'.",
        "gt_to_roster_player_id": {},
        "annotations": annotations,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {len(annotations)} unverified template annotation(s) to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
