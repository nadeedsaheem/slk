"""Experiment A runner: compare legacy_rgb vs kit_aware neutral contamination guard.

Preserves all M2-M4.7 baseline artifacts and GT files strictly read-only, verifies
SHA-256 checksums before and after execution, and checks exact legacy reproduction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from matchvision.classification.global_matcher import (  # noqa: E402
    GlobalMatcherConfig,
    run_global_identity_matching,
)
from matchvision.classification.roster import load_roster  # noqa: E402
from matchvision.evaluation.global_id_eval import evaluate_global_identities  # noqa: E402
from matchvision.utils.logging_config import setup_logging  # noqa: E402


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_decisions(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                row = json.loads(s)
                out[str(row["tracklet_id"])] = row
    return out


def _compare_decisions(
    base_map: dict[str, dict[str, Any]],
    other_map: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    diffs: list[dict[str, Any]] = []
    for tid in sorted(set(base_map) | set(other_map)):
        b = base_map.get(tid, {})
        o = other_map.get(tid, {})
        b_key = (b.get("global_player_id"), b.get("status"), b.get("decision_reason"))
        o_key = (o.get("global_player_id"), o.get("status"), o.get("decision_reason"))
        if b_key != o_key:
            diffs.append(
                {
                    "tracklet_id": tid,
                    "baseline": {"gid": b.get("global_player_id"), "status": b.get("status"), "reason": b.get("decision_reason")},
                    "experiment": {"gid": o.get("global_player_id"), "status": o.get("status"), "reason": o.get("decision_reason")},
                }
            )
    return diffs


def _run_domain(
    domain: str,
    tracklets: Path,
    crops_prov: Path,
    teams: Path,
    jerseys: Path,
    reid_npz: Path,
    roster_path: Path,
    gt_json: Path,
    frozen_baseline_preds: Path,
    out_root: Path,
) -> dict[str, Any]:
    dom_out = out_root / domain
    dom_out.mkdir(parents=True, exist_ok=True)
    roster = load_roster(roster_path, require_verified=False)

    # 1. Legacy mode reproduction check
    legacy_dir = dom_out / "legacy_rgb"
    run_global_identity_matching(
        tracklets_jsonl=tracklets,
        team_classifications_jsonl=teams,
        jersey_reads_jsonl=jerseys,
        reid_embeddings_npz=reid_npz,
        output_dir=legacy_dir,
        config=GlobalMatcherConfig(neutral_guard_mode="legacy_rgb"),
        roster=roster,
        crops_provenance_jsonl=crops_prov,
    )
    frozen_decisions = _load_decisions(frozen_baseline_preds)
    legacy_decisions = _load_decisions(legacy_dir / "global_identities.jsonl")
    legacy_diffs = _compare_decisions(frozen_decisions, legacy_decisions)

    # 2. Kit-aware experiment run
    exp_dir = dom_out / "kit_aware"
    exp_summary = run_global_identity_matching(
        tracklets_jsonl=tracklets,
        team_classifications_jsonl=teams,
        jersey_reads_jsonl=jerseys,
        reid_embeddings_npz=reid_npz,
        output_dir=exp_dir,
        config=GlobalMatcherConfig(neutral_guard_mode="kit_aware"),
        roster=roster,
        crops_provenance_jsonl=crops_prov,
    )
    exp_decisions = _load_decisions(exp_dir / "global_identities.jsonl")
    exp_diffs = _compare_decisions(frozen_decisions, exp_decisions)

    # 3. Evaluate both with frozen M4.7 evaluator
    legacy_eval = evaluate_global_identities(
        predictions_jsonl=legacy_dir / "global_identities.jsonl",
        tracklets_jsonl=tracklets,
        gt_json=gt_json,
        domain=domain,
        output_dir=dom_out / "legacy_eval",
        review_queue_jsonl=legacy_dir / "review_queue.jsonl",
        roster_json=roster_path,
        strict_gt=True,
    )
    exp_eval = evaluate_global_identities(
        predictions_jsonl=exp_dir / "global_identities.jsonl",
        tracklets_jsonl=tracklets,
        gt_json=gt_json,
        domain=domain,
        output_dir=dom_out / "kit_aware_eval",
        review_queue_jsonl=exp_dir / "review_queue.jsonl",
        roster_json=roster_path,
        strict_gt=True,
    )

    return {
        "domain": domain,
        "legacy_reproduces_frozen_baseline": len(legacy_diffs) == 0,
        "legacy_diff_count": len(legacy_diffs),
        "legacy_diffs": legacy_diffs,
        "exp_diff_count": len(exp_diffs),
        "exp_diffs": exp_diffs,
        "exp_exclusivity": exp_summary["temporal_exclusivity_check"],
        "legacy_eval": legacy_eval,
        "exp_eval": exp_eval,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="run_exp_a_kit_aware")
    p.add_argument("--rb-dir", required=True, help="Real broadcast M4.7 folder (contains m4_1..m4_6 + real_broadcast_gt.json).")
    p.add_argument("--rb-roster", default="configs/rosters/wc2018_portugal_vs_spain_verified_roster.json")
    p.add_argument("--ef-outputs-root", required=True, help="Google Drive SA/outputs root containing eFootball M4.1..M4.7.")
    p.add_argument("--ef-roster", default="configs/rosters/efootball_template_roster.json")
    p.add_argument("--output-dir", required=True, help="Separate Experiment A output directory.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(level="INFO")

    rb = Path(args.rb_dir)
    ef_root = Path(args.ef_outputs_root)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    rb_files = {
        "tracklets": rb / "m4_1_tracklets/tracklets.jsonl",
        "crops_prov": rb / "m4_1_tracklets/crops_provenance.jsonl",
        "teams": rb / "m4_3_teams/team_classifications.jsonl",
        "jerseys": rb / "m4_4_jersey/jersey_reads.jsonl",
        "reid_npz": rb / "m4_5_reid/tracklet_embeddings.npz",
        "roster": Path(args.rb_roster),
        "gt": rb / "real_broadcast_gt.json",
        "baseline_preds": rb / "m4_6_global_id/global_identities.jsonl",
    }
    ef_files = {
        "tracklets": ef_root / "m4_1_tracklets_hq_1800_2699/tracklets.jsonl",
        "crops_prov": ef_root / "m4_1_tracklets_hq_1800_2699/crops_provenance.jsonl",
        "teams": ef_root / "m4_3_teams_1800_2699/team_classifications.jsonl",
        "jerseys": ef_root / "m4_4_jersey_1800_2699/jersey_reads.jsonl",
        "reid_npz": ef_root / "m4_5_reid_hq_1800_2699/tracklet_embeddings.npz",
        "roster": Path(args.ef_roster),
        "gt": ef_root / "m4_7_evaluation/efootball/efootball_eval_gt.json",
        "baseline_preds": ef_root / "m4_6_global_id_fixed_1800_2699/global_identities.jsonl",
    }

    all_frozen = [*(rb_files.values()), *(ef_files.values())]
    hashes_before = {str(p): _sha256(p) for p in all_frozen}

    rb_res = _run_domain(
        "real_broadcast",
        rb_files["tracklets"], rb_files["crops_prov"], rb_files["teams"], rb_files["jerseys"],
        rb_files["reid_npz"], rb_files["roster"], rb_files["gt"], rb_files["baseline_preds"],
        out_root,
    )
    ef_res = _run_domain(
        "efootball",
        ef_files["tracklets"], ef_files["crops_prov"], ef_files["teams"], ef_files["jerseys"],
        ef_files["reid_npz"], ef_files["roster"], ef_files["gt"], ef_files["baseline_preds"],
        out_root,
    )

    hashes_after = {str(p): _sha256(p) for p in all_frozen}
    checksums_unchanged = hashes_before == hashes_after

    def _row(label: str, r: dict[str, Any]) -> str:
        le, ee = r["legacy_eval"], r["exp_eval"]
        return (
            f"| {label} "
            f"| `{le['pairwise_metrics']['fp_false_merge_pairs']}` → `{ee['pairwise_metrics']['fp_false_merge_pairs']}` "
            f"| `{le['separate_identity_metrics']['assignment_precision']}` → `{ee['separate_identity_metrics']['assignment_precision']}` "
            f"| `{le['pairwise_metrics']['recall']}` → `{ee['pairwise_metrics']['recall']}` "
            f"| `{le['separate_identity_metrics']['identity_coverage']}` → `{ee['separate_identity_metrics']['identity_coverage']}` "
            f"| `{le['idf1_frame_level']['idf1']}` → `{ee['idf1_frame_level']['idf1']}` "
            f"| `{le['idf1_tracklet_level']['idf1']}` → `{ee['idf1_tracklet_level']['idf1']}` "
            f"| `{r['exp_exclusivity']['violation_count']}` |"
        )

    md_lines = [
        "# Experiment A — Baseline (`legacy_rgb`) vs. `kit_aware` Comparison",
        "",
        f"- **Legacy reproduces frozen baseline (Real Broadcast):** `{rb_res['legacy_reproduces_frozen_baseline']}` (diffs: `{rb_res['legacy_diff_count']}`)",
        f"- **Legacy reproduces frozen baseline (eFootball):** `{ef_res['legacy_reproduces_frozen_baseline']}` (diffs: `{ef_res['legacy_diff_count']}`)",
        f"- **Frozen input & baseline SHA-256 checksums unchanged:** `{checksums_unchanged}`",
        "",
        "## Metrics (`legacy_rgb` → `kit_aware`)",
        "| Domain | False Merges (FP) | Assignment Precision | Pairwise Recall | Identity Coverage | Frame IDF1 | Tracklet IDF1 | Exclusivity Violations |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        _row("Real Broadcast (`portugal.mp4`)", rb_res),
        _row("eFootball (`SLK.mp4`)", ef_res),
        "",
        f"## Assignment / Reason Changes — Real Broadcast (`{rb_res['exp_diff_count']}` tracklet(s))",
        "```json",
        json.dumps(rb_res["exp_diffs"], indent=2),
        "```",
        "",
        f"## Assignment / Reason Changes — eFootball (`{ef_res['exp_diff_count']}` tracklet(s))",
        "```json",
        json.dumps(ef_res["exp_diffs"], indent=2),
        "```",
        "",
    ]
    md_path = out_root / "baseline_vs_exp_a_comparison.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    (out_root / "checksum_verification.json").write_text(
        json.dumps({"unchanged": checksums_unchanged, "before": hashes_before, "after": hashes_after}, indent=2),
        encoding="utf-8",
    )
    print(md_path.read_text(encoding="utf-8"))
    return 0 if checksums_unchanged else 1


if __name__ == "__main__":
    raise SystemExit(main())
