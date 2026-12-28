"""Side-by-side diagnostic comparison between ByteTrack and BoT-SORT runs.

Explicitly reports ground-truth-free continuity & CMC diagnostics ONLY.
Does NOT claim formal ID-switch / IDF1 / HOTA improvements without ground truth.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def _analyze_window_metrics(
    tracks_jsonl_path: Path,
    start_frame: int | None,
    end_frame: int | None,
    fps: float,
    burst_windows: list[tuple[int, int]],
) -> dict[str, Any]:
    first_seen: dict[int, int] = {}
    last_seen: dict[int, int] = {}
    active_per_frame: list[int] = []
    resets: Counter[str] = Counter()

    with tracks_jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            fidx = int(item["frame_index"])
            if start_frame is not None and fidx < start_frame:
                continue
            if end_frame is not None and fidx > end_frame:
                continue
            if item.get("reset_reason"):
                resets[str(item["reset_reason"])] += 1
            active = [t for t in item.get("tracks", []) if t.get("state") == "active"]
            active_per_frame.append(len(active))
            for tr in active:
                tid = int(tr["track_id"])
                if tid not in first_seen:
                    first_seen[tid] = fidx
                last_seen[tid] = fidx

    durations = sorted(last_seen[tid] - first_seen[tid] + 1 for tid in first_seen)
    short_thresh = max(1, int(round(fps)))  # < 1.0 second
    short_count = sum(1 for d in durations if d < short_thresh)
    n_tracks = len(durations)

    births_by_frame = Counter(first_seen.values())
    window_reports: dict[str, Any] = {}
    for w_start, w_end in burst_windows:
        new_ids_in_window = sum(
            count for f, count in births_by_frame.items() if w_start <= f <= w_end
        )
        max_burst_frame, max_burst_count = (None, 0)
        for f, count in births_by_frame.items():
            if w_start <= f <= w_end and count > max_burst_count:
                max_burst_frame, max_burst_count = f, count
        window_reports[f"{w_start}_{w_end}"] = {
            "new_active_track_ids": new_ids_in_window,
            "peak_birth_frame": max_burst_frame,
            "peak_birth_count": max_burst_count,
        }

    arr_d = np.asarray(durations, dtype=np.float64) if durations else np.array([], dtype=np.float64)
    arr_a = np.asarray(active_per_frame, dtype=np.float64) if active_per_frame else np.array([], dtype=np.float64)

    return {
        "frames_evaluated": len(active_per_frame),
        "unique_active_track_ids": n_tracks,
        "short_lived_tracks_lt_1s": short_count,
        "short_lived_ratio": round(short_count / n_tracks, 4) if n_tracks > 0 else 0.0,
        "resets_by_reason": dict(resets),
        "active_tracks_per_frame": {
            "min": int(arr_a.min()) if arr_a.size else 0,
            "median": round(float(np.median(arr_a)), 2) if arr_a.size else 0.0,
            "mean": round(float(arr_a.mean()), 2) if arr_a.size else 0.0,
            "max": int(arr_a.max()) if arr_a.size else 0,
        },
        "track_duration_frames": {
            "min": int(arr_d.min()) if arr_d.size else 0,
            "median": round(float(np.median(arr_d)), 2) if arr_d.size else 0.0,
            "mean": round(float(arr_d.mean()), 2) if arr_d.size else 0.0,
            "p90": round(float(np.percentile(arr_d, 90)), 2) if arr_d.size else 0.0,
            "p95": round(float(np.percentile(arr_d, 95)), 2) if arr_d.size else 0.0,
            "max": int(arr_d.max()) if arr_d.size else 0,
        },
        "burst_windows": window_reports,
    }


def generate_tracker_comparison(
    bytetrack_tracks_jsonl: str | Path,
    bytetrack_summary_json: str | Path,
    botsort_tracks_jsonl: str | Path,
    botsort_summary_json: str | Path,
    output_path: str | Path,
    start_frame: int | None = 1800,
    end_frame: int | None = 2699,
    burst_windows: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Generate a JSON comparison report between ByteTrack and BoT-SORT diagnostics."""
    windows = burst_windows if burst_windows is not None else [(2131, 2155), (2611, 2629)]
    bt_sum = json.loads(Path(bytetrack_summary_json).read_text(encoding="utf-8"))
    bs_sum = json.loads(Path(botsort_summary_json).read_text(encoding="utf-8"))
    fps = float(bs_sum.get("fps") or bt_sum.get("fps") or 30.0)

    bt_metrics = _analyze_window_metrics(
        Path(bytetrack_tracks_jsonl), start_frame, end_frame, fps, windows
    )
    bs_metrics = _analyze_window_metrics(
        Path(botsort_tracks_jsonl), start_frame, end_frame, fps, windows
    )

    id_delta = bs_metrics["unique_active_track_ids"] - bt_metrics["unique_active_track_ids"]
    med_dur_delta = round(
        bs_metrics["track_duration_frames"]["median"] - bt_metrics["track_duration_frames"]["median"],
        2,
    )
    short_ratio_delta = round(
        bs_metrics["short_lived_ratio"] - bt_metrics["short_lived_ratio"],
        4,
    )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "frame_range": {"start_frame": start_frame, "end_frame": end_frame},
        "fps": fps,
        "formal_ground_truth_evaluated": False,
        "note": (
            "Ground-truth-free diagnostic comparison only. Lower unique track IDs, longer "
            "track durations, and smaller birth bursts suggest improved stability, but formal "
            "ID-switch (IDSW), IDF1, and HOTA claims require ground-truth annotations (Stage 6)."
        ),
        "bytetrack": {
            "processing_fps": bt_sum.get("tracking_fps"),
            "processing_time_sec": bt_sum.get("processing_time_sec"),
            "window_diagnostics": bt_metrics,
        },
        "botsort": {
            "processing_fps": bs_sum.get("tracking_fps"),
            "processing_time_sec": bs_sum.get("processing_time_sec"),
            "cmc_stats": bs_sum.get("cmc_stats"),
            "window_diagnostics": bs_metrics,
        },
        "deltas_botsort_minus_bytetrack": {
            "unique_active_track_ids": id_delta,
            "median_duration_frames": med_dur_delta,
            "short_lived_ratio": short_ratio_delta,
        },
    }

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
