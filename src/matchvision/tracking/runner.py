"""Tracking runner: sorts M2 detections in memory, handles scene resets, exports JSONL/CSV."""

from __future__ import annotations

import csv
import json
import logging
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from matchvision.config import MatchVisionConfig
from matchvision.ingestion.video_reader import VideoReader
from matchvision.tracking.botsort import BoTSORTTracker
from matchvision.tracking.bytetrack import ByteTracker
from matchvision.tracking.models import FrameTracks, TrackingSummary, TrackRecord

logger = logging.getLogger("matchvision.tracking.runner")

TRAJECTORY_CSV_COLUMNS = [
    "frame_index",
    "timestamp_sec",
    "scene_segment_id",
    "scene_state",
    "track_id",
    "state",
    "class_name",
    "x1",
    "y1",
    "x2",
    "y2",
    "center_x",
    "center_y",
    "foot_x",
    "foot_y",
    "confidence",
    "hits",
    "time_since_update",
    "is_predicted",
]


def load_detections_sorted(detections_jsonl_path: str | Path) -> list[dict[str, Any]]:
    """Read Milestone 2 detections.jsonl read-only and sort by frame_index ascending.

    Sorting is necessary because batched YOLO output writes skipped frames immediately
    while buffered processed frames flush later. Never modifies the source file.
    """
    path = Path(detections_jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Detections JSONL not found: {path}")

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))

    records.sort(key=lambda item: int(item["frame_index"]))
    return records


def _load_scene_cut_flags(path: str | Path | None) -> dict[int, bool]:
    if path is None:
        return {}
    p = Path(path)
    if not p.exists():
        logger.warning("Scene decisions file not found: %s; scene-cut resets disabled.", p)
        return {}
    flags: dict[int, bool] = {}
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if item.get("is_scene_cut"):
                flags[int(item["frame_index"])] = True
    return flags


def _load_frame_mapping(manifest_path: str | Path | None) -> dict[str, Any] | None:
    if manifest_path is None:
        return None
    p = Path(manifest_path)
    if not p.exists():
        logger.warning("Preprocess manifest not found: %s; frame_mapping omitted.", p)
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    return data.get("frame_mapping")


def _infer_fps(records: list[dict[str, Any]], summary_json_path: str | Path | None, fallback: float) -> float:
    if summary_json_path is not None and Path(summary_json_path).exists():
        summary = json.loads(Path(summary_json_path).read_text(encoding="utf-8"))
        fps = float(summary.get("fps") or 0.0)
        if fps > 0:
            return fps
    # Estimate from consecutive non-zero timestamp deltas in sorted records.
    deltas: list[float] = []
    for prev, curr in zip(records, records[1:], strict=False):
        df = int(curr["frame_index"]) - int(prev["frame_index"])
        dt = float(curr.get("timestamp_sec", 0.0)) - float(prev.get("timestamp_sec", 0.0))
        if df == 1 and dt > 1e-6:
            deltas.append(dt)
        if len(deltas) >= 200:
            break
    if deltas:
        median_dt = float(np.median(deltas))
        if median_dt > 0:
            return round(1.0 / median_dt, 4)
    return fallback


def _summarize_numbers(values: list[int]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "min": 0, "median": 0.0, "mean": 0.0, "p95": 0.0, "max": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": int(arr.min()),
        "median": round(float(np.median(arr)), 2),
        "mean": round(float(arr.mean()), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "max": int(arr.max()),
    }


def _filter_trackable_detections(
    raw_dets: list[dict[str, Any]],
    allowed_classes: set[str],
    use_hud_filtered: bool,
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for det in raw_dets:
        if det.get("filtered_by_hud") and not use_hud_filtered:
            continue
        if str(det.get("class_name")) not in allowed_classes:
            continue
        kept.append(det)
    return kept


def run_tracking(
    detections_jsonl_path: str | Path,
    config: MatchVisionConfig,
    output_dir: str | Path,
    detection_summary_path: str | Path | None = None,
    scene_decisions_path: str | Path | None = None,
    preprocess_manifest_path: str | Path | None = None,
    video_path: str | Path | None = None,
    render_video: bool | None = None,
    output_prefix: str = "",
) -> TrackingSummary:
    """Run ByteTrack or BoT-SORT on Milestone 2 detections and export JSONL, CSV, summary.

    Guarantees:
      - Original detections.jsonl is never modified (sorted in memory only).
      - Tracker resets ONLY ONCE when entering a skipped segment (not on every skipped frame).
      - `scene_segment_id` increments once per boundary reset.
      - `track_id` is globally unique across the entire run.
      - BoT-SORT CMC runs ONLY on strictly consecutive normalized frames and clears
        previous-frame optical-flow state on every reset, gap, or scene cut.
      - Every input frame in range gets an explicit record in tracks.jsonl.
    """
    start_time = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trk_cfg = config.tracking
    domain = config.evaluation.domain

    records = load_detections_sorted(detections_jsonl_path)
    if trk_cfg.start_frame is not None:
        records = [r for r in records if int(r["frame_index"]) >= trk_cfg.start_frame]
    if trk_cfg.end_frame is not None:
        records = [r for r in records if int(r["frame_index"]) <= trk_cfg.end_frame]

    fps = _infer_fps(records, detection_summary_path, fallback=config.preprocessing.target_fps)
    scene_cuts = _load_scene_cut_flags(scene_decisions_path)
    frame_mapping = _load_frame_mapping(preprocess_manifest_path)
    allowed_classes = set(trk_cfg.track_class_names)

    if trk_cfg.tracker == "botsort":
        if trk_cfg.cmc_enabled and video_path is None:
            raise ValueError(
                "BoT-SORT with CMC enabled requires --video pointing to the original "
                "normalized video (e.g., SLK_30fps_cfr.mp4)."
            )
        tracker: ByteTracker = BoTSORTTracker(
            trk_cfg, fps=fps, hud_masks=config.scene_filter.hud_masks
        )
    else:
        tracker = ByteTracker(trk_cfg, fps=fps)

    tracks_jsonl_path = out_dir / f"{output_prefix}tracks.jsonl"
    trajectories_csv_path = out_dir / f"{output_prefix}trajectories.csv" if trk_cfg.export_csv else None
    summary_json_path = out_dir / f"{output_prefix}tracking_summary.json"
    should_render = (
        (trk_cfg.save_annotated_video if render_video is None else render_video)
        and video_path is not None
    )
    annotated_video_path = (
        out_dir / f"{output_prefix}{trk_cfg.annotated_video_filename}"
        if should_render
        else None
    )

    scene_segment_id = 0
    in_skipped_segment = False
    uncertain_start_ts: float | None = None
    uncertain_reset_done = False
    prev_tracked_frame_idx: int | None = None

    resets_by_reason: Counter[str] = Counter()
    active_counts_per_frame: list[int] = []
    track_first_seen: dict[int, int] = {}
    track_last_seen: dict[int, int] = {}
    frames_tracked = 0
    frames_skipped = 0
    frames_uncertain = 0
    warnings: list[str] = []

    def _do_reset(reason: str) -> str:
        nonlocal scene_segment_id, uncertain_start_ts
        tracker.reset()
        scene_segment_id += 1
        resets_by_reason[reason] += 1
        uncertain_start_ts = None
        return reason

    frame_records_by_idx: dict[int, FrameTracks] = {}

    csv_fh = trajectories_csv_path.open("w", newline="", encoding="utf-8") if trajectories_csv_path else None
    csv_writer = csv.writer(csv_fh) if csv_fh is not None else None
    if csv_writer is not None:
        csv_writer.writerow(TRAJECTORY_CSV_COLUMNS)

    cmc_reader: VideoReader | None = None
    cmc_next_expected_idx: int | None = None
    if isinstance(tracker, BoTSORTTracker) and tracker.cmc is not None and video_path is not None:
        cmc_reader = VideoReader(video_path).open()

    try:
        with tracks_jsonl_path.open("w", encoding="utf-8") as jsonl_fh:
            for item in records:
                fidx = int(item["frame_index"])
                ts = float(item.get("timestamp_sec", round(fidx / fps, 4)))
                is_skipped = bool(item.get("skipped", False))
                scene_state = str(item.get("scene_state", "unfiltered"))
                reset_reason: str | None = None

                # 1. Handle skipped / non_gameplay segment: reset ONCE when entering.
                if is_skipped or scene_state == "non_gameplay":
                    frames_skipped += 1
                    if not in_skipped_segment:
                        if tracker.active_or_lost_count > 0 or prev_tracked_frame_idx is not None:
                            reset_reason = _do_reset("skipped_gap")
                        in_skipped_segment = True
                        uncertain_reset_done = False
                        prev_tracked_frame_idx = None

                    frame_out = FrameTracks(
                        frame_index=fidx,
                        timestamp_sec=ts,
                        domain=domain,
                        tracker=trk_cfg.tracker,
                        scene_segment_id=scene_segment_id,
                        scene_state=scene_state,
                        skipped=True,
                        reset_reason=reset_reason,
                        tracks=[],
                    )
                    jsonl_fh.write(json.dumps(frame_out.to_dict()) + "\n")
                    if annotated_video_path is not None:
                        frame_records_by_idx[fidx] = frame_out
                    continue

                # Entering a non-skipped frame again.
                in_skipped_segment = False

                # 2. Check frame-index gap reset.
                if (
                    prev_tracked_frame_idx is not None
                    and (fidx - prev_tracked_frame_idx) > trk_cfg.max_frame_gap
                ):
                    reset_reason = _do_reset("frame_gap")

                # 3. Check confirmed scene cut reset.
                if (
                    reset_reason is None
                    and trk_cfg.reset_on_scene_cut
                    and scene_cuts.get(fidx, False)
                    and tracker.active_or_lost_count > 0
                ):
                    reset_reason = _do_reset("scene_cut")

                # 4. Handle uncertain scene state & max_uncertain_duration_sec.
                allow_new_tracks = True
                pause_update = False
                if scene_state == "uncertain":
                    frames_uncertain += 1
                    if uncertain_start_ts is None:
                        uncertain_start_ts = ts
                    elapsed_uncertain = ts - uncertain_start_ts

                    if elapsed_uncertain > trk_cfg.max_uncertain_duration_sec:
                        if not uncertain_reset_done:
                            reset_reason = _do_reset("max_uncertain_exceeded")
                            uncertain_reset_done = True
                        pause_update = True
                    elif trk_cfg.uncertain_policy == "track_without_new":
                        allow_new_tracks = False
                    elif trk_cfg.uncertain_policy == "pause_and_keep":
                        pause_update = True
                else:
                    uncertain_start_ts = None
                    uncertain_reset_done = False

                # 5. Run tracker update (or emit empty if paused past max uncertain duration).
                if pause_update:
                    emitted: list[TrackRecord] = []
                else:
                    dets = _filter_trackable_detections(
                        item.get("detections", []),
                        allowed_classes=allowed_classes,
                        use_hud_filtered=trk_cfg.use_hud_filtered,
                    )
                    if isinstance(tracker, BoTSORTTracker):
                        cmc_frame: np.ndarray | None = None
                        if cmc_reader is not None:
                            if cmc_next_expected_idx == fidx:
                                ok, raw_frame = cmc_reader.read_next()
                            else:
                                ok, raw_frame = cmc_reader.read_frame_at(fidx)
                            if ok and raw_frame is not None:
                                cmc_frame = raw_frame
                                cmc_next_expected_idx = fidx + 1
                            else:
                                cmc_next_expected_idx = None
                        emitted = tracker.update(
                            detections=dets,
                            frame_index=fidx,
                            timestamp_sec=ts,
                            scene_segment_id=scene_segment_id,
                            allow_new_tracks=allow_new_tracks,
                            include_lost=trk_cfg.include_lost_in_jsonl,
                            frame=cmc_frame,
                        )
                    else:
                        emitted = tracker.update(
                            detections=dets,
                            frame_index=fidx,
                            timestamp_sec=ts,
                            scene_segment_id=scene_segment_id,
                            allow_new_tracks=allow_new_tracks,
                            include_lost=trk_cfg.include_lost_in_jsonl,
                        )
                    prev_tracked_frame_idx = fidx
                    frames_tracked += 1

                    active_n = 0
                    for tr in emitted:
                        if tr.state == "active":
                            active_n += 1
                            tid = tr.track_id
                            if tid not in track_first_seen:
                                track_first_seen[tid] = fidx
                            track_last_seen[tid] = fidx
                    active_counts_per_frame.append(active_n)

                frame_out = FrameTracks(
                    frame_index=fidx,
                    timestamp_sec=ts,
                    domain=domain,
                    tracker=trk_cfg.tracker,
                    scene_segment_id=scene_segment_id,
                    scene_state=scene_state,
                    skipped=False,
                    reset_reason=reset_reason,
                    tracks=emitted,
                )
                jsonl_fh.write(json.dumps(frame_out.to_dict()) + "\n")
                if annotated_video_path is not None:
                    frame_records_by_idx[fidx] = frame_out

                if csv_writer is not None:
                    for tr in emitted:
                        if tr.state == "lost" and not trk_cfg.include_lost_in_csv:
                            continue
                        csv_writer.writerow(
                            [
                                tr.frame_index,
                                tr.timestamp_sec,
                                tr.scene_segment_id,
                                scene_state,
                                tr.track_id,
                                tr.state,
                                tr.class_name,
                                tr.xyxy[0],
                                tr.xyxy[1],
                                tr.xyxy[2],
                                tr.xyxy[3],
                                tr.center_xy[0],
                                tr.center_xy[1],
                                tr.foot_xy[0],
                                tr.foot_xy[1],
                                tr.confidence,
                                tr.hits,
                                tr.time_since_update,
                                tr.is_predicted,
                            ]
                        )
    finally:
        if cmc_reader is not None:
            cmc_reader.close()
        if csv_fh is not None:
            csv_fh.close()

    # Optional Stage 3 visualization render pass
    if annotated_video_path is not None and video_path is not None:
        from matchvision.visualization.track_annotator import render_tracked_video

        render_tracked_video(
            video_path=video_path,
            frame_tracks_by_idx=frame_records_by_idx,
            output_path=annotated_video_path,
            start_frame=trk_cfg.annotated_start_frame,
            max_frames=trk_cfg.annotated_max_frames,
            trail_length=trk_cfg.trail_length,
            draw_lost_tracks=trk_cfg.draw_lost_tracks,
        )

    total_time = time.perf_counter() - start_time
    durations = [
        track_last_seen[tid] - track_first_seen[tid] + 1
        for tid in track_first_seen
    ]
    if not records:
        warnings.append("Input detections.jsonl contained zero frame records.")

    summary = TrackingSummary(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        domain=domain,
        tracker=trk_cfg.tracker,
        fps=fps,
        max_lost_frames=tracker.max_lost_frames,
        track_buffer_sec=trk_cfg.track_buffer_sec,
        max_uncertain_duration_sec=trk_cfg.max_uncertain_duration_sec,
        uncertain_policy=trk_cfg.uncertain_policy,
        source_detections_jsonl=str(Path(detections_jsonl_path).resolve()),
        total_frames_in_output=len(records),
        frames_tracked=frames_tracked,
        frames_skipped=frames_skipped,
        frames_uncertain=frames_uncertain,
        total_unique_track_ids=tracker.total_unique_track_ids,
        scene_segments_count=scene_segment_id + 1,
        resets_by_reason=dict(resets_by_reason),
        processing_time_sec=round(total_time, 4),
        tracking_fps=round((frames_tracked / total_time) if total_time > 0 else 0.0, 2),
        active_tracks_per_tracked_frame=_summarize_numbers(active_counts_per_frame),
        track_duration_frames=_summarize_numbers(durations),
        frame_mapping=frame_mapping,
        config_snapshot={
            "track_class_names": list(trk_cfg.track_class_names),
            "use_hud_filtered": trk_cfg.use_hud_filtered,
            "track_high_thresh": trk_cfg.track_high_thresh,
            "track_low_thresh": trk_cfg.track_low_thresh,
            "new_track_thresh": trk_cfg.new_track_thresh,
            "match_iou_thresh": trk_cfg.match_iou_thresh,
            "second_match_iou_thresh": trk_cfg.second_match_iou_thresh,
            "min_hits": trk_cfg.min_hits,
            "track_buffer_sec": trk_cfg.track_buffer_sec,
            "max_frame_gap": trk_cfg.max_frame_gap,
            "reset_on_scene_cut": trk_cfg.reset_on_scene_cut,
            "uncertain_policy": trk_cfg.uncertain_policy,
            "max_uncertain_duration_sec": trk_cfg.max_uncertain_duration_sec,
            "start_frame": trk_cfg.start_frame,
            "end_frame": trk_cfg.end_frame,
            "cmc_enabled": trk_cfg.cmc_enabled if isinstance(tracker, BoTSORTTracker) else False,
        },
        cmc_stats=tracker.get_cmc_summary() if isinstance(tracker, BoTSORTTracker) else None,
        output_paths={
            "output_dir": str(out_dir),
            "tracks_jsonl": str(tracks_jsonl_path),
            "trajectories_csv": str(trajectories_csv_path) if trajectories_csv_path else None,
            "tracking_summary_json": str(summary_json_path),
            "annotated_video": str(annotated_video_path) if annotated_video_path else None,
        },
        warnings=warnings,
    )

    with summary_json_path.open("w", encoding="utf-8") as fh:
        json.dump(summary.to_dict(), fh, indent=2)

    logger.info(
        "Tracking complete | tracker=%s | frames=%d (tracked=%d, skipped=%d) | "
        "unique_ids=%d | segments=%d | resets=%s",
        trk_cfg.tracker,
        len(records),
        frames_tracked,
        frames_skipped,
        tracker.total_unique_track_ids,
        summary.scene_segments_count,
        dict(resets_by_reason),
    )
    return summary
