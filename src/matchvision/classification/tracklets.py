"""Read-only BoT-SORT tracklet builder keyed strictly by (scene_segment_id, track_id)."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from matchvision.classification.models import Tracklet, TrackletObservation

logger = logging.getLogger("matchvision.classification.tracklets")


def make_tracklet_id(scene_segment_id: int, track_id: int) -> str:
    return f"seg{scene_segment_id:03d}_trk{track_id:06d}"


def build_tracklets_from_jsonl(
    tracks_jsonl_path: str | Path,
    min_tracklet_frames: int = 6,
    allowed_classes: set[str] | None = None,
    include_predicted: bool = False,
) -> tuple[list[Tracklet], list[dict[str, Any]], dict[tuple[int, int], list[list[float]]]]:
    """Build immutable Tracklets from read-only M3 tracks.jsonl.

    Returns:
      - `accepted_tracklets`: Tracklets with >= `min_tracklet_frames` active observations.
      - `ignored_short_tracklets`: Explicit records of short tracklets filtered out.
      - `peer_boxes_by_frame`: Map frame_index -> list of active player boxes (for
        occlusion/overlap QA during crop extraction).
    """
    path = Path(tracks_jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Tracks JSONL not found: {path}")

    class_filter = allowed_classes if allowed_classes is not None else {"person"}
    grouped: dict[tuple[int, int], list[TrackletObservation]] = defaultdict(list)
    meta_by_key: dict[tuple[int, int], tuple[str, str, str]] = {}
    peer_boxes_by_frame: dict[int, list[list[float]]] = defaultdict(list)

    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            fidx = int(item["frame_index"])
            ts = float(item.get("timestamp_sec", 0.0))
            domain = str(item.get("domain", "unknown"))
            tracker = str(item.get("tracker", "unknown"))
            scene_state = str(item.get("scene_state", "unknown"))

            for tr in item.get("tracks", []):
                state = str(tr.get("state"))
                if state != "active":
                    continue
                if tr.get("is_predicted") and not include_predicted:
                    continue
                cname = str(tr.get("class_name", "person"))
                if cname not in class_filter:
                    continue

                seg_id = int(tr.get("scene_segment_id", item.get("scene_segment_id", 0)))
                tid = int(tr["track_id"])
                key = (seg_id, tid)
                xyxy = [float(v) for v in tr["xyxy"]]
                peer_boxes_by_frame[fidx].append(xyxy)

                obs = TrackletObservation(
                    frame_index=fidx,
                    timestamp_sec=ts,
                    xyxy=xyxy,
                    center_xy=[float(v) for v in tr["center_xy"]],
                    foot_xy=[float(v) for v in tr["foot_xy"]],
                    confidence=float(tr["confidence"]),
                    class_name=cname,
                    scene_state=scene_state,
                )
                grouped[key].append(obs)
                if key not in meta_by_key:
                    meta_by_key[key] = (domain, tracker, cname)

    accepted: list[Tracklet] = []
    ignored: list[dict[str, Any]] = []

    for (seg_id, tid) in sorted(grouped.keys()):
        obs_list = sorted(grouped[(seg_id, tid)], key=lambda o: o.frame_index)
        domain, tracker, cname = meta_by_key[(seg_id, tid)]
        n_obs = len(obs_list)

        if n_obs < min_tracklet_frames:
            ignored.append(
                {
                    "tracklet_id": make_tracklet_id(seg_id, tid),
                    "scene_segment_id": seg_id,
                    "track_id": tid,
                    "active_frame_count": n_obs,
                    "start_frame": obs_list[0].frame_index,
                    "end_frame": obs_list[-1].frame_index,
                    "reason": f"below_min_tracklet_frames_{min_tracklet_frames}",
                }
            )
            continue

        start_obs = obs_list[0]
        end_obs = obs_list[-1]
        frame_span = end_obs.frame_index - start_obs.frame_index + 1
        internal_gaps = max(0, frame_span - n_obs)
        heights = [max(0.0, o.xyxy[3] - o.xyxy[1]) for o in obs_list]
        widths = [max(0.0, o.xyxy[2] - o.xyxy[0]) for o in obs_list]
        confs = [o.confidence for o in obs_list]

        accepted.append(
            Tracklet(
                tracklet_id=make_tracklet_id(seg_id, tid),
                scene_segment_id=seg_id,
                track_id=tid,
                domain=domain,
                tracker=tracker,
                class_name=cname,
                start_frame=start_obs.frame_index,
                end_frame=end_obs.frame_index,
                start_sec=start_obs.timestamp_sec,
                end_sec=end_obs.timestamp_sec,
                duration_sec=max(0.0, end_obs.timestamp_sec - start_obs.timestamp_sec),
                active_frame_count=n_obs,
                frame_span=frame_span,
                internal_gap_count=internal_gaps,
                median_box_height_px=float(np.median(heights)),
                median_box_width_px=float(np.median(widths)),
                mean_confidence=float(np.mean(confs)),
                observations=obs_list,
            )
        )

    logger.info(
        "Built %d tracklet(s) (ignored %d short < %d frames) from %s",
        len(accepted),
        len(ignored),
        min_tracklet_frames,
        path.name,
    )
    return accepted, ignored, dict(peer_boxes_by_frame)


def summarize_tracklets(
    tracklets: list[Tracklet],
    ignored_short: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute descriptive summary statistics over generated tracklets."""
    if not tracklets:
        return {
            "accepted_tracklets_count": 0,
            "ignored_short_tracklets_count": len(ignored_short),
            "scene_segments_represented": 0,
            "duration_frames": {},
            "duration_sec": {},
            "median_box_height_px": {},
            "total_active_observations": 0,
        }

    frames = np.asarray([t.active_frame_count for t in tracklets], dtype=np.float64)
    secs = np.asarray([t.duration_sec for t in tracklets], dtype=np.float64)
    heights = np.asarray([t.median_box_height_px for t in tracklets], dtype=np.float64)
    segs = sorted({t.scene_segment_id for t in tracklets})

    def _stats(arr: np.ndarray, decimals: int = 2) -> dict[str, float]:
        return {
            "min": round(float(arr.min()), decimals),
            "median": round(float(np.median(arr)), decimals),
            "mean": round(float(arr.mean()), decimals),
            "p90": round(float(np.percentile(arr, 90)), decimals),
            "p95": round(float(np.percentile(arr, 95)), decimals),
            "max": round(float(arr.max()), decimals),
        }

    return {
        "accepted_tracklets_count": len(tracklets),
        "ignored_short_tracklets_count": len(ignored_short),
        "scene_segments_represented": len(segs),
        "scene_segment_ids": segs,
        "total_active_observations": int(frames.sum()),
        "duration_frames": _stats(frames, 1),
        "duration_sec": _stats(secs, 3),
        "median_box_height_px": _stats(heights, 1),
        "tracklets_with_internal_gaps": sum(1 for t in tracklets if t.internal_gap_count > 0),
    }
