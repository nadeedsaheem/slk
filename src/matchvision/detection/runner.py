"""Orchestrator for scene-filtered batch detection, JSONL export, and preview video."""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from matchvision.config import MatchVisionConfig
from matchvision.detection.detector import YOLODetector
from matchvision.detection.models import Detection, DetectionSummary, FrameDetections
from matchvision.ingestion.video_reader import VideoReader
from matchvision.preprocessing.scene_filter import is_box_in_hud_mask
from matchvision.visualization.annotator import AnnotatedVideoWriter, draw_annotations

logger = logging.getLogger("matchvision.detection.runner")


def _load_scene_decisions(path: str | Path | None) -> dict[int, str]:
    """Load frame_index -> scene_state mapping from frame_scene_decisions.jsonl."""
    if path is None:
        return {}
    decisions_file = Path(path)
    if not decisions_file.exists():
        logger.warning("Scene decisions file not found: %s; processing all frames.", decisions_file)
        return {}

    mapping: dict[int, str] = {}
    with decisions_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            mapping[int(item["frame_index"])] = str(item["state"])
    logger.info("Loaded %d scene decision(s) from %s", len(mapping), decisions_file)
    return mapping


def _apply_hud_filter(
    detections: list[Detection],
    frame_width: int,
    frame_height: int,
    config: MatchVisionConfig,
) -> tuple[list[Detection], int]:
    """Tag detections overlapping configured HUD masks without silently dropping them."""
    if not config.detection.filter_hud_detections or not config.scene_filter.hud_masks:
        return detections, 0

    tagged: list[Detection] = []
    filtered_count = 0
    for det in detections:
        x1, y1, x2, y2 = det.xyxy
        in_mask, mask_name = is_box_in_hud_mask(
            (x1, y1, x2, y2),
            frame_width=frame_width,
            frame_height=frame_height,
            hud_masks=config.scene_filter.hud_masks,
            ioa_threshold=config.scene_filter.hud_mask_iou_threshold,
        )
        if in_mask:
            filtered_count += 1
        tagged.append(
            Detection(
                xyxy=det.xyxy,
                confidence=det.confidence,
                class_id=det.class_id,
                class_name=det.class_name,
                filtered_by_hud=in_mask,
                hud_mask_name=mask_name,
            )
        )
    return tagged, filtered_count


def run_detection(
    video_path: str | Path,
    config: MatchVisionConfig,
    output_dir: str | Path,
    scene_decisions_path: str | Path | None = None,
    detector: Any | None = None,
) -> DetectionSummary:
    """Run batch object detection on active/uncertain gameplay frames.

    Accepts an optional injected `detector` for CPU-only unit testing without
    loading PyTorch or Ultralytics.
    """
    start_time = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    det_cfg = config.detection
    domain = config.evaluation.domain

    if detector is None:
        detector = YOLODetector(det_cfg)
        detector.load_model()

    scene_map = _load_scene_decisions(scene_decisions_path)
    allowed_states = set(det_cfg.process_states)

    jsonl_path = out_dir / "detections.jsonl"
    summary_path = out_dir / "detection_summary.json"
    annotated_path: Path | None = None
    if det_cfg.save_annotated_video:
        annotated_path = out_dir / det_cfg.annotated_video_filename

    per_frame_ms: list[float] = []
    kept_counts: Counter[str] = Counter()
    hud_filtered_total = 0
    total_read = 0
    frames_processed = 0
    skipped_scene = 0
    skipped_stride = 0
    warnings: list[str] = []

    pending_frames: list[np.ndarray] = []
    pending_meta: list[tuple[int, float, str]] = []

    def _flush_batch(
        jsonl_fh: Any,
        writer: AnnotatedVideoWriter | None,
        frame_w: int,
        frame_h: int,
    ) -> None:
        nonlocal frames_processed, hud_filtered_total
        if not pending_frames:
            return
        batch_dets, batch_ms = detector.predict_batch(pending_frames)
        per_item_ms = batch_ms / max(1, len(pending_frames))

        for frame, (fidx, ts, state), dets in zip(
            pending_frames, pending_meta, batch_dets, strict=False
        ):
            tagged, filt_n = _apply_hud_filter(dets, frame_w, frame_h, config)
            hud_filtered_total += filt_n
            for d in tagged:
                if not d.filtered_by_hud:
                    kept_counts[d.class_name] += 1

            record = FrameDetections(
                frame_index=fidx,
                timestamp_sec=ts,
                domain=domain,
                scene_state=state,
                skipped=False,
                inference_ms=per_item_ms,
                detections=tagged,
            )
            jsonl_fh.write(json.dumps(record.to_dict()) + "\n")
            per_frame_ms.append(per_item_ms)
            frames_processed += 1

            if writer is not None and (
                det_cfg.annotated_max_frames is None
                or writer.frames_written < det_cfg.annotated_max_frames
            ):
                annotated = draw_annotations(
                    frame=frame,
                    detections=tagged,
                    frame_index=fidx,
                    timestamp_sec=ts,
                    scene_state=state,
                    hud_masks=config.scene_filter.hud_masks,
                    draw_hud_masks=det_cfg.draw_hud_masks,
                )
                writer.write(annotated)

        pending_frames.clear()
        pending_meta.clear()

    with VideoReader(video_path) as reader, jsonl_path.open("w", encoding="utf-8") as jsonl_fh:
        meta = reader.metadata
        fps = meta.fps if meta.fps > 0 else 30.0
        writer_ctx = (
            AnnotatedVideoWriter(annotated_path, fps=fps, width=meta.width, height=meta.height)
            if annotated_path is not None
            else None
        )

        try:
            if writer_ctx is not None:
                writer_ctx.__enter__()

            frame_idx = 0
            while True:
                ret, frame = reader.read_next()
                if not ret or frame is None:
                    break
                total_read += 1
                ts = round(frame_idx / fps, 4)
                state = scene_map.get(frame_idx, "unfiltered")

                if frame_idx % det_cfg.frame_stride != 0:
                    skipped_stride += 1
                    frame_idx += 1
                    continue

                if scene_map and state not in allowed_states:
                    skipped_scene += 1
                    jsonl_fh.write(
                        json.dumps(
                            FrameDetections(
                                frame_index=frame_idx,
                                timestamp_sec=ts,
                                domain=domain,
                                scene_state=state,
                                skipped=True,
                                inference_ms=0.0,
                                detections=[],
                            ).to_dict()
                        )
                        + "\n"
                    )
                    frame_idx += 1
                    continue

                pending_frames.append(frame)
                pending_meta.append((frame_idx, ts, state))
                if len(pending_frames) >= det_cfg.batch_size:
                    _flush_batch(jsonl_fh, writer_ctx, meta.width, meta.height)

                frame_idx += 1

            _flush_batch(jsonl_fh, writer_ctx, meta.width, meta.height)
        finally:
            if writer_ctx is not None:
                writer_ctx.__exit__(None, None, None)

    total_time = time.perf_counter() - start_time
    avg_ms = float(np.mean(per_frame_ms)) if per_frame_ms else 0.0
    p95_ms = float(np.percentile(per_frame_ms, 95)) if per_frame_ms else 0.0
    model_fps = (1000.0 / avg_ms) if avg_ms > 0 else 0.0
    effective_fps = (frames_processed / total_time) if total_time > 0 else 0.0

    if frames_processed == 0:
        warnings.append("Zero frames were processed by the detector.")

    summary = DetectionSummary(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        domain=domain,
        model_name=det_cfg.model_name,
        device=str(getattr(detector, "device", det_cfg.device)),
        video_path=str(Path(video_path).resolve()),
        fps=fps,
        total_frames_read=total_read,
        frames_processed=frames_processed,
        frames_skipped_scene_filter=skipped_scene,
        frames_skipped_stride=skipped_stride,
        processing_time_sec=round(total_time, 4),
        avg_inference_ms=round(avg_ms, 3),
        p95_inference_ms=round(p95_ms, 3),
        model_fps=round(model_fps, 2),
        effective_fps=round(effective_fps, 2),
        kept_detections_by_class=dict(kept_counts),
        hud_filtered_detections_count=hud_filtered_total,
        config_snapshot={
            "imgsz": det_cfg.imgsz,
            "conf_threshold": det_cfg.conf_threshold,
            "iou_threshold": det_cfg.iou_threshold,
            "batch_size": det_cfg.batch_size,
            "frame_stride": det_cfg.frame_stride,
            "class_map": {str(k): v for k, v in det_cfg.class_map.items()},
            "process_states": list(det_cfg.process_states),
            "filter_hud_detections": det_cfg.filter_hud_detections,
        },
        output_paths={
            "output_dir": str(out_dir),
            "detections_jsonl": str(jsonl_path),
            "detection_summary_json": str(summary_path),
            "annotated_video": str(annotated_path) if annotated_path is not None else None,
        },
        warnings=warnings,
    )

    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary.to_dict(), fh, indent=2)

    logger.info(
        "Detection complete | model=%s | domain=%s | processed=%d | skipped_scene=%d | "
        "model_fps=%.1f | hud_filtered=%d | classes=%s",
        summary.model_name,
        domain,
        frames_processed,
        skipped_scene,
        model_fps,
        hud_filtered_total,
        dict(kept_counts),
    )
    return summary
