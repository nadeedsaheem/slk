"""High-level orchestrator for Milestone 1 video inspection."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2

from matchvision.config import MatchVisionConfig
from matchvision.ingestion.frame_extractor import extract_and_check_frames
from matchvision.ingestion.models import FrameSample, InspectionReport
from matchvision.ingestion.video_reader import VideoReader

logger = logging.getLogger("matchvision.ingestion.inspector")


def _save_sampled_frames(
    samples: list[FrameSample],
    frames_dir: Path,
    image_format: str,
    jpeg_quality: int,
) -> list[str]:
    """Save sampled frame images to disk and return their relative paths."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []
    params: list[int] = []
    if image_format in {"jpg", "jpeg"}:
        params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)]

    for sample in samples:
        filename = f"frame_{sample.frame_index:06d}.{image_format}"
        target = frames_dir / filename
        if not cv2.imwrite(str(target), sample.image, params):
            raise OSError(f"Failed to save frame image: {target}")
        saved_paths.append(str(target))

    logger.info("Saved %d sampled frame image(s) to %s", len(saved_paths), frames_dir)
    return saved_paths


def inspect_video(
    video_path: str | Path,
    config: MatchVisionConfig,
    output_dir: str | Path | None = None,
    strict_mp4: bool = False,
) -> InspectionReport:
    """Run complete Milestone 1 inspection on a video and write outputs.

    Produces:
      - `inspection_report.json`
      - `contact_sheet.jpg` (when enabled and at least one frame decoded)
      - `frames/frame_XXXXXX.<ext>` (when `sampling.save_frames` is True)
    """
    start_time = time.perf_counter()
    target_out_dir = Path(output_dir) if output_dir is not None else Path(config.paths.output_dir)
    target_out_dir.mkdir(parents=True, exist_ok=True)

    warnings: list[str] = []

    with VideoReader(video_path, strict_mp4=strict_mp4) as reader:
        metadata = reader.metadata
        if metadata.fps <= 0:
            warnings.append("Container reported non-positive FPS; timestamps may be unavailable.")
        if metadata.frame_count <= 0:
            warnings.append("Container reported zero or unknown frame count.")

        extraction = extract_and_check_frames(reader, config.sampling, config.quality_checks)

    saved_frame_files: list[str] = []
    frames_dir_str: str | None = None
    if config.sampling.save_frames and extraction.sampled_frames:
        frames_dir = target_out_dir / "frames"
        frames_dir_str = str(frames_dir)
        saved_frame_files = _save_sampled_frames(
            extraction.sampled_frames,
            frames_dir=frames_dir,
            image_format=config.sampling.image_format,
            jpeg_quality=config.sampling.jpeg_quality,
        )

    contact_sheet_path_str: str | None = None
    if config.contact_sheet.enabled:
        if extraction.sampled_frames:
            from matchvision.visualization.contact_sheet import save_contact_sheet

            cs_path = target_out_dir / config.contact_sheet.filename
            save_contact_sheet(extraction.sampled_frames, config.contact_sheet, cs_path)
            contact_sheet_path_str = str(cs_path)
        else:
            warnings.append("Contact sheet skipped because no sampled frames were decoded.")

    if extraction.failed_records_truncated:
        warnings.append(
            f"failed_frames list truncated at {config.quality_checks.max_recorded_anomalies}; "
            "see summary.failed_frames_count for exact total."
        )
    if extraction.suspicious_records_truncated:
        warnings.append(
            f"suspicious_frames list truncated at {config.quality_checks.max_recorded_anomalies}; "
            "see summary.suspicious_frames_count for exact total."
        )

    report_path = target_out_dir / "inspection_report.json"
    processing_time = time.perf_counter() - start_time

    report = InspectionReport(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        processing_time_sec=processing_time,
        video_metadata=metadata,
        summary={
            "scan_all_frames": config.quality_checks.scan_all_frames,
            "frames_checked": extraction.frames_checked,
            "successfully_decoded_frames": extraction.successfully_decoded_frames,
            "failed_frames_count": extraction.total_failed_frames,
            "suspicious_frames_count": extraction.total_suspicious_frames,
            "sampled_frames_count": len(extraction.sampled_frames),
            "has_corrupted_frames": extraction.total_failed_frames > 0,
            "has_suspicious_frames": extraction.total_suspicious_frames > 0,
            "failed_segments_count": len(extraction.failed_segments),
            "suspicious_segments_count": len(extraction.suspicious_segments),
        },
        sampling={
            "strategy": config.sampling.strategy,
            "interval_frames": config.sampling.interval_frames,
            "num_frames_requested": config.sampling.num_frames,
            "timestamps_sec_requested": list(config.sampling.timestamps_sec),
            "resize_width": config.sampling.resize_width,
            "save_frames": config.sampling.save_frames,
            "image_format": config.sampling.image_format,
            "requested_frame_indices": extraction.requested_indices,
            "sampled_frame_indices": [s.frame_index for s in extraction.sampled_frames],
            "sampled_timestamps_sec": [s.timestamp_sec for s in extraction.sampled_frames],
        },
        quality_check_thresholds={
            "low_mean_brightness": config.quality_checks.low_mean_brightness,
            "high_mean_brightness": config.quality_checks.high_mean_brightness,
            "low_std_variance": config.quality_checks.low_std_variance,
            "max_recorded_anomalies": config.quality_checks.max_recorded_anomalies,
            "note": (
                "Suspicious frames are validly decoded low-information frames "
                "(e.g., fades, dark slates) and are NOT classified as corrupted."
            ),
        },
        failed_frames=extraction.failed_frames,
        suspicious_frames=extraction.suspicious_frames,
        failed_segments=extraction.failed_segments,
        suspicious_segments=extraction.suspicious_segments,
        output_paths={
            "output_dir": str(target_out_dir),
            "report_json": str(report_path),
            "contact_sheet": contact_sheet_path_str,
            "frames_dir": frames_dir_str,
            "saved_frame_files": saved_frame_files,
        },
        warnings=warnings,
    )

    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report.to_dict(), fh, indent=2)

    logger.info("Inspection complete in %.2fs. Report saved to %s", processing_time, report_path)
    return report
