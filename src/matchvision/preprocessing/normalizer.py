"""Non-destructive video frame-rate probing and CFR normalization via FFmpeg."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from matchvision.config import PreprocessingConfig
from matchvision.ingestion.video_reader import VideoReader
from matchvision.preprocessing.models import FrameRateProbeResult, PreprocessManifest

logger = logging.getLogger("matchvision.preprocessing.normalizer")


class PreprocessingError(RuntimeError):
    """Raised when FFmpeg/FFprobe is unavailable or video normalization fails."""


def _parse_rational_fps(value: str | None) -> float | None:
    if not value or value in {"0/0", "N/A"}:
        return None
    try:
        frac = Fraction(value)
        if frac <= 0:
            return None
        return round(float(frac), 4)
    except (ValueError, ZeroDivisionError):
        return None


def analyze_pts_deltas(
    pts_times: list[float],
    jitter_threshold_ratio: float = 0.05,
) -> tuple[float | None, float | None, float | None, bool | None]:
    """Analyze presentation timestamp deltas to detect true variable frame rate.

    Returns (median_delta_sec, std_delta_sec, jitter_ratio, is_vfr_confirmed).
    Requires at least 5 sorted timestamps to draw a conclusion.
    """
    if len(pts_times) < 5:
        return None, None, None, None

    sorted_pts = np.sort(np.asarray(pts_times, dtype=np.float64))
    deltas = np.diff(sorted_pts)
    positive_deltas = deltas[deltas > 1e-6]
    if positive_deltas.size < 4:
        return None, None, None, None

    median_dt = float(np.median(positive_deltas))
    std_dt = float(np.std(positive_deltas))
    jitter_ratio = std_dt / median_dt if median_dt > 0 else 0.0
    is_vfr = jitter_ratio > jitter_threshold_ratio
    return round(median_dt, 6), round(std_dt, 6), round(jitter_ratio, 5), is_vfr


def probe_frame_rate(
    video_path: str | Path,
    config: PreprocessingConfig,
) -> FrameRateProbeResult:
    """Probe container frame-rate headers and packet PTS timestamps via ffprobe.

    Does NOT assume `r_frame_rate != avg_frame_rate` alone proves VFR; actual PTS
    timestamp jitter is checked when ffprobe is available.
    """
    path = Path(video_path)
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin is None:
        return FrameRateProbeResult(
            r_frame_rate=None,
            avg_frame_rate=None,
            header_rate_mismatch=False,
            pts_samples_count=0,
            median_pts_delta_sec=None,
            pts_delta_std_sec=None,
            pts_jitter_ratio=None,
            is_vfr_confirmed=None,
            probe_method="unavailable",
            notes=["ffprobe not found on PATH; cannot inspect packet PTS timestamps."],
        )

    notes: list[str] = []
    # 1. Stream header rates
    stream_cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=r_frame_rate,avg_frame_rate",
        "-of",
        "json",
        str(path),
    ]
    stream_proc = subprocess.run(stream_cmd, capture_output=True, text=True, check=False)
    r_fps: float | None = None
    avg_fps: float | None = None
    if stream_proc.returncode == 0:
        data = json.loads(stream_proc.stdout or "{}")
        streams = data.get("streams") or []
        if streams:
            r_fps = _parse_rational_fps(streams[0].get("r_frame_rate"))
            avg_fps = _parse_rational_fps(streams[0].get("avg_frame_rate"))
    else:
        notes.append(f"ffprobe stream header probe failed: {stream_proc.stderr.strip()}")

    header_mismatch = False
    if r_fps is not None and avg_fps is not None:
        header_mismatch = abs(r_fps - avg_fps) > config.fps_tolerance
        if header_mismatch:
            notes.append(
                f"Header rates differ (r_frame_rate={r_fps}, avg_frame_rate={avg_fps}); "
                "relying on PTS deltas rather than headers alone."
            )

    # 2. Packet PTS delta analysis (first N packets)
    pts_cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-read_intervals",
        f"%+#{config.vfr_probe_packets}",
        "-show_entries",
        "packet=pts_time",
        "-of",
        "json",
        str(path),
    ]
    pts_proc = subprocess.run(pts_cmd, capture_output=True, text=True, check=False)
    pts_times: list[float] = []
    if pts_proc.returncode == 0:
        pdata = json.loads(pts_proc.stdout or "{}")
        for pkt in pdata.get("packets") or []:
            raw_pts = pkt.get("pts_time")
            if raw_pts is not None:
                try:
                    pts_times.append(float(raw_pts))
                except ValueError:
                    continue
    else:
        notes.append(f"ffprobe packet PTS probe failed: {pts_proc.stderr.strip()}")

    median_dt, std_dt, jitter_ratio, is_vfr = analyze_pts_deltas(
        pts_times,
        jitter_threshold_ratio=config.vfr_jitter_threshold_ratio,
    )

    if is_vfr is None:
        notes.append("Insufficient PTS samples to confirm or rule out VFR.")
    elif is_vfr:
        notes.append(
            f"PTS jitter ratio {jitter_ratio:.4f} exceeds threshold "
            f"{config.vfr_jitter_threshold_ratio:.4f}; variable frame rate confirmed."
        )
    else:
        notes.append(
            f"PTS jitter ratio {jitter_ratio:.4f} is within threshold "
            f"{config.vfr_jitter_threshold_ratio:.4f}; timestamps appear constant."
        )

    return FrameRateProbeResult(
        r_frame_rate=r_fps,
        avg_frame_rate=avg_fps,
        header_rate_mismatch=header_mismatch,
        pts_samples_count=len(pts_times),
        median_pts_delta_sec=median_dt,
        pts_delta_std_sec=std_dt,
        pts_jitter_ratio=jitter_ratio,
        is_vfr_confirmed=is_vfr,
        probe_method="ffprobe_pts_and_headers",
        notes=notes,
    )


def should_normalize_video(
    source_fps: float,
    probe: FrameRateProbeResult,
    config: PreprocessingConfig,
) -> tuple[bool, str]:
    """Decide whether CFR normalization / transcoding is actually necessary."""
    if config.force_reencode:
        return True, "force_reencode_enabled"
    if probe.is_vfr_confirmed is True:
        return True, "vfr_confirmed_by_pts_jitter"
    if abs(source_fps - config.target_fps) > config.fps_tolerance:
        return (
            True,
            f"fps_mismatch_source_{source_fps:.3f}_vs_target_{config.target_fps:.3f}",
        )
    if probe.is_vfr_confirmed is None and probe.header_rate_mismatch:
        return True, "unverified_pts_with_header_rate_mismatch"
    return False, "already_matches_target_cfr"


def build_ffmpeg_cfr_command(
    source_path: Path,
    output_path: Path,
    config: PreprocessingConfig,
    ffmpeg_bin: str = "ffmpeg",
) -> list[str]:
    """Construct the FFmpeg command for non-destructive CFR normalization."""
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(source_path),
        "-vsync",
        "cfr",
        "-r",
        f"{config.target_fps:g}",
        "-c:v",
        config.video_codec,
        "-preset",
        config.preset,
        "-crf",
        str(config.crf),
        "-pix_fmt",
        "yuv420p",
    ]
    if config.strip_audio:
        cmd.append("-an")
    cmd.extend(["-movflags", "+faststart", str(output_path)])
    return cmd


def build_frame_mapping(
    source_fps: float,
    source_frame_count: int,
    output_fps: float,
    output_frame_count: int,
    conversion_performed: bool,
) -> dict[str, Any]:
    """Build deterministic source-to-processed frame mapping metadata."""
    ratio = (source_fps / output_fps) if output_fps > 0 else 1.0
    return {
        "conversion_performed": conversion_performed,
        "identity_mapping": not conversion_performed,
        "source_fps": source_fps,
        "output_fps": output_fps,
        "source_to_output_fps_ratio": round(ratio, 6),
        "source_frame_count": source_frame_count,
        "output_frame_count": output_frame_count,
        "timestamp_formula": "source_timestamp_sec = processed_frame_index / output_fps",
        "source_frame_estimate_formula": (
            "estimated_source_frame = round(processed_frame_index * source_fps / output_fps)"
        ),
    }


def map_processed_to_source_frame(
    processed_frame_index: int,
    source_fps: float,
    output_fps: float,
    source_frame_count: int | None = None,
) -> tuple[int, float]:
    """Map a processed CFR frame index back to (estimated_source_frame_idx, timestamp_sec)."""
    if output_fps <= 0:
        raise ValueError(f"output_fps must be > 0, got {output_fps}.")
    ts = processed_frame_index / output_fps
    src_idx = int(round(ts * source_fps)) if source_fps > 0 else processed_frame_index
    if source_frame_count is not None and source_frame_count > 0:
        src_idx = max(0, min(source_frame_count - 1, src_idx))
    return src_idx, round(ts, 4)


def normalize_video(
    video_path: str | Path,
    output_dir: str | Path,
    config: PreprocessingConfig,
) -> PreprocessManifest:
    """Inspect source frame rate and normalize to CFR only when necessary.

    Never modifies or overwrites the original video. Always writes
    `preprocess_manifest.json` inside `output_dir`.
    """
    start_time = time.perf_counter()
    source_path = Path(video_path).resolve()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    with VideoReader(source_path) as reader:
        src_meta = reader.metadata

    probe = probe_frame_rate(source_path, config)
    needs_conversion, reason = should_normalize_video(src_meta.fps, probe, config)

    output_video_path = source_path
    out_fps = src_meta.fps
    out_frame_count = src_meta.frame_count
    out_duration = src_meta.duration_sec

    if needs_conversion:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise PreprocessingError(
                "CFR normalization is required "
                f"({reason}), but 'ffmpeg' was not found on PATH. "
                "Run preprocessing on Google Colab (where ffmpeg is preinstalled) "
                "or install FFmpeg locally."
            )

        candidate_out = out_dir / f"{source_path.stem}{config.output_filename_suffix}"
        if candidate_out.resolve() == source_path:
            raise PreprocessingError(
                "Refusing to overwrite the original source video. "
                "Choose a different output directory or suffix."
            )

        cmd = build_ffmpeg_cfr_command(source_path, candidate_out, config, ffmpeg_bin=ffmpeg_bin)
        logger.info("Normalizing %s -> %s (%s)", source_path.name, candidate_out.name, reason)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise PreprocessingError(
                f"FFmpeg normalization failed (exit {proc.returncode}): {proc.stderr[-800:]}"
            )

        output_video_path = candidate_out.resolve()
        with VideoReader(output_video_path) as out_reader:
            out_meta = out_reader.metadata
        out_fps = out_meta.fps
        out_frame_count = out_meta.frame_count
        out_duration = out_meta.duration_sec
        logger.info(
            "Normalization complete: %d frames @ %.3f FPS (%.2fs).",
            out_frame_count,
            out_fps,
            out_duration,
        )
    else:
        logger.info(
            "Skipping conversion for %s (%s); preserving source file.",
            source_path.name,
            reason,
        )

    duration_delta = out_duration - src_meta.duration_sec
    if abs(duration_delta) > 0.5:
        warnings.append(
            f"Duration changed by {duration_delta:+.3f}s after normalization; inspect timestamps."
        )
    if probe.is_vfr_confirmed is None:
        warnings.append(
            "VFR status could not be confirmed from packet PTS samples; see probe.notes."
        )

    manifest = PreprocessManifest(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        source_video=str(source_path),
        output_video=str(output_video_path),
        conversion_performed=needs_conversion,
        conversion_reason=reason,
        target_fps=config.target_fps,
        source_fps=src_meta.fps,
        source_frame_count=src_meta.frame_count,
        source_duration_sec=src_meta.duration_sec,
        output_fps=out_fps,
        output_frame_count=out_frame_count,
        output_duration_sec=out_duration,
        duration_delta_sec=duration_delta,
        processing_time_sec=time.perf_counter() - start_time,
        probe=probe,
        frame_mapping=build_frame_mapping(
            source_fps=src_meta.fps,
            source_frame_count=src_meta.frame_count,
            output_fps=out_fps,
            output_frame_count=out_frame_count,
            conversion_performed=needs_conversion,
        ),
        warnings=warnings,
    )

    manifest_path = out_dir / "preprocess_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest.to_dict(), fh, indent=2)

    logger.info("Wrote preprocessing manifest to %s", manifest_path)
    return manifest
