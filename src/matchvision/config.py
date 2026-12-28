"""Configuration dataclasses and YAML loader for SLK MatchVision."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_SAMPLING_STRATEGIES = ("interval", "uniform_count", "timestamps")
VALID_IMAGE_FORMATS = ("jpg", "jpeg", "png")
VALID_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
VALID_DOMAINS = ("efootball", "real_broadcast")
VALID_PROCESS_STATES = ("active_gameplay", "uncertain", "non_gameplay")
VALID_TRACKERS = ("bytetrack", "botsort")
VALID_UNCERTAIN_POLICIES = ("track_without_new", "track_normally", "pause_and_keep")


class ConfigError(ValueError):
    """Raised when a configuration file is missing or contains invalid values."""


@dataclass
class PathsConfig:
    output_dir: str = "data/outputs/inspection"
    log_dir: str = "logs"


@dataclass
class LoggingConfig:
    level: str = "INFO"
    log_to_file: bool = False
    log_filename: str = "matchvision.log"


@dataclass
class SamplingConfig:
    strategy: str = "uniform_count"
    interval_frames: int = 25
    num_frames: int = 16
    timestamps_sec: list[float] = field(default_factory=list)
    resize_width: int | None = None
    save_frames: bool = True
    image_format: str = "jpg"
    jpeg_quality: int = 90


@dataclass
class QualityChecksConfig:
    scan_all_frames: bool = False
    low_mean_brightness: float = 8.0
    high_mean_brightness: float = 247.0
    low_std_variance: float = 3.0
    max_recorded_anomalies: int = 200


@dataclass
class ContactSheetConfig:
    enabled: bool = True
    columns: int = 4
    tile_width: int = 320
    padding: int = 6
    background_color: tuple[int, int, int] = (20, 20, 20)
    overlay_text: bool = True
    filename: str = "contact_sheet.jpg"
    jpeg_quality: int = 90


@dataclass
class PreprocessingConfig:
    target_fps: float = 30.0
    fps_tolerance: float = 0.25
    force_reencode: bool = False
    vfr_probe_packets: int = 300
    vfr_jitter_threshold_ratio: float = 0.05
    video_codec: str = "libx264"
    preset: str = "fast"
    crf: int = 18
    strip_audio: bool = True
    output_filename_suffix: str = "_30fps_cfr.mp4"


@dataclass
class HudMaskRegion:
    name: str
    box_norm: tuple[float, float, float, float]  # (x1, y1, x2, y2) in [0, 1]


@dataclass
class SceneFilterConfig:
    enabled: bool = True
    analysis_width: int = 320
    # Dark / loading screen threshold
    dark_brightness_threshold: float = 12.0
    # Pitch-green HSV bounds (OpenCV Hue in [0, 179])
    hsv_green_low: tuple[int, int, int] = (32, 35, 35)
    hsv_green_high: tuple[int, int, int] = (88, 255, 255)
    min_green_ratio_gameplay: float = 0.35
    min_green_ratio_uncertain: float = 0.20
    # Scene-cut detection via mean absolute frame difference (0-255 scale)
    scene_cut_diff_threshold: float = 38.0
    # Optional bright-white rectangular menu/popup overlay ratio
    check_popup_panels: bool = False
    white_pixel_threshold: int = 235
    white_saturation_max: int = 25
    max_white_panel_ratio_gameplay: float = 0.08
    # Temporal smoothing (hysteresis)
    min_segment_frames: int = 15
    # HUD masks (configured per source; empty for real broadcast)
    hud_masks: list[HudMaskRegion] = field(default_factory=list)
    hud_mask_iou_threshold: float = 0.5


@dataclass
class DetectionConfig:
    model_name: str = "yolo11n.pt"
    device: str = "auto"
    imgsz: int = 960
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    batch_size: int = 8
    half: bool = True
    frame_stride: int = 1
    # COCO class IDs: 0 = person, 32 = sports ball
    # Keep "person" label (do NOT automatically relabel as "player").
    class_map: dict[int, str] = field(
        default_factory=lambda: {0: "person", 32: "sports_ball"}
    )
    # Process both active_gameplay and uncertain frames by default (never silently drop uncertain).
    process_states: list[str] = field(
        default_factory=lambda: ["active_gameplay", "uncertain"]
    )
    filter_hud_detections: bool = True
    save_annotated_video: bool = True
    annotated_video_filename: str = "annotated_preview.mp4"
    annotated_max_frames: int | None = 900
    draw_hud_masks: bool = True


@dataclass
class EvaluationConfig:
    domain: str = "efootball"
    iou_threshold: float = 0.5
    map_iou_thresholds: list[float] = field(
        default_factory=lambda: [round(0.5 + 0.05 * i, 2) for i in range(10)]
    )
    expected_min_persons: int = 8
    expected_max_persons: int = 26


@dataclass
class TrackingConfig:
    tracker: str = "bytetrack"
    # Classes to track (keep strictly "person" in M3; ball tracking deferred)
    track_class_names: list[str] = field(default_factory=lambda: ["person"])
    use_hud_filtered: bool = False
    # Two-stage ByteTrack confidence thresholds
    track_high_thresh: float = 0.5
    track_low_thresh: float = 0.25
    new_track_thresh: float = 0.55
    # Association IoU thresholds (converted to cost = 1 - IoU; match if IoU >= thresh)
    match_iou_thresh: float = 0.25
    second_match_iou_thresh: float = 0.15
    unconfirmed_match_iou_thresh: float = 0.20
    # Lifecycle
    min_hits: int = 3
    # Time-based lost-track buffer (seconds), converted using actual processing FPS + timestamps
    track_buffer_sec: float = 1.0
    # Scene boundary handling
    max_frame_gap: int = 3
    reset_on_scene_cut: bool = True
    uncertain_policy: str = "track_without_new"
    max_uncertain_duration_sec: float = 2.0
    # BoT-SORT Camera Motion Compensation (CMC) settings (unused by ByteTrack)
    cmc_enabled: bool = True
    cmc_downscale: float = 2.0
    cmc_max_features: int = 300
    cmc_min_features: int = 20
    cmc_ransac_reproj_thresh: float = 3.0
    cmc_min_inliers: int = 12
    cmc_min_inlier_ratio: float = 0.45
    cmc_max_translation_px: float = 120.0
    cmc_max_rotation_deg: float = 10.0
    cmc_scale_min: float = 0.85
    cmc_scale_max: float = 1.15
    cmc_box_mask_padding_px: int = 6
    # Optional frame range filter for apples-to-apples comparisons (null = full video)
    start_frame: int | None = None
    end_frame: int | None = None
    # Output & visualization
    export_csv: bool = True
    include_lost_in_jsonl: bool = True
    include_lost_in_csv: bool = False
    save_annotated_video: bool = True
    annotated_video_filename: str = "tracked_preview.mp4"
    annotated_start_frame: int = 0
    annotated_max_frames: int | None = 900
    trail_length: int = 30
    draw_lost_tracks: bool = False


@dataclass
class MatchVisionConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    quality_checks: QualityChecksConfig = field(default_factory=QualityChecksConfig)
    contact_sheet: ContactSheetConfig = field(default_factory=ContactSheetConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    scene_filter: SceneFilterConfig = field(default_factory=SceneFilterConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)

    def validate(self) -> None:
        """Validate configuration values and raise ConfigError on invalid entries."""
        level = self.logging.level.upper()
        if level not in VALID_LOG_LEVELS:
            raise ConfigError(
                f"Invalid logging.level '{self.logging.level}'. Expected one of {VALID_LOG_LEVELS}."
            )
        self.logging.level = level

        if self.sampling.strategy not in VALID_SAMPLING_STRATEGIES:
            raise ConfigError(
                f"Invalid sampling.strategy '{self.sampling.strategy}'. "
                f"Expected one of {VALID_SAMPLING_STRATEGIES}."
            )
        if self.sampling.interval_frames < 1:
            raise ConfigError("sampling.interval_frames must be >= 1.")
        if self.sampling.num_frames < 1:
            raise ConfigError("sampling.num_frames must be >= 1.")
        if any(t < 0 for t in self.sampling.timestamps_sec):
            raise ConfigError("sampling.timestamps_sec values must be >= 0.")
        if self.sampling.resize_width is not None and self.sampling.resize_width < 1:
            raise ConfigError("sampling.resize_width must be null or >= 1.")
        img_fmt = self.sampling.image_format.lower().lstrip(".")
        if img_fmt not in VALID_IMAGE_FORMATS:
            raise ConfigError(
                f"Invalid sampling.image_format '{self.sampling.image_format}'. "
                f"Expected one of {VALID_IMAGE_FORMATS}."
            )
        self.sampling.image_format = img_fmt
        if not (1 <= self.sampling.jpeg_quality <= 100):
            raise ConfigError("sampling.jpeg_quality must be between 1 and 100.")

        if not (0.0 <= self.quality_checks.low_mean_brightness <= 255.0):
            raise ConfigError("quality_checks.low_mean_brightness must be between 0 and 255.")
        if not (0.0 <= self.quality_checks.high_mean_brightness <= 255.0):
            raise ConfigError("quality_checks.high_mean_brightness must be between 0 and 255.")
        if self.quality_checks.low_mean_brightness >= self.quality_checks.high_mean_brightness:
            raise ConfigError(
                "quality_checks.low_mean_brightness must be < high_mean_brightness."
            )
        if self.quality_checks.low_std_variance < 0.0:
            raise ConfigError("quality_checks.low_std_variance must be >= 0.")
        if self.quality_checks.max_recorded_anomalies < 0:
            raise ConfigError("quality_checks.max_recorded_anomalies must be >= 0.")

        if self.contact_sheet.columns < 1:
            raise ConfigError("contact_sheet.columns must be >= 1.")
        if self.contact_sheet.tile_width < 16:
            raise ConfigError("contact_sheet.tile_width must be >= 16.")
        if self.contact_sheet.padding < 0:
            raise ConfigError("contact_sheet.padding must be >= 0.")
        if len(self.contact_sheet.background_color) != 3 or any(
            not (0 <= c <= 255) for c in self.contact_sheet.background_color
        ):
            raise ConfigError("contact_sheet.background_color must be 3 integers in [0, 255].")
        if not (1 <= self.contact_sheet.jpeg_quality <= 100):
            raise ConfigError("contact_sheet.jpeg_quality must be between 1 and 100.")

        # Preprocessing validation
        if self.preprocessing.target_fps <= 0:
            raise ConfigError("preprocessing.target_fps must be > 0.")
        if self.preprocessing.fps_tolerance < 0:
            raise ConfigError("preprocessing.fps_tolerance must be >= 0.")
        if self.preprocessing.vfr_probe_packets < 10:
            raise ConfigError("preprocessing.vfr_probe_packets must be >= 10.")
        if not (0 <= self.preprocessing.crf <= 51):
            raise ConfigError("preprocessing.crf must be between 0 and 51.")

        # Scene filter validation
        if self.scene_filter.analysis_width < 32:
            raise ConfigError("scene_filter.analysis_width must be >= 32.")
        if not (0.0 <= self.scene_filter.min_green_ratio_uncertain <= 1.0):
            raise ConfigError("scene_filter.min_green_ratio_uncertain must be in [0, 1].")
        if not (0.0 <= self.scene_filter.min_green_ratio_gameplay <= 1.0):
            raise ConfigError("scene_filter.min_green_ratio_gameplay must be in [0, 1].")
        if (
            self.scene_filter.min_green_ratio_uncertain
            > self.scene_filter.min_green_ratio_gameplay
        ):
            raise ConfigError(
                "scene_filter.min_green_ratio_uncertain must be <= min_green_ratio_gameplay."
            )
        if self.scene_filter.min_segment_frames < 1:
            raise ConfigError("scene_filter.min_segment_frames must be >= 1.")
        for mask in self.scene_filter.hud_masks:
            x1, y1, x2, y2 = mask.box_norm
            if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
                raise ConfigError(
                    f"HUD mask '{mask.name}' box_norm must satisfy 0<=x1<x2<=1 and 0<=y1<y2<=1."
                )

        # Detection validation
        if self.detection.imgsz < 32:
            raise ConfigError("detection.imgsz must be >= 32.")
        if not (0.0 < self.detection.conf_threshold <= 1.0):
            raise ConfigError("detection.conf_threshold must be in (0, 1].")
        if not (0.0 < self.detection.iou_threshold <= 1.0):
            raise ConfigError("detection.iou_threshold must be in (0, 1].")
        if self.detection.batch_size < 1:
            raise ConfigError("detection.batch_size must be >= 1.")
        if self.detection.frame_stride < 1:
            raise ConfigError("detection.frame_stride must be >= 1.")
        for state in self.detection.process_states:
            if state not in VALID_PROCESS_STATES:
                raise ConfigError(
                    f"Invalid detection.process_states entry '{state}'. "
                    f"Expected one of {VALID_PROCESS_STATES}."
                )

        # Evaluation validation
        if self.evaluation.domain not in VALID_DOMAINS:
            raise ConfigError(
                f"Invalid evaluation.domain '{self.evaluation.domain}'. "
                f"Expected one of {VALID_DOMAINS}."
            )
        if not (0.0 < self.evaluation.iou_threshold <= 1.0):
            raise ConfigError("evaluation.iou_threshold must be in (0, 1].")

        # Tracking validation
        if self.tracking.tracker not in VALID_TRACKERS:
            raise ConfigError(
                f"Invalid tracking.tracker '{self.tracking.tracker}'. "
                f"Expected one of {VALID_TRACKERS}."
            )
        if not (0.0 <= self.tracking.track_low_thresh <= self.tracking.track_high_thresh <= 1.0):
            raise ConfigError(
                "tracking thresholds must satisfy 0 <= track_low_thresh <= track_high_thresh <= 1."
            )
        if not (0.0 <= self.tracking.new_track_thresh <= 1.0):
            raise ConfigError("tracking.new_track_thresh must be in [0, 1].")
        if self.tracking.min_hits < 1:
            raise ConfigError("tracking.min_hits must be >= 1.")
        if self.tracking.track_buffer_sec < 0.0:
            raise ConfigError("tracking.track_buffer_sec must be >= 0.")
        if self.tracking.max_frame_gap < 1:
            raise ConfigError("tracking.max_frame_gap must be >= 1.")
        if self.tracking.uncertain_policy not in VALID_UNCERTAIN_POLICIES:
            raise ConfigError(
                f"Invalid tracking.uncertain_policy '{self.tracking.uncertain_policy}'. "
                f"Expected one of {VALID_UNCERTAIN_POLICIES}."
            )
        if self.tracking.max_uncertain_duration_sec < 0.0:
            raise ConfigError("tracking.max_uncertain_duration_sec must be >= 0.")
        if self.tracking.trail_length < 0:
            raise ConfigError("tracking.trail_length must be >= 0.")
        if self.tracking.annotated_start_frame < 0:
            raise ConfigError("tracking.annotated_start_frame must be >= 0.")
        if self.tracking.cmc_downscale < 1.0:
            raise ConfigError("tracking.cmc_downscale must be >= 1.0.")
        if self.tracking.cmc_min_features < 4:
            raise ConfigError("tracking.cmc_min_features must be >= 4.")
        if self.tracking.cmc_min_inliers < 3:
            raise ConfigError("tracking.cmc_min_inliers must be >= 3.")
        if not (0.0 < self.tracking.cmc_min_inlier_ratio <= 1.0):
            raise ConfigError("tracking.cmc_min_inlier_ratio must be in (0, 1].")
        if self.tracking.cmc_max_translation_px <= 0:
            raise ConfigError("tracking.cmc_max_translation_px must be > 0.")
        if self.tracking.cmc_max_rotation_deg <= 0:
            raise ConfigError("tracking.cmc_max_rotation_deg must be > 0.")
        if not (0.0 < self.tracking.cmc_scale_min <= self.tracking.cmc_scale_max):
            raise ConfigError("tracking scale bounds must satisfy 0 < cmc_scale_min <= cmc_scale_max.")


def _section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"Configuration section '{key}' must be a mapping.")
    return value


def _build_dataclass(cls: type[Any], data: dict[str, Any], section_name: str) -> Any:
    valid_fields = set(cls.__dataclass_fields__.keys())
    unknown = set(data.keys()) - valid_fields
    if unknown:
        raise ConfigError(f"Unknown key(s) in '{section_name}': {sorted(unknown)}")
    return cls(**data)


def load_config(config_path: str | Path) -> MatchVisionConfig:
    """Load and validate a YAML configuration file into MatchVisionConfig."""
    path = Path(config_path)
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")
    if not path.is_file():
        raise ConfigError(f"Configuration path is not a file: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError(f"Top-level YAML content must be a mapping: {path}")

    allowed_sections = {
        "paths",
        "logging",
        "sampling",
        "quality_checks",
        "contact_sheet",
        "preprocessing",
        "scene_filter",
        "detection",
        "evaluation",
        "tracking",
    }
    unknown_sections = set(raw.keys()) - allowed_sections
    if unknown_sections:
        raise ConfigError(f"Unknown top-level config section(s): {sorted(unknown_sections)}")

    cs_raw = dict(_section(raw, "contact_sheet"))
    if "background_color" in cs_raw:
        bg = cs_raw["background_color"]
        if not isinstance(bg, (list, tuple)):
            raise ConfigError("contact_sheet.background_color must be a list of 3 integers.")
        cs_raw["background_color"] = tuple(int(v) for v in bg)

    sf_raw = dict(_section(raw, "scene_filter"))
    if "hsv_green_low" in sf_raw:
        sf_raw["hsv_green_low"] = tuple(int(v) for v in sf_raw["hsv_green_low"])
    if "hsv_green_high" in sf_raw:
        sf_raw["hsv_green_high"] = tuple(int(v) for v in sf_raw["hsv_green_high"])
    if "hud_masks" in sf_raw:
        parsed_masks: list[HudMaskRegion] = []
        for entry in sf_raw["hud_masks"] or []:
            if not isinstance(entry, dict) or "name" not in entry or "box_norm" not in entry:
                raise ConfigError("Each scene_filter.hud_masks entry needs 'name' and 'box_norm'.")
            box = tuple(float(v) for v in entry["box_norm"])
            if len(box) != 4:
                raise ConfigError(f"HUD mask '{entry['name']}' box_norm must have 4 coordinates.")
            parsed_masks.append(HudMaskRegion(name=str(entry["name"]), box_norm=box))
        sf_raw["hud_masks"] = parsed_masks

    det_raw = dict(_section(raw, "detection"))
    if "class_map" in det_raw:
        det_raw["class_map"] = {int(k): str(v) for k, v in det_raw["class_map"].items()}

    config = MatchVisionConfig(
        paths=_build_dataclass(PathsConfig, _section(raw, "paths"), "paths"),
        logging=_build_dataclass(LoggingConfig, _section(raw, "logging"), "logging"),
        sampling=_build_dataclass(SamplingConfig, _section(raw, "sampling"), "sampling"),
        quality_checks=_build_dataclass(
            QualityChecksConfig, _section(raw, "quality_checks"), "quality_checks"
        ),
        contact_sheet=_build_dataclass(ContactSheetConfig, cs_raw, "contact_sheet"),
        preprocessing=_build_dataclass(
            PreprocessingConfig, _section(raw, "preprocessing"), "preprocessing"
        ),
        scene_filter=_build_dataclass(SceneFilterConfig, sf_raw, "scene_filter"),
        detection=_build_dataclass(DetectionConfig, det_raw, "detection"),
        evaluation=_build_dataclass(EvaluationConfig, _section(raw, "evaluation"), "evaluation"),
        tracking=_build_dataclass(TrackingConfig, _section(raw, "tracking"), "tracking"),
    )
    config.validate()
    return config
