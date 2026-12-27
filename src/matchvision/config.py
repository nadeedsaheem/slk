"""Configuration dataclasses and YAML loader for SLK MatchVision."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_SAMPLING_STRATEGIES = ("interval", "uniform_count", "timestamps")
VALID_IMAGE_FORMATS = ("jpg", "jpeg", "png")
VALID_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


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
class MatchVisionConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    quality_checks: QualityChecksConfig = field(default_factory=QualityChecksConfig)
    contact_sheet: ContactSheetConfig = field(default_factory=ContactSheetConfig)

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

    allowed_sections = {"paths", "logging", "sampling", "quality_checks", "contact_sheet"}
    unknown_sections = set(raw.keys()) - allowed_sections
    if unknown_sections:
        raise ConfigError(f"Unknown top-level config section(s): {sorted(unknown_sections)}")

    cs_raw = dict(_section(raw, "contact_sheet"))
    if "background_color" in cs_raw:
        bg = cs_raw["background_color"]
        if not isinstance(bg, (list, tuple)):
            raise ConfigError("contact_sheet.background_color must be a list of 3 integers.")
        cs_raw["background_color"] = tuple(int(v) for v in bg)

    config = MatchVisionConfig(
        paths=_build_dataclass(PathsConfig, _section(raw, "paths"), "paths"),
        logging=_build_dataclass(LoggingConfig, _section(raw, "logging"), "logging"),
        sampling=_build_dataclass(SamplingConfig, _section(raw, "sampling"), "sampling"),
        quality_checks=_build_dataclass(
            QualityChecksConfig, _section(raw, "quality_checks"), "quality_checks"
        ),
        contact_sheet=_build_dataclass(ContactSheetConfig, cs_raw, "contact_sheet"),
    )
    config.validate()
    return config
