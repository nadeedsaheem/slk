"""Unit tests for YAML configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from matchvision.config import ConfigError, MatchVisionConfig, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_load_default_yaml() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    assert cfg.sampling.strategy == "uniform_count"
    assert cfg.sampling.num_frames == 16
    assert cfg.contact_sheet.enabled is True
    assert cfg.quality_checks.low_mean_brightness < cfg.quality_checks.high_mean_brightness


def test_load_colab_yaml() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "colab.yaml")
    assert cfg.quality_checks.scan_all_frames is True
    assert "/content/drive/" in cfg.paths.output_dir


def test_missing_config_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "does_not_exist.yaml")


def test_unknown_section_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("yolo:\n  model: yolov8n.pt\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Unknown top-level"):
        load_config(bad)


def test_invalid_strategy_raises() -> None:
    cfg = MatchVisionConfig()
    cfg.sampling.strategy = "random"
    with pytest.raises(ConfigError, match="Invalid sampling.strategy"):
        cfg.validate()


def test_invalid_brightness_bounds_raises() -> None:
    cfg = MatchVisionConfig()
    cfg.quality_checks.low_mean_brightness = 200.0
    cfg.quality_checks.high_mean_brightness = 100.0
    with pytest.raises(ConfigError, match="low_mean_brightness"):
        cfg.validate()
