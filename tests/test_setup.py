"""Phase 0 workspace setup, configuration loader, and CRS verification tests."""

from __future__ import annotations

from pathlib import Path
import math

import pyproj

from src.config import (
    DATA_DIR,
    FIGURES_DIR,
    INTERIM_DATA_DIR,
    METRICS_DIR,
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    load_env_file,
    load_project_config,
)


def test_expected_project_directories_exist() -> None:
    expected = [
        PROJECT_ROOT / "configs",
        DATA_DIR,
        RAW_DATA_DIR,
        INTERIM_DATA_DIR,
        PROCESSED_DATA_DIR,
        PROJECT_ROOT / "notebooks",
        PROJECT_ROOT / "src",
        PROJECT_ROOT / "tests",
        OUTPUTS_DIR,
        FIGURES_DIR,
        METRICS_DIR,
    ]
    for directory in expected:
        assert directory.is_dir(), f"Missing required project directory: {directory}"


def test_config_loader_enforces_guardrails() -> None:
    cfg = load_project_config()
    assert cfg["project"]["name"] == "kalteng-peat-drought-multihorizon"
    assert cfg["guardrails"]["allow_synthetic_fallback"] is False
    assert cfg["spatial"]["equal_area_crs"] == "EPSG:6933"
    assert cfg["spatial"]["min_land_fraction"] == 0.70


def test_equal_area_crs_epsg6933_projects_central_kalimantan() -> None:
    cfg = load_project_config()
    crs = pyproj.CRS.from_user_input(cfg["spatial"]["equal_area_crs"])
    assert crs.is_projected
    assert crs.axis_info[0].unit_name.lower() in {"metre", "meter"}

    transformer = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x_m, y_m = transformer.transform(113.9213, -2.2136)
    assert math.isfinite(x_m) and math.isfinite(y_m)
    assert abs(x_m) > 1_000_000
    assert y_m < 0


def test_load_env_file_parses_and_preserves_existing_env(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment line\n"
        "SAMPLE_A=alpha\n"
        "SAMPLE_B=\"quoted_beta\"\n"
        "EXISTING_KEY=from_file\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("SAMPLE_A", raising=False)
    monkeypatch.delenv("SAMPLE_B", raising=False)
    monkeypatch.setenv("EXISTING_KEY", "already_set")

    loaded = load_env_file(env_file)
    assert loaded == ["SAMPLE_A", "SAMPLE_B"]
    assert Path(env_file).is_file()
    import os

    assert os.environ["SAMPLE_A"] == "alpha"
    assert os.environ["SAMPLE_B"] == "quoted_beta"
    assert os.environ["EXISTING_KEY"] == "already_set"
