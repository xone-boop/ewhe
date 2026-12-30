"""Centralized project path, configuration, and local environment helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "project.yaml"

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"


def load_project_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load and validate the single-source-of-truth project YAML configuration."""
    path = config_path or CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Project config file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    if not isinstance(config, dict):
        raise ValueError(f"Invalid YAML root structure in {path}")

    required_sections = ("project", "spatial", "temporal", "target", "validation", "guardrails")
    missing = [section for section in required_sections if section not in config]
    if missing:
        raise ValueError(f"Missing required config sections in {path}: {missing}")

    if config["guardrails"].get("allow_synthetic_fallback") is not False:
        raise ValueError("Guardrail violation: allow_synthetic_fallback must be false.")

    return config


def load_env_file(env_path: Path | None = None, *, override: bool = False) -> list[str]:
    """Load KEY=VALUE pairs from a local .env file into os.environ.

    Returns only the list of loaded key names (never prints or returns secret values).
    """
    path = env_path or (PROJECT_ROOT / ".env")
    if not path.is_file():
        return []

    loaded_keys: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            if not key:
                continue
            if override or key not in os.environ:
                os.environ[key] = value
                loaded_keys.append(key)
    return loaded_keys


def get_gee_project_id() -> str | None:
    """Return the configured Google Earth Engine Cloud Project ID, if set."""
    load_env_file()
    value = os.environ.get("GEE_PROJECT_ID", "").strip()
    return value or None


def crs_to_gee_wkt(crs_str: str) -> str:
    """Convert an EPSG CRS code (e.g., EPSG:6933) to WKT1_GDAL accepted by GEE GeoTools."""
    import pyproj

    return pyproj.CRS.from_user_input(crs_str).to_wkt("WKT1_GDAL")
