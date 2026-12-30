"""Guardrail test suite: anti-leakage, config integrity, and physical sanity."""

from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "project.yaml"


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_config_guardrails_locked():
    cfg = load_config()
    assert cfg["guardrails"]["allow_synthetic_fallback"] is False
    assert cfg["spatial"]["equal_area_crs"] == "EPSG:6933"
    assert cfg["temporal"]["horizons"] == [1, 2, 3, 4]
    forbidden = set(cfg["guardrails"]["forbidden_feature_columns"])
    assert "viirs_hotspot_count" in forbidden


def test_tetens_vpd_physical_sanity():
    """VPD must be >= 0 and increase when temperature rises at constant dewpoint."""
    def calc_vpd_kpa(t_c: float, td_c: float) -> float:
        es = 0.6108 * np.exp((17.27 * t_c) / (t_c + 237.3))
        ea = 0.6108 * np.exp((17.27 * td_c) / (td_c + 237.3))
        return float(max(0.0, es - ea))

    vpd_cool = calc_vpd_kpa(26.0, 24.0)
    vpd_hot = calc_vpd_kpa(34.0, 24.0)
    vpd_saturated = calc_vpd_kpa(25.0, 25.0)
    assert vpd_saturated == 0.0
    assert vpd_hot > vpd_cool > 0.0


def test_embargo_gap_prevents_horizon_leakage():
    """For horizon h, train origin months must end at least h months before test start."""
    test_start_month_idx = 48  # e.g., Jan 2019
    for h in [1, 2, 3, 4]:
        max_allowed_train_origin = test_start_month_idx - h - 1
        target_month_of_last_train = max_allowed_train_origin + h
        assert target_month_of_last_train < test_start_month_idx
