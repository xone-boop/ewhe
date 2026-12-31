"""Guardrail test suite: anti-leakage, config integrity, physical sanity, and Gate 2 checks."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.clean_utils import compute_vpd_kpa
from src.config import PROCESSED_DATA_DIR

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "project.yaml"

features_mod = importlib.import_module("src.04_features")


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_config_guardrails_locked() -> None:
    cfg = load_config()
    assert cfg["guardrails"]["allow_synthetic_fallback"] is False
    assert cfg["spatial"]["equal_area_crs"] == "EPSG:6933"
    assert cfg["temporal"]["horizons"] == [1, 2, 3, 4]
    assert cfg["target"]["column"] in {"sm_rootzone", "sm_surface"}
    forbidden = set(cfg["guardrails"]["forbidden_feature_columns"])
    assert "viirs_hotspot_count" in forbidden
    assert "viirs_frp_sum" in forbidden


def test_feature_list_has_zero_forbidden_or_validator_columns() -> None:
    cfg = load_config()
    features_mod.assert_no_forbidden_features(features_mod.FEATURE_COLUMNS, cfg)
    with pytest.raises(AssertionError):
        features_mod.assert_no_forbidden_features(
            list(features_mod.FEATURE_COLUMNS) + ["viirs_hotspot_count"], cfg
        )
    with pytest.raises(AssertionError):
        features_mod.assert_no_forbidden_features(
            list(features_mod.FEATURE_COLUMNS) + ["centroid_lat"], cfg
        )


def test_tetens_vpd_physical_sanity() -> None:
    """VPD must be >= 0 and increase when temperature rises at constant dewpoint."""
    vpd_cool = float(compute_vpd_kpa(np.array([26.0]), np.array([24.0]))[0])
    vpd_hot = float(compute_vpd_kpa(np.array([34.0]), np.array([24.0]))[0])
    vpd_saturated = float(compute_vpd_kpa(np.array([25.0]), np.array([25.0]))[0])
    vpd_inverted = float(compute_vpd_kpa(np.array([24.0]), np.array([25.0]))[0])
    assert vpd_saturated == 0.0
    assert vpd_inverted == 0.0
    assert vpd_hot > vpd_cool > 0.0


def _make_mini_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a small deterministic fixture strictly for unit testing leakage invariants."""
    rng = np.random.default_rng(42)
    months = pd.date_range("2015-04-01", "2020-12-01", freq="MS")
    rows = []
    for g_idx, blk in enumerate([0, 0, 1, 1]):
        gid = f"G{g_idx}"
        for ym in months:
            season = 0.1 * np.sin(2 * np.pi * ym.month / 12.0)
            sm = float(np.clip(0.55 + season + rng.normal(0, 0.04), 0.1, 0.9))
            rain = float(max(5.0, 220.0 + 80.0 * np.sin(2 * np.pi * ym.month / 12.0) + rng.normal(0, 30)))
            rows.append(
                {
                    "grid_id": gid,
                    "year_month": ym,
                    "year": ym.year,
                    "month": ym.month,
                    "spatial_block_id": blk,
                    "peat_fraction": 0.65,
                    "peat_thickness_cm": 240.0,
                    "sm_rootzone": sm,
                    "rain_30d": rain,
                    "rain_60d": rain * 2.0,
                    "rain_90d": rain * 3.0,
                    "dry_days_30d": 10.0,
                    "t2m_c": 27.0,
                    "d2m_c": 23.5,
                    "vpd_kpa": 0.65,
                    "vpd_60d": 0.65,
                    "oni": 0.2,
                    "oni_lag1": 0.1,
                    "oni_lag2": 0.0,
                    "dmi": 0.1,
                    "dmi_lag1": 0.0,
                    "dmi_lag2": -0.1,
                    "viirs_hotspot_count": 3,
                    "viirs_frp_sum": 12.0,
                }
            )
    panel = pd.DataFrame(rows)
    neighbors = pd.DataFrame(
        [
            ("G0", "G1"), ("G1", "G0"),
            ("G1", "G2"), ("G2", "G1"),
            ("G2", "G3"), ("G3", "G2"),
        ],
        columns=["grid_id", "neighbor_id"],
    )
    return panel, neighbors


def test_expanding_window_embargo_and_zero_future_leakage() -> None:
    """Mutating post-origin months (t > test_start - h) must not alter train, clim, or origin X."""
    panel, neighbors = _make_mini_panel()
    base_orig = features_mod.add_causal_base_features(panel, neighbors, "sm_rootzone")

    for h in [1, 2, 3, 4]:
        test_start = pd.Timestamp("2019-01-01")
        origin_cutoff = test_start - pd.DateOffset(months=h)

        # Perturb EVERY observation strictly AFTER earliest test origin (origin_cutoff),
        # including intermediate months between origin_cutoff and test_start for h >= 2!
        panel_perturbed = panel.copy()
        mask_post_origin = panel_perturbed["year_month"] > origin_cutoff
        panel_perturbed.loc[mask_post_origin, "sm_rootzone"] = 0.05
        panel_perturbed.loc[mask_post_origin, "rain_30d"] = 2.0
        panel_perturbed.loc[mask_post_origin, "rain_60d"] = 5.0
        base_pert = features_mod.add_causal_base_features(panel_perturbed, neighbors, "sm_rootzone")

        tr1, te1, clim1 = features_mod.prepare_expanding_window_fold(
            base_orig, neighbors, test_year=2019, horizon=h, target_col="sm_rootzone"
        )
        tr2, te2, clim2 = features_mod.prepare_expanding_window_fold(
            base_pert, neighbors, test_year=2019, horizon=h, target_col="sm_rootzone"
        )

        # Strict origin-causal embargo check
        assert tr1["target_year_month"].max() <= origin_cutoff
        assert tr1["year_month"].max() <= origin_cutoff - pd.DateOffset(months=h)
        assert te1["target_year_month"].min() == pd.Timestamp("2019-01-01")
        assert te1["target_year_month"].max() == pd.Timestamp("2019-12-01")

        # Zero leakage invariance check: mutating anything > origin_cutoff must leave
        # train X, train y, fitted climatology, AND first test-origin features identical!
        pd.testing.assert_frame_equal(tr1[list(features_mod.FEATURE_COLUMNS)], tr2[list(features_mod.FEATURE_COLUMNS)])
        np.testing.assert_allclose(tr1["target_sm_anom"].to_numpy(), tr2["target_sm_anom"].to_numpy())
        pd.testing.assert_frame_equal(clim1.sm_grid_month, clim2.sm_grid_month)
        first_te1 = te1.loc[te1["year_month"] == origin_cutoff, list(features_mod.FEATURE_COLUMNS)].reset_index(drop=True)
        first_te2 = te2.loc[te2["year_month"] == origin_cutoff, list(features_mod.FEATURE_COLUMNS)].reset_index(drop=True)
        pd.testing.assert_frame_equal(first_te1, first_te2)


def test_spatial_block_cv_has_zero_cross_block_leakage() -> None:
    """Mutating ALL dynamic columns (SM, rain_30d, vpd_kpa) in held-out block must not leak into train."""
    panel, neighbors = _make_mini_panel()
    base_orig = features_mod.add_causal_base_features(panel, neighbors, "sm_rootzone")

    panel_pert = panel.copy()
    mask_blk1 = panel_pert["spatial_block_id"] == 1
    panel_pert.loc[mask_blk1, "sm_rootzone"] = 0.08
    panel_pert.loc[mask_blk1, "rain_30d"] = 999.0
    panel_pert.loc[mask_blk1, "rain_60d"] = 1998.0
    panel_pert.loc[mask_blk1, "vpd_kpa"] = 3.5
    base_pert = features_mod.add_causal_base_features(panel_pert, neighbors, "sm_rootzone")

    tr1, te1, clim1 = features_mod.prepare_spatial_block_fold(
        base_orig, neighbors, test_block_id=1, horizon=2, target_col="sm_rootzone"
    )
    tr2, _, clim2 = features_mod.prepare_spatial_block_fold(
        base_pert, neighbors, test_block_id=1, horizon=2, target_col="sm_rootzone"
    )
    assert set(tr1["grid_id"]).isdisjoint(set(te1["grid_id"]))
    assert set(clim1.sm_grid_month["grid_id"]).isdisjoint(set(te1["grid_id"]))
    pd.testing.assert_frame_equal(tr1[list(features_mod.FEATURE_COLUMNS)], tr2[list(features_mod.FEATURE_COLUMNS)])
    pd.testing.assert_frame_equal(clim1.sm_grid_month, clim2.sm_grid_month)


def test_spatio_temporal_block_cv_has_zero_space_or_time_leakage() -> None:
    """Spatio-Temporal Block CV must block both held-out spatial block and post-origin future data."""
    panel, neighbors = _make_mini_panel()
    base_orig = features_mod.add_causal_base_features(panel, neighbors, "sm_rootzone")

    origin_cutoff = pd.Timestamp("2019-01-01") - pd.DateOffset(months=3)
    panel_pert = panel.copy()
    mask_blk1_or_future = (panel_pert["spatial_block_id"] == 1) | (panel_pert["year_month"] > origin_cutoff)
    panel_pert.loc[mask_blk1_or_future, "sm_rootzone"] = 0.06
    panel_pert.loc[mask_blk1_or_future, "rain_30d"] = 1234.0
    base_pert = features_mod.add_causal_base_features(panel_pert, neighbors, "sm_rootzone")

    tr1, te1, clim1 = features_mod.prepare_spatio_temporal_block_fold(
        base_orig, neighbors, test_block_id=1, test_year=2019, horizon=3, target_col="sm_rootzone"
    )
    tr2, _, clim2 = features_mod.prepare_spatio_temporal_block_fold(
        base_pert, neighbors, test_block_id=1, test_year=2019, horizon=3, target_col="sm_rootzone"
    )
    assert set(tr1["grid_id"]).isdisjoint(set(te1["grid_id"]))
    assert tr1["target_year_month"].max() <= origin_cutoff
    assert te1["target_year_month"].min() == pd.Timestamp("2019-01-01")
    pd.testing.assert_frame_equal(tr1[list(features_mod.FEATURE_COLUMNS)], tr2[list(features_mod.FEATURE_COLUMNS)])
    pd.testing.assert_frame_equal(clim1.sm_grid_month, clim2.sm_grid_month)


def test_gate2_real_panel_integrity_when_present() -> None:
    panel_path = PROCESSED_DATA_DIR / "kalteng_panel.parquet"
    if not panel_path.is_file():
        pytest.skip("Phase 2 processed panel not present in this environment.")

    df = pd.read_parquet(panel_path)
    assert not df.duplicated(subset=["grid_id", "year_month"]).any()
    assert df["grid_id"].nunique() == 704
    assert df["year_month"].min() == pd.Timestamp("2015-04-01")
    assert df["year_month"].max() >= pd.Timestamp("2025-12-01")
    assert (df["vpd_kpa"] >= 0.0).all()
    assert (df["rain_30d"] >= 0.0).all()
    assert df["sm_rootzone"].between(0.0, 1.0).all()
    assert (df["viirs_hotspot_count"] >= 0).all()
    assert df["rain_60d"].corr(df["sm_rootzone"]) > 0
    assert df["vpd_kpa"].corr(df["sm_rootzone"]) < 0
