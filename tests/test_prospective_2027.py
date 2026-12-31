"""Verification tests for the frozen v2026 model fork and SHA-256 sealed Blind 2027 forecasts."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image
from xgboost import XGBRegressor

from src.config import PROCESSED_DATA_DIR, load_project_config

prosp_mod = importlib.import_module("src.09_prospective_2027")
features_mod = importlib.import_module("src.04_features")
blind2026_mod = importlib.import_module("src.07_blind_test_2026")


def test_sealed_manifest_sha256_integrity_and_size_hygiene() -> None:
    assert prosp_mod.MANIFEST_PATH.is_file(), "SEALED_MANIFEST_2027.yaml missing"
    manifest = yaml.safe_load(prosp_mod.MANIFEST_PATH.read_text(encoding="utf-8"))
    repo_root = prosp_mod.PROSPECTIVE_DIR.parent.parent

    assert manifest["v2026_frozen_model"]["dmi_imputation_regime"] == "uniform_train_median_dmi"
    assert "dmi_imputation_medians_by_horizon" in manifest["v2026_frozen_model"]

    artifacts = manifest["sealed_artifacts_sha256"]
    assert len(artifacts) >= 25
    for rel_path, meta in artifacts.items():
        p = repo_root / rel_path
        assert p.is_file(), f"Missing sealed artifact: {rel_path}"
        assert p.stat().st_size < 5 * 1024 * 1024, f"Artifact exceeds 5 MB Git limit: {rel_path}"
        assert prosp_mod.sha256_file(p) == meta["sha256"], f"SHA-256 mismatch for {rel_path}"

    fig_path = prosp_mod.PROSPECTIVE_DIR / "fig_prospective_2027_v2025_vs_v2026.png"
    with Image.open(fig_path) as img:
        w, h = img.size
        assert w >= 2400 and h >= 1200


def test_frozen_v2026_ubj_weights_reproduce_sealed_2027_forecast() -> None:
    cfg = load_project_config()
    target_col = cfg["target"]["column"]
    fc = pd.read_csv(prosp_mod.FORECAST_CSV_PATH)
    assert len(fc) == 704 * 4
    assert sorted(fc["forecast_target_month"].unique().tolist()) == [
        "2026-12-01",
        "2027-01-01",
        "2027-02-01",
        "2027-03-01",
    ]
    assert (fc["v2026_pred_sm_raw"].between(0.0, 1.0)).all()
    assert (fc["v2026_cqr_q10_anom"] <= fc["v2026_pred_q10_anom"] + 1e-6).all()
    assert (fc["v2026_cqr_q90_anom"] >= fc["v2026_pred_q90_anom"] - 1e-6).all()
    assert "origin_sm_anom_v2026" in fc.columns
    assert "v2025_sigma_cal" in fc.columns and "v2026_sigma_cal" in fc.columns

    # Reload frozen h=2 (January 2027) XGBoost model + frozen DMI medians and verify exact reproducibility
    meta = yaml.safe_load(
        (prosp_mod.MODELS_V2026_DIR / "climatology_v2026_metadata.yaml").read_text(encoding="utf-8")
    )
    dmi_med_h2 = meta["dmi_imputation_medians_by_horizon"]["h2"]

    panel_ext = blind2026_mod.build_extended_panel_through_2026(cfg)
    neighbors = pd.read_parquet(PROCESSED_DATA_DIR / "grid_neighbors.parquet")
    base_panel = features_mod.add_causal_base_features(panel_ext, neighbors, target_col=target_col)
    clim_v2026 = features_mod.FoldSafeClimatology.fit(base_panel, target_col=target_col)
    trans = clim_v2026.transform_panel(base_panel, neighbors)
    origin = prosp_mod.apply_dmi_medians(
        trans.loc[trans["year_month"] == pd.Timestamp("2026-11-01")]
        .sort_values("grid_id")
        .reset_index(drop=True),
        dmi_med_h2,
    )
    assert int(origin[list(prosp_mod.DMI_COLUMNS)].isna().sum().sum()) == 0

    loaded = XGBRegressor()
    loaded.load_model(prosp_mod.MODELS_V2026_DIR / "xgb_mse_h2.ubj")
    re_pred = loaded.predict(origin[list(features_mod.FEATURE_COLUMNS)].to_numpy(dtype=np.float32))
    sealed_h2 = fc.loc[fc["horizon"] == 2].sort_values("grid_id")["v2026_pred_sm_anom"].to_numpy()
    assert float(np.max(np.abs(re_pred - sealed_h2))) < 1e-5


def test_verify_2027_refuses_synthetic_fallback_before_real_data_exists() -> None:
    # Real 2027 SMAP L4 observations do not exist yet on 2026-12-31 -> must raise RuntimeError
    with pytest.raises(RuntimeError, match="NO SYNTHETIC FALLBACK"):
        prosp_mod.verify_sealed_2027_forecasts()


def test_verify_2027_scoring_pipeline_executes_cleanly_on_tmp_mock_2027(tmp_path: Path) -> None:
    """End-to-end regression test verifying `--verify-2027` scoring math without touching real data."""
    fc = pd.read_csv(prosp_mod.FORECAST_CSV_PATH)
    fc_2027 = fc.loc[pd.to_datetime(fc["forecast_target_month"]).dt.year == 2027].copy()

    # Build temporary mock 2027 SMAP L4 CSV strictly inside tmp_path
    rng = np.random.default_rng(42)
    mock_smap = pd.DataFrame(
        {
            "grid_id": fc_2027["grid_id"].to_numpy(),
            "year_month": fc_2027["forecast_target_month"].to_numpy(),
            "sm_rootzone": np.clip(
                fc_2027["v2026_pred_sm_raw"].to_numpy(dtype=np.float64)
                + rng.normal(0.0, 0.025, size=len(fc_2027)),
                0.05,
                0.95,
            ),
        }
    )
    mock_smap_csv = tmp_path / "mock_gee_smap_l4_2027.csv"
    out_scores_csv = tmp_path / "mock_blind_2027_verified_scores.csv"
    mock_smap.to_csv(mock_smap_csv, index=False)

    rc = prosp_mod.verify_sealed_2027_forecasts(
        smap_csv_path=mock_smap_csv,
        out_scores_path=out_scores_csv,
    )
    assert rc == 0
    assert out_scores_csv.is_file()

    scores = pd.read_csv(out_scores_csv)
    # Horizons 2, 3, 4 correspond to 2027-01, 2027-02, 2027-03 x 2 models (v2025 & v2026) = 6 rows
    assert len(scores) == 6
    assert set(scores["model"].unique()) == {"v2025_frozen_baseline", "v2026_updated_model"}
    for col in ("rmse_anom", "ss_persistence", "ss_climatology", "raw_cov80", "cqr_cov80", "brier_score"):
        assert scores[col].notna().all(), f"Unexpected NaN in verified score column: {col}"
    assert (scores["cqr_cov80"] >= scores["raw_cov80"] - 1e-6).all()
