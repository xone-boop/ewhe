"""Verification tests for the frozen v2026 model fork and SHA-256 sealed Blind 2027 forecasts."""

from __future__ import annotations

import importlib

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

    # Reload frozen h=2 (January 2027) XGBoost model from disk and verify exact reproducibility
    panel_ext = blind2026_mod.build_extended_panel_through_2026(cfg)
    neighbors = pd.read_parquet(PROCESSED_DATA_DIR / "grid_neighbors.parquet")
    base_panel = features_mod.add_causal_base_features(panel_ext, neighbors, target_col=target_col)
    clim_v2026 = features_mod.FoldSafeClimatology.fit(base_panel, target_col=target_col)
    trans = clim_v2026.transform_panel(base_panel, neighbors)
    origin = trans.loc[trans["year_month"] == pd.Timestamp("2026-11-01")].sort_values("grid_id").reset_index(drop=True)

    loaded = XGBRegressor()
    loaded.load_model(prosp_mod.MODELS_V2026_DIR / "xgb_mse_h2.ubj")
    re_pred = loaded.predict(origin[list(features_mod.FEATURE_COLUMNS)].to_numpy(dtype=np.float32))
    sealed_h2 = fc.loc[fc["horizon"] == 2].sort_values("grid_id")["v2026_pred_sm_anom"].to_numpy()
    assert float(np.max(np.abs(re_pred - sealed_h2))) < 1e-5


def test_verify_2027_refuses_synthetic_fallback_before_real_data_exists() -> None:
    # Real 2027 SMAP L4 observations do not exist yet on 2026-12-31 -> must raise RuntimeError
    with pytest.raises(RuntimeError, match="NO SYNTHETIC FALLBACK"):
        prosp_mod.verify_sealed_2027_forecasts()
