"""Verification tests for the h=1..12 predictability wall & atmospheric feature ablation fork."""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from src.config import PROCESSED_DATA_DIR, load_project_config

h12_mod = importlib.import_module("src.10_horizon12_atmo_ablation")
features_mod = importlib.import_module("src.04_features")


def test_h12_feature_sets_contain_no_forbidden_columns() -> None:
    for fs_name, cols in h12_mod.FEATURE_SETS.items():
        features_mod.assert_no_forbidden_features(cols)
        assert len(cols) == len(set(cols)), f"Duplicate features in {fs_name}"


def test_pev_mm_follows_ecmwf_upward_flux_sign_convention() -> None:
    """Negative ERA5-Land pev_m (evaporation) -> positive mm; positive pev_m (condensation) -> 0.0."""
    raw = np.array([-0.15, -0.025, 0.0, 0.012, 0.08], dtype=np.float64)
    got = h12_mod.compute_pev_mm(raw)
    expected = np.array([150.0, 25.0, 0.0, 0.0, 0.0], dtype=np.float32)
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)


def test_atmo_anomalies_fold_safe_and_fallback_handles_unseen_grid_month() -> None:
    months = pd.date_range("2016-01-01", "2018-12-01", freq="MS")
    rows = []
    rng = np.random.default_rng(7)
    for g in ("G1", "G2"):
        for ym in months:
            rows.append(
                {
                    "grid_id": g,
                    "year_month": ym,
                    "month": ym.month,
                    "u10_ms": float(rng.normal(0.0, 1.0)),
                    "ssrd_mj": float(rng.normal(450.0, 40.0)),
                }
            )
    df = pd.DataFrame(rows)
    # Remove grid G2 in month 12 from train to test fallback behavior
    train_df = df.loc[~((df["grid_id"] == "G2") & (df["month"] == 12))].copy()
    out_base = h12_mod._attach_fold_safe_atmo_anomalies(train_df, df)
    assert out_base["u10_anom"].notna().all()
    assert out_base["ssrd_anom"].notna().all()

    # Mutate scope rows outside train_df (G2 month 12) and verify train_df anomaly outputs do not change
    df_mut = df.copy()
    df_mut.loc[(df_mut["grid_id"] == "G2") & (df_mut["month"] == 12), ["u10_ms", "ssrd_mj"]] = 9999.0
    out_mut = h12_mod._attach_fold_safe_atmo_anomalies(train_df, df_mut)
    mask_unchanged = ~((df["grid_id"] == "G2") & (df["month"] == 12))
    np.testing.assert_allclose(
        out_base.loc[mask_unchanged, "u10_anom"].to_numpy(),
        out_mut.loc[mask_unchanged, "u10_anom"].to_numpy(),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        out_base.loc[mask_unchanged, "ssrd_anom"].to_numpy(),
        out_mut.loc[mask_unchanged, "ssrd_anom"].to_numpy(),
        atol=1e-6,
    )


def test_h12_fold_enforces_origin_causal_cutoff_zero_post_origin_leakage() -> None:
    """Mutating intermediate months > test_start - h must not alter h=6 or h=12 train or origin features."""
    cfg = load_project_config()
    target_col = cfg["target"]["column"]
    panel, neighbors = h12_mod.build_augmented_panel(cfg)
    # Subset to 20 grids for fast exact mutation check
    keep_grids = sorted(panel["grid_id"].unique())[:20]
    p_sub = panel.loc[panel["grid_id"].isin(keep_grids)].copy()
    nb_sub = neighbors.loc[
        neighbors["grid_id"].isin(keep_grids) & neighbors["neighbor_id"].isin(keep_grids)
    ].copy()

    for h in (6, 12):
        origin_cutoff = pd.Timestamp("2019-01-01") - pd.DateOffset(months=h)
        tr_base, te_base, _ = h12_mod._prepare_h12_fold(
            p_sub, nb_sub, test_year=2019, horizon=h, target_col=target_col
        )
        assert tr_base["target_year_month"].max() <= origin_cutoff

        # Corrupt all months strictly AFTER origin_cutoff (including intermediate months < 2019-01-01)
        p_corrupt = p_sub.copy()
        post_mask = p_corrupt["year_month"] > origin_cutoff
        p_corrupt.loc[post_mask, target_col] = 0.01
        p_corrupt.loc[post_mask, "u10_ms"] = 50.0
        p_corrupt.loc[post_mask, "ssrd_mj"] = 5000.0

        tr_mut, te_mut, _ = h12_mod._prepare_h12_fold(
            p_corrupt, nb_sub, test_year=2019, horizon=h, target_col=target_col
        )
        # Train table must be bit-identical
        for col in ("sm_anom_lag0", "u10_anom", "ssrd_anom", "target_sm_anom"):
            np.testing.assert_allclose(
                tr_base[col].to_numpy(dtype=np.float64),
                tr_mut[col].to_numpy(dtype=np.float64),
                atol=1e-6,
            )
        # First test forecast row (origin == origin_cutoff) must have identical causal features
        first_base = te_base.loc[te_base["year_month"] == origin_cutoff].sort_values("grid_id")
        first_mut = te_mut.loc[te_mut["year_month"] == origin_cutoff].sort_values("grid_id")
        assert not first_base.empty
        for col in ("sm_anom_lag0", "u10_anom", "ssrd_anom"):
            np.testing.assert_allclose(
                first_base[col].to_numpy(dtype=np.float64),
                first_mut[col].to_numpy(dtype=np.float64),
                atol=1e-6,
            )


def test_h12_outputs_complete_with_disclaimers_spb_and_size_hygiene() -> None:
    out_dir = h12_mod.OUT_DIR
    expected = [
        "h12_ablation_oof_metrics.csv",
        "h12_ablation_blind2026_metrics.csv",
        "h12_spb_origin_target_skill.csv",
        "forced_12m_2027_forecast_summary.csv",
        "forced_12m_2027_grid_forecasts.csv",
        "h12_ablation_summary.yaml",
        "fig_h12_predictability_wall_and_2027.png",
        "fig_h12_spb_origin_target_heatmap.png",
    ]
    for name in expected:
        p = out_dir / name
        assert p.is_file() and p.stat().st_size > 0, f"Missing/empty output: {p}"
        assert p.stat().st_size < 5 * 1024 * 1024, f"File exceeds 5 MB Git budget: {p}"

    oof = pd.read_csv(out_dir / "h12_ablation_oof_metrics.csv")
    assert sorted(oof["horizon"].unique().tolist()) == list(range(1, 13))
    assert set(oof["feature_set"].unique()) == {
        "Persistence",
        "Baseline_27",
        "Baseline_27_StrongReg",
        "Plus_Wind_Cloud_Atmo",
        "Plus_Atmo_ENSO_Velocity",
    }

    spb = pd.read_csv(out_dir / "h12_spb_origin_target_skill.csv")
    assert len(spb.loc[spb["feature_set"] == "Baseline_27"]) == 144
    assert {"origin_month", "target_month", "crosses_spring_mam", "ss_climatology"}.issubset(spb.columns)

    fc = pd.read_csv(out_dir / "forced_12m_2027_forecast_summary.csv")
    assert len(fc) == 12
    assert fc["forecast_target_month"].iloc[0] == "2026-12-01"
    assert fc["forecast_target_month"].iloc[-1] == "2027-11-01"
    # Verify hard scientific disclaimer is attached to every horizon h >= 5
    exp_rows = fc.loc[fc["horizon"] >= 5]
    assert (exp_rows["trust_zone"] == "EXPERIMENTAL_BEYOND_SPB_DISCLAIMER").all()
    assert exp_rows["disclaimer"].str.contains("DISCLAIMER").all()

    meta = yaml.safe_load((out_dir / "h12_ablation_summary.yaml").read_text(encoding="utf-8"))
    assert "DISCLAIMER" in meta["disclaimer"].upper()
    assert "spb_diagnostic_h2_to_h5_baseline27" in meta

    for fig_name in ("fig_h12_predictability_wall_and_2027.png", "fig_h12_spb_origin_target_heatmap.png"):
        with Image.open(out_dir / fig_name) as img:
            w, h = img.size
            assert w >= 2400 and h >= 1200
