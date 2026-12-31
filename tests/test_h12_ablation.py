"""Verification tests for the h=1..12 predictability wall & atmospheric feature ablation fork."""

from __future__ import annotations

import importlib

import pandas as pd
import yaml
from PIL import Image

h12_mod = importlib.import_module("src.10_horizon12_atmo_ablation")
features_mod = importlib.import_module("src.04_features")


def test_h12_feature_sets_contain_no_forbidden_columns() -> None:
    for fs_name, cols in h12_mod.FEATURE_SETS.items():
        features_mod.assert_no_forbidden_features(cols)
        assert len(cols) == len(set(cols)), f"Duplicate features in {fs_name}"


def test_h12_outputs_complete_with_disclaimers_and_size_hygiene() -> None:
    out_dir = h12_mod.OUT_DIR
    expected = [
        "h12_ablation_oof_metrics.csv",
        "h12_ablation_blind2026_metrics.csv",
        "forced_12m_2027_forecast_summary.csv",
        "forced_12m_2027_grid_forecasts.csv",
        "h12_ablation_summary.yaml",
        "fig_h12_predictability_wall_and_2027.png",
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
        "Plus_Wind_Cloud_Atmo",
        "Plus_Atmo_ENSO_Velocity",
    }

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

    with Image.open(out_dir / "fig_h12_predictability_wall_and_2027.png") as img:
        w, h = img.size
        assert w >= 2400 and h >= 1200
