"""End-to-end Gate 3, Gate 4, and Gate 5 output and report synchronization tests."""

from __future__ import annotations

import json

import pandas as pd
from PIL import Image

from src.config import FIGURES_DIR, METRICS_DIR, OUTPUTS_DIR


def test_phase3_and_phase4_metric_artifacts_complete() -> None:
    expected_metrics = [
        "grid_sensitivity.json",
        "eda_descriptive_stats.csv",
        "target_selection_audit.json",
        "summary_metrics.csv",
        "fold_metrics.csv",
        "spatial_block_metrics.csv",
        "ols_equation_h1.json",
        "decision_rules_entropy.json",
        "decision_rules_entropy.txt",
        "viirs_lift_metrics.csv",
        "viirs_class_distribution.csv",
        "threshold_sensitivity.csv",
        "segmented_errors.csv",
        "grid_spatial_mae.csv",
        "shap_comparison_h1_h3.csv",
        "shap_group_comparison.json",
        "false_negatives.csv",
        "false_negatives_summary.json",
    ]
    for filename in expected_metrics:
        path = METRICS_DIR / filename
        assert path.is_file() and path.stat().st_size > 0, f"Missing/empty metric artifact: {path}"

    # Verify Gate 3 realistic anti-leakage R2 bounds (no R2 > 0.96 at h >= 2)
    sm = pd.read_csv(METRICS_DIR / "summary_metrics.csv")
    for h in (2, 3, 4):
        r2 = float(sm.loc[(sm["horizon"] == h) & (sm["model"] == "XGBoost_MSE"), "r2_anom"].iloc[0])
        assert r2 < 0.96, f"Suspiciously high temporal CV R2={r2} at h={h}"

    # Verify all weighted Information Gain values are non-negative
    rules_json = json.loads((METRICS_DIR / "decision_rules_entropy.json").read_text(encoding="utf-8"))
    for h_key, payload in rules_json.items():
        for split in payload["splits"]:
            assert split["information_gain"] >= 0.0, f"Negative InfoGain in horizon {h_key}: {split}"

    # Verify Top 10 False Negatives exported for both h=1 and h=3
    fn = pd.read_csv(METRICS_DIR / "false_negatives.csv")
    assert len(fn.loc[fn["horizon"] == 1]) == 10
    assert len(fn.loc[fn["horizon"] == 3]) == 10


def test_phase5_figures_exist_and_are_high_resolution() -> None:
    expected_figs = [
        "fig0_eda_seasonal_distributions.png",
        "fig1_master_grid_peat.png",
        "fig2_skill_decay_horizons.png",
        "fig3_viirs_hotspot_lift.png",
        "fig4_vulnerability_uncertainty_map.png",
        "fig5_shap_comparison_h1_h3.png",
    ]
    for filename in expected_figs:
        path = FIGURES_DIR / filename
        assert path.is_file() and path.stat().st_size > 50_000, f"Missing/small figure: {path}"
        with Image.open(path) as img:
            w, h = img.size
            assert w >= 2400 and h >= 1200, f"Figure {filename} below 300 DPI target size: {w}x{h}"
        # Git hygiene check: keep each committed PNG below 2 MB
        assert path.stat().st_size < 2 * 1024 * 1024, f"Figure {filename} exceeds 2 MB Git budget."


def test_draft_report_numbers_sync_with_metrics() -> None:
    report_path = OUTPUTS_DIR / "DRAFT_LAPORAN_AKHIR.md"
    assert report_path.is_file()
    text = report_path.read_text(encoding="utf-8")

    # Cross-check exact headline metrics between JSON/CSV outputs and draft report text
    sm = pd.read_csv(METRICS_DIR / "summary_metrics.csv")
    lift = pd.read_csv(METRICS_DIR / "viirs_lift_metrics.csv")
    shap_grp = json.loads((METRICS_DIR / "shap_group_comparison.json").read_text(encoding="utf-8"))
    target_audit = json.loads(
        (METRICS_DIR / "target_selection_audit.json").read_text(encoding="utf-8")
    )

    xgb_h1 = sm.loc[(sm["horizon"] == 1) & (sm["model"] == "XGBoost_MSE")].iloc[0]
    xgb_h2 = sm.loc[(sm["horizon"] == 2) & (sm["model"] == "XGBoost_MSE")].iloc[0]
    q_h1 = sm.loc[(sm["horizon"] == 1) & (sm["model"] == "XGBoost_Q50")].iloc[0]
    q_h3 = sm.loc[(sm["horizon"] == 3) & (sm["model"] == "XGBoost_Q50")].iloc[0]
    lift_h1 = lift.loc[
        (lift["horizon"] == 1)
        & (lift["subset"] == "all_oof_years")
        & (lift["ranking_score"] == "pred_drought_index_zgrid")
    ].iloc[0]
    lift_h1_wm = lift.loc[
        (lift["horizon"] == 1)
        & (lift["subset"] == "all_oof_years")
        & (lift["ranking_score"] == "pred_sm_anom_calendar")
    ].iloc[0]

    assert f"{xgb_h1['pr_auc']:.4f}".replace(".", ",") in text or f"{xgb_h1['pr_auc']:.4f}" in text
    assert f"{xgb_h2['r2_anom']:.4f}".replace(".", ",") in text or f"{xgb_h2['r2_anom']:.4f}" in text
    assert f"{lift_h1['pooled_capture']*100:.1f}".replace(".", ",") in text
    assert f"{lift_h1['pooled_lift']:.2f}".replace(".", ",") in text
    # Verify pure within-month spatial VIIRS metrics are reported alongside pooled metrics
    assert f"{lift_h1_wm['within_month_capture']*100:.1f}".replace(".", ",") in text
    assert f"{lift_h1_wm['within_month_lift']:.2f}".replace(".", ",") in text
    # Verify aggregate OOF quantile under-coverage is transparently stated
    assert f"{q_h1['coverage_80pct']*100:.1f}".replace(".", ",") in text
    assert f"{q_h3['coverage_80pct']*100:.1f}".replace(".", ",") in text
    assert "pita ideal" not in text.lower()
    # Verify target_selection_audit.json within-month and pooled metrics match report text
    rz_audit = target_audit["target_comparison_2019_2023"]["sm_rootzone"]
    sanity = target_audit["hydrological_sanity_checks"]
    assert f"{rz_audit['obs_viirs_within_month_capture_at_20pct_anom_2019_2023']*100:.1f}".replace(".", ",") in text
    assert f"{rz_audit['obs_viirs_pooled_capture_at_20pct_zgrid_2019_2023']*100:.1f}".replace(".", ",") in text
    assert f"{rz_audit['pearson_anom_vs_log1p_viirs_2019_2023']:.4f}".replace(".", ",") in text
    assert f"{sanity['pearson_temporal_anom_rain60_sm_rootzone']:.4f}".replace(".", ",") in text

    macro = [g for g in shap_grp["groups"] if g["feature_group"] == "Macro-Climate & Seasonality"][0]
    assert f"{macro['share_pct_h3']:.1f}".replace(".", ",") in text
    assert "[PERLU VERIFIKASI]" not in text


def test_blind_holdout_2026_outputs_valid() -> None:
    m_path = METRICS_DIR / "blind_test_2026_metrics.csv"
    monthly_path = METRICS_DIR / "blind_test_2026_monthly.csv"
    fig_path = FIGURES_DIR / "fig6_blind_holdout_2026.png"
    assert m_path.is_file() and monthly_path.is_file() and fig_path.is_file()

    bm = pd.read_csv(m_path)
    for h in (1, 2, 3, 4):
        row = bm.loc[(bm["horizon"] == h) & (bm["model"] == "XGBoost_MSE")].iloc[0]
        assert row["ss_climatology"] > 0.0
        assert row["ss_persistence"] > 0.0

    with Image.open(fig_path) as img:
        w, h_px = img.size
        assert w >= 2400 and h_px >= 1200
    assert fig_path.stat().st_size < 2 * 1024 * 1024
