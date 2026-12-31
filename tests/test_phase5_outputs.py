"""End-to-end Gate 3, Gate 4, and Gate 5 output and report synchronization tests."""

from __future__ import annotations

import json

import numpy as np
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
        "blind_test_2026_metrics.csv",
        "blind_test_2026_dmi_ablation.csv",
        "blind_test_2026_monthly.csv",
        "blind_test_2026_summary.json",
    ]
    for filename in expected_metrics:
        path = METRICS_DIR / filename
        assert path.is_file() and path.stat().st_size > 0, f"Missing/empty metric artifact: {path}"

    # Verify Gate 3 realistic anti-leakage R2 bounds (no R2 > 0.96 at h >= 2)
    sm = pd.read_csv(METRICS_DIR / "summary_metrics.csv")
    for h in (2, 3, 4):
        r2 = float(sm.loc[(sm["horizon"] == h) & (sm["model"] == "XGBoost_MSE"), "r2_anom"].iloc[0])
        assert r2 < 0.96, f"Suspiciously high temporal CV R2={r2} at h={h}"

    # Verify fair probability separation: XGBoost_MSE and XGBoost_Q50 no longer share identical PR-AUC/Brier
    for h in (1, 2, 3, 4):
        mse_row = sm.loc[(sm["horizon"] == h) & (sm["model"] == "XGBoost_MSE")].iloc[0]
        q50_row = sm.loc[(sm["horizon"] == h) & (sm["model"] == "XGBoost_Q50")].iloc[0]
        assert not np.isclose(mse_row["pr_auc"], q50_row["pr_auc"], atol=1e-6), (
            f"XGBoost_MSE and XGBoost_Q50 still share identical PR-AUC at h={h}"
        )

    # Verify Spatio-Temporal Block CV replaced leaky temporal-overlapping spatial block CV
    sb = pd.read_csv(METRICS_DIR / "spatial_block_metrics.csv")
    assert set(sb["cv_scheme"].unique()) == {"spatio_temporal_block_cv"}
    assert (sb["n_test"] == 33792).all()
    for h in (2, 3, 4):
        r2_sb = float(sb.loc[(sb["horizon"] == h) & (sb["model"] == "XGBoost_MSE"), "r2_anom"].iloc[0])
        assert r2_sb < 0.60, f"Spatio-Temporal Block CV R2={r2_sb} unexpectedly high at h={h}"

    # Verify cross-script consistency between summary_metrics.csv and threshold_sensitivity.csv at P15
    ts = pd.read_csv(METRICS_DIR / "threshold_sensitivity.csv")
    for h in (1, 2, 3, 4):
        sm_mse = sm.loc[(sm["horizon"] == h) & (sm["model"] == "XGBoost_MSE")].iloc[0]
        ts_p15 = ts.loc[
            (ts["horizon"] == h) & (ts["subset"] == "all_oof_years") & (ts["threshold_percentile"] == "P15")
        ].iloc[0]
        assert np.isclose(sm_mse["pr_auc"], ts_p15["anom_pr_auc"], atol=1e-6)
        assert np.isclose(sm_mse["f2_score"], ts_p15["anom_drought_f2"], atol=1e-6)

    # Verify month-only seasonality baseline exists in viirs_lift_metrics.csv
    lift = pd.read_csv(METRICS_DIR / "viirs_lift_metrics.csv")
    assert "month_only_seasonality_baseline" in set(lift["ranking_score"].unique())

    # Verify pre-test 2015-2018 target audit and neighbor_graph_audit exist
    audit = json.loads((METRICS_DIR / "target_selection_audit.json").read_text(encoding="utf-8"))
    assert "target_comparison_pretest_2015_2018" in audit
    assert audit["neighbor_graph_audit"]["n_isolated_grids"] == 4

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
        "fig6_blind_holdout_2026.png",
        "fig7_monthly_district_vulnerability.png",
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
    sb = pd.read_csv(METRICS_DIR / "spatial_block_metrics.csv")
    lift = pd.read_csv(METRICS_DIR / "viirs_lift_metrics.csv")
    ts = pd.read_csv(METRICS_DIR / "threshold_sensitivity.csv")
    bm = pd.read_csv(METRICS_DIR / "blind_test_2026_metrics.csv")
    ab = pd.read_csv(METRICS_DIR / "blind_test_2026_dmi_ablation.csv")
    shap_grp = json.loads((METRICS_DIR / "shap_group_comparison.json").read_text(encoding="utf-8"))
    target_audit = json.loads(
        (METRICS_DIR / "target_selection_audit.json").read_text(encoding="utf-8")
    )

    def _fmt(val: float, dec: int = 4) -> str:
        return f"{val:.{dec}f}".replace(".", ",")

    xgb_h1 = sm.loc[(sm["horizon"] == 1) & (sm["model"] == "XGBoost_MSE")].iloc[0]
    xgb_h2 = sm.loc[(sm["horizon"] == 2) & (sm["model"] == "XGBoost_MSE")].iloc[0]
    q_h1 = sm.loc[(sm["horizon"] == 1) & (sm["model"] == "XGBoost_Q50")].iloc[0]
    q_h3 = sm.loc[(sm["horizon"] == 3) & (sm["model"] == "XGBoost_Q50")].iloc[0]
    xgb_h4 = sm.loc[(sm["horizon"] == 4) & (sm["model"] == "XGBoost_MSE")].iloc[0]
    sb_h1 = sb.loc[(sb["horizon"] == 1) & (sb["model"] == "XGBoost_MSE")].iloc[0]
    sb_h4 = sb.loc[(sb["horizon"] == 4) & (sb["model"] == "XGBoost_MSE")].iloc[0]

    assert _fmt(xgb_h1["pr_auc"], 4) in text
    assert _fmt(xgb_h1["brier_score"], 4) in text
    assert _fmt(xgb_h2["r2_anom"], 4) in text
    assert _fmt(q_h3["r2_anom"], 4) in text
    assert _fmt(xgb_h4["ss_climatology"], 4) in text
    assert _fmt(sb_h1["r2_anom"], 4) in text
    assert _fmt(sb_h4["r2_anom"], 4) in text

    # Verify VIIRS pooled, within-month, and month-only seasonality baseline metrics match report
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
    lift_h3_wm = lift.loc[
        (lift["horizon"] == 3)
        & (lift["subset"] == "all_oof_years")
        & (lift["ranking_score"] == "pred_sm_anom_calendar")
    ].iloc[0]
    lift_h1_seas = lift.loc[
        (lift["horizon"] == 1)
        & (lift["subset"] == "all_oof_years")
        & (lift["ranking_score"] == "month_only_seasonality_baseline")
    ].iloc[0]

    assert _fmt(lift_h1["pooled_capture"] * 100.0, 1) in text
    assert _fmt(lift_h1["pooled_lift"], 2) in text
    assert _fmt(lift_h1_wm["within_month_capture"] * 100.0, 1) in text
    assert _fmt(lift_h1_wm["within_month_lift"], 2) in text
    assert _fmt(lift_h3_wm["within_month_capture"] * 100.0, 1) in text
    assert _fmt(lift_h1_seas["pooled_capture"] * 100.0, 1) in text

    # Verify separated P15 raw_drought_f2 and anom_drought_f2 in report
    ts_h1_p15 = ts.loc[
        (ts["horizon"] == 1) & (ts["subset"] == "all_oof_years") & (ts["threshold_percentile"] == "P15")
    ].iloc[0]
    assert _fmt(ts_h1_p15["raw_drought_f2"], 3) in text
    assert _fmt(ts_h1_p15["anom_drought_f2"], 3) in text

    # Verify aggregate OOF quantile under-coverage and Blind 2026 CQR coverage are transparently stated
    assert _fmt(q_h1["coverage_80pct"] * 100.0, 1) in text
    assert _fmt(q_h3["coverage_80pct"] * 100.0, 1) in text
    bm_h1_xgb = bm.loc[(bm["horizon"] == 1) & (bm["model"] == "XGBoost_MSE")].iloc[0]
    bm_h1_q = bm.loc[(bm["horizon"] == 1) & (bm["model"] == "XGBoost_Q50")].iloc[0]
    ab_h1_drop_xgb = ab.loc[
        (ab["horizon"] == 1) & (ab["dmi_regime"] == "drop_dmi_features") & (ab["model"] == "XGBoost_MSE")
    ].iloc[0]
    assert _fmt(bm_h1_xgb["rmse_anom"], 4) in text
    assert _fmt(bm_h1_q["coverage_80pct"] * 100.0, 1) in text
    assert _fmt(bm_h1_q["cqr_coverage_80pct"] * 100.0, 1) in text
    assert _fmt(ab_h1_drop_xgb["rmse_anom"], 4) in text

    # Verify both pre-test 2015-2018 and post-hoc 2019 & 2023 target audit + isolated grid count match report
    rz_pre = target_audit["target_comparison_pretest_2015_2018"]["sm_rootzone"]
    rz_audit = target_audit["target_comparison_2019_2023"]["sm_rootzone"]
    sanity = target_audit["hydrological_sanity_checks"]
    assert _fmt(rz_pre["pearson_anom_vs_log1p_viirs_2015_2018"], 4) in text
    assert _fmt(rz_audit["obs_viirs_within_month_capture_at_20pct_anom_2019_2023"] * 100.0, 1) in text
    assert _fmt(rz_audit["obs_viirs_pooled_capture_at_20pct_zgrid_2019_2023"] * 100.0, 1) in text
    assert _fmt(rz_audit["pearson_anom_vs_log1p_viirs_2019_2023"], 4) in text
    assert _fmt(sanity["pearson_temporal_anom_rain60_sm_rootzone"], 4) in text
    assert "KTG_R031_C030" in text

    macro = [g for g in shap_grp["groups"] if g["feature_group"] == "Macro-Climate & Seasonality"][0]
    local_mem = [g for g in shap_grp["groups"] if g["feature_group"] == "Local Hydrological Memory"][0]
    assert _fmt(macro["share_pct_h3"], 1) in text
    assert _fmt(local_mem["share_pct_h3"], 1) in text

    # Guard against stale unaudited text
    assert "pita ideal" not in text.lower()
    assert "0,9159" not in text
    assert "[PERLU VERIFIKASI]" not in text


def test_blind_holdout_2026_outputs_valid() -> None:
    m_path = METRICS_DIR / "blind_test_2026_metrics.csv"
    ab_path = METRICS_DIR / "blind_test_2026_dmi_ablation.csv"
    monthly_path = METRICS_DIR / "blind_test_2026_monthly.csv"
    fig_path = FIGURES_DIR / "fig6_blind_holdout_2026.png"
    assert m_path.is_file() and ab_path.is_file() and monthly_path.is_file() and fig_path.is_file()

    bm = pd.read_csv(m_path)
    assert set(bm["dmi_regime"].unique()) == {"uniform_train_median_dmi"}
    for h in (1, 2, 3, 4):
        row = bm.loc[(bm["horizon"] == h) & (bm["model"] == "XGBoost_MSE")].iloc[0]
        assert row["ss_climatology"] > 0.0
        assert row["ss_persistence"] > 0.0
        qrow = bm.loc[(bm["horizon"] == h) & (bm["model"] == "XGBoost_Q50")].iloc[0]
        assert qrow["cqr_coverage_80pct"] > qrow["coverage_80pct"]

    ab = pd.read_csv(ab_path)
    assert set(ab["dmi_regime"].unique()) == {
        "uniform_train_median_dmi",
        "raw_xgb_nan_dmi",
        "drop_dmi_features",
    }
    for h in (1, 2, 3, 4):
        xgb_drop = float(
            ab.loc[
                (ab["horizon"] == h) & (ab["dmi_regime"] == "drop_dmi_features") & (ab["model"] == "XGBoost_MSE"),
                "rmse_anom",
            ].iloc[0]
        )
        ridge_drop = float(
            ab.loc[
                (ab["horizon"] == h) & (ab["dmi_regime"] == "drop_dmi_features") & (ab["model"] == "Ridge"),
                "rmse_anom",
            ].iloc[0]
        )
        assert xgb_drop < ridge_drop, f"XGBoost drop-DMI RMSE={xgb_drop} not better than Ridge={ridge_drop} at h={h}"

    with Image.open(fig_path) as img:
        w, h_px = img.size
        assert w >= 2400 and h_px >= 1200
    assert fig_path.stat().st_size < 2 * 1024 * 1024
