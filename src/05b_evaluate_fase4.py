"""Phase 4: Vulnerability percentiles, VIIRS Lift, threshold sensitivity, SHAP, and False Negatives."""

from __future__ import annotations

import importlib
import json
import time

import numpy as np
import pandas as pd
import shap
from sklearn.metrics import average_precision_score, fbeta_score, recall_score
from xgboost import XGBRegressor

from src.config import METRICS_DIR, PROCESSED_DATA_DIR, load_project_config
from src.metrics_utils import compute_viirs_capture_and_lift

features_mod = importlib.import_module("src.04_features")
FEATURE_COLUMNS: list[str] = list(features_mod.FEATURE_COLUMNS)

FEATURE_GROUPS: dict[str, str] = {
    "sm_lag0": "Local Hydrological Memory",
    "sm_lag1": "Local Hydrological Memory",
    "sm_lag2": "Local Hydrological Memory",
    "sm_anom_lag0": "Local Hydrological Memory",
    "sm_delta_1m": "Local Hydrological Memory",
    "nb_sm_anom_lag0": "Spatial Neighbor Context",
    "nb_rain_30d": "Spatial Neighbor Context",
    "rain_30d": "Water Supply (CHIRPS)",
    "rain_60d": "Water Supply (CHIRPS)",
    "rain_90d": "Water Supply (CHIRPS)",
    "dry_days_30d": "Water Supply (CHIRPS)",
    "rain_anom_60d": "Water Supply (CHIRPS)",
    "t2m_c": "Atmospheric Demand (ERA5-Land)",
    "vpd_kpa": "Atmospheric Demand (ERA5-Land)",
    "vpd_60d": "Atmospheric Demand (ERA5-Land)",
    "peat_fraction": "Peatland Physical Properties",
    "peat_thickness_cm": "Peatland Physical Properties",
    "oni": "Macro-Climate & Seasonality",
    "oni_lag1": "Macro-Climate & Seasonality",
    "oni_lag2": "Macro-Climate & Seasonality",
    "dmi": "Macro-Climate & Seasonality",
    "dmi_lag1": "Macro-Climate & Seasonality",
    "dmi_lag2": "Macro-Climate & Seasonality",
    "month_sin": "Macro-Climate & Seasonality",
    "month_cos": "Macro-Climate & Seasonality",
    "inter_rain_anom_peat": "Physical Interactions",
    "inter_vpd_rain_ratio": "Physical Interactions",
}


def _attach_fold_safe_grid_zscore(
    oof_df: pd.DataFrame,
    panel_df: pd.DataFrame,
    target_col: str,
) -> pd.DataFrame:
    """Standardize predicted raw SM against each grid's train-only overall mean and std."""
    out = oof_df.copy()
    parts: list[pd.DataFrame] = []
    for (fold_name, test_year), grp in out.groupby(["fold", "target_year"]):
        train_slice = panel_df.loc[panel_df["year_month"] < pd.Timestamp(year=int(test_year), month=1, day=1)]
        grid_stats = (
            train_slice.groupby("grid_id", as_index=False)[target_col]
            .agg(grid_train_mean="mean", grid_train_std="std")
        )
        grid_stats["grid_train_std"] = grid_stats["grid_train_std"].clip(lower=1e-4)
        merged = grp.merge(grid_stats, on="grid_id", how="left")
        merged["pred_raw_z_grid"] = (
            (merged["pred_xgb_raw"] - merged["grid_train_mean"]) / merged["grid_train_std"]
        ).astype(np.float32)
        merged["actual_raw_z_grid"] = (
            (merged["target_sm_raw"] - merged["grid_train_mean"]) / merged["grid_train_std"]
        ).astype(np.float32)
        # Month-only seasonality baseline (train-only climatology mean standardized per grid; zero anomaly forecast)
        merged["clim_season_z_grid"] = (
            (merged["target_sm_clim_mean"] - merged["grid_train_mean"]) / merged["grid_train_std"]
        ).astype(np.float32)
        parts.append(merged)
    return pd.concat(parts, ignore_index=True)


def _compute_viirs_evaluations(oof: pd.DataFrame, horizons: list[int]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dry_months = {6, 7, 8, 9, 10}
    subsets = [
        ("all_oof_years", lambda d: d),
        ("dry_season_jun_oct", lambda d: d.loc[d["target_month"].isin(dry_months)]),
        ("extreme_years_2019_2023", lambda d: d.loc[d["target_year"].isin([2019, 2023])]),
        (
            "extreme_dry_2019_2023",
            lambda d: d.loc[d["target_year"].isin([2019, 2023]) & d["target_month"].isin(dry_months)],
        ),
    ]

    lift_rows: list[dict[str, object]] = []
    class_rows: list[dict[str, object]] = []
    thresh_rows: list[dict[str, object]] = []

    for h in horizons:
        dh = oof.loc[oof["horizon"] == h]
        for subset_name, fn in subsets:
            sub = fn(dh)
            for score_name, score_col in (
                ("pred_drought_index_zgrid", "pred_raw_z_grid"),
                ("pred_sm_anom_calendar", "pred_xgb_mse"),
                ("month_only_seasonality_baseline", "clim_season_z_grid"),
            ):
                res = compute_viirs_capture_and_lift(sub, score_col=score_col, top_frac=0.20)
                lift_rows.append(
                    {
                        "horizon": h,
                        "subset": subset_name,
                        "ranking_score": score_name,
                        "n_grid_months": int(len(sub)),
                        **res,
                    }
                )

        # 4-class vulnerability distribution on all OOF years & dry season
        for subset_name, fn in (("all_oof_years", lambda d: d), ("dry_season_jun_oct", lambda d: d.loc[d["target_month"].isin(dry_months)])):
            sub = fn(dh)
            total_n = len(sub)
            total_hs = float(sub["target_viirs_hotspot_count"].sum())
            for cls_mode, col in (("physical_grid_percentile", "vuln_class_raw"), ("calendar_anom_percentile", "vuln_class_anom")):
                for cls_name in ("Extreme", "High", "Moderate", "Low"):
                    csub = sub.loc[sub[col] == cls_name]
                    area_share = len(csub) / total_n if total_n > 0 else 0.0
                    hs_sum = float(csub["target_viirs_hotspot_count"].sum())
                    hs_share = hs_sum / total_hs if total_hs > 0 else 0.0
                    class_rows.append(
                        {
                            "horizon": h,
                            "subset": subset_name,
                            "class_basis": cls_mode,
                            "vulnerability_class": cls_name,
                            "n_grid_months": int(len(csub)),
                            "area_share": float(area_share),
                            "hotspot_count": int(hs_sum),
                            "hotspot_share": float(hs_share),
                            "hotspots_per_grid_month": float(hs_sum / len(csub)) if len(csub) else 0.0,
                            "class_lift": float(hs_share / area_share) if area_share > 0 else float("nan"),
                        }
                    )

        # Threshold sensitivity P10 / P15 / P20 on all OOF years & dry season
        for subset_name, fn in (("all_oof_years", lambda d: d), ("dry_season_jun_oct", lambda d: d.loc[d["target_month"].isin(dry_months)])):
            sub = fn(dh)
            total_hs = float(sub["target_viirs_hotspot_count"].sum())
            for p_pct, raw_col, anom_col in (
                (10, "raw_p10", "anom_p10"),
                (15, "raw_p15", "anom_p15"),
                (20, "raw_p20", "anom_p20"),
            ):
                # Physical grid-percentile dryness alert
                flagged_raw = sub["pred_xgb_raw"] <= sub[raw_col]
                actual_raw = sub["target_sm_raw"] <= sub[raw_col]
                area_raw = float(flagged_raw.mean())
                hs_cap_raw = float(sub.loc[flagged_raw, "target_viirs_hotspot_count"].sum()) / total_hs if total_hs > 0 else float("nan")

                # Calendar anomaly extreme dry alert
                flagged_anom = sub["pred_xgb_mse"] <= sub[anom_col]
                actual_anom = sub["target_sm_anom"] <= sub[anom_col]
                area_anom = float(flagged_anom.mean())
                hs_cap_anom = float(sub.loc[flagged_anom, "target_viirs_hotspot_count"].sum()) / total_hs if total_hs > 0 else float("nan")

                # Consistent probability score matching summary_metrics.csv for P15
                prob_score = (
                    sub["prob_xgb_mse"].to_numpy(dtype=np.float64)
                    if (p_pct == 15 and "prob_xgb_mse" in sub.columns)
                    else -sub["pred_xgb_mse"].to_numpy(dtype=np.float64)
                )
                thresh_rows.append(
                    {
                        "horizon": h,
                        "subset": subset_name,
                        "threshold_percentile": f"P{p_pct}",
                        "raw_flagged_share": area_raw,
                        "raw_viirs_capture": hs_cap_raw,
                        "raw_viirs_lift": float(hs_cap_raw / area_raw) if area_raw > 0 else float("nan"),
                        "raw_drought_recall": float(recall_score(actual_raw.astype(int), flagged_raw.astype(int), zero_division=0)),
                        "raw_drought_f2": float(fbeta_score(actual_raw.astype(int), flagged_raw.astype(int), beta=2.0, zero_division=0)),
                        "anom_flagged_share": area_anom,
                        "anom_viirs_capture": hs_cap_anom,
                        "anom_viirs_lift": float(hs_cap_anom / area_anom) if area_anom > 0 else float("nan"),
                        "anom_drought_recall": float(recall_score(actual_anom.astype(int), flagged_anom.astype(int), zero_division=0)),
                        "anom_drought_f2": float(fbeta_score(actual_anom.astype(int), flagged_anom.astype(int), beta=2.0, zero_division=0)),
                        "anom_pr_auc": float(average_precision_score(actual_anom.astype(int), prob_score))
                        if actual_anom.sum() > 0
                        else float("nan"),
                    }
                )

    return pd.DataFrame(lift_rows), pd.DataFrame(class_rows), pd.DataFrame(thresh_rows)


def _compute_shap_h1_vs_h3(
    base_panel: pd.DataFrame,
    neighbors: pd.DataFrame,
    target_col: str,
    random_seed: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Compute TreeSHAP feature & group importance for h=1 vs h=3 on extreme El Nino fold 2023."""
    shap_by_h: dict[int, np.ndarray] = {}
    for h in (1, 3):
        tr_df, te_df, _ = features_mod.prepare_expanding_window_fold(
            base_panel,
            neighbors,
            test_year=2023,
            horizon=h,
            target_col=target_col,
        )
        model = XGBRegressor(
            objective="reg:squarederror",
            n_estimators=260,
            learning_rate=0.045,
            max_depth=4,
            min_child_weight=15,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            tree_method="hist",
            n_jobs=-1,
            random_state=random_seed,
        )
        model.fit(
            tr_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32),
            tr_df["target_sm_anom"].to_numpy(dtype=np.float64),
        )
        te_sample = te_df.sample(n=min(4000, len(te_df)), random_state=random_seed)
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(te_sample[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
        shap_by_h[h] = np.mean(np.abs(sv), axis=0)

    total_h1 = float(np.sum(shap_by_h[1]))
    total_h3 = float(np.sum(shap_by_h[3]))
    rows = []
    for idx, feat in enumerate(FEATURE_COLUMNS):
        v1 = float(shap_by_h[1][idx])
        v3 = float(shap_by_h[3][idx])
        s1 = (v1 / total_h1) * 100.0 if total_h1 > 0 else 0.0
        s3 = (v3 / total_h3) * 100.0 if total_h3 > 0 else 0.0
        rows.append(
            {
                "feature": feat,
                "feature_group": FEATURE_GROUPS[feat],
                "mean_abs_shap_h1": v1,
                "share_pct_h1": s1,
                "mean_abs_shap_h3": v3,
                "share_pct_h3": s3,
                "delta_share_pct_h3_minus_h1": s3 - s1,
            }
        )
    shap_df = pd.DataFrame(rows).sort_values("mean_abs_shap_h1", ascending=False).reset_index(drop=True)

    grp_df = (
        shap_df.groupby("feature_group", as_index=False)[["mean_abs_shap_h1", "share_pct_h1", "mean_abs_shap_h3", "share_pct_h3"]]
        .sum()
    )
    grp_df["delta_share_pct_h3_minus_h1"] = grp_df["share_pct_h3"] - grp_df["share_pct_h1"]
    grp_df = grp_df.sort_values("share_pct_h1", ascending=False).reset_index(drop=True)

    group_payload = {
        "evaluation_fold": "fold_2023_extreme_elnino",
        "sample_size": 4000,
        "total_mean_abs_shap_h1": total_h1,
        "total_mean_abs_shap_h3": total_h3,
        "groups": grp_df.to_dict(orient="records"),
    }
    return shap_df, group_payload


def _compute_segmented_and_spatial_errors(oof: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    dry_months = {6, 7, 8, 9, 10}
    seg_rows: list[dict[str, object]] = []

    for h, dh in oof.groupby("horizon"):
        segments = [
            ("season", "Dry_Season_Jun_Oct", dh.loc[dh["target_month"].isin(dry_months)]),
            ("season", "Wet_Season_Nov_May", dh.loc[~dh["target_month"].isin(dry_months)]),
            ("regime", "Extreme_Dry_Years_2019_2023", dh.loc[dh["target_year"].isin([2019, 2023])]),
            ("regime", "Normal_Wet_Years_2021_2025", dh.loc[dh["target_year"].isin([2021, 2025])]),
        ]
        for yr in sorted(dh["target_year"].unique()):
            segments.append(("year", str(yr), dh.loc[dh["target_year"] == yr]))

        for seg_type, seg_name, sub in segments:
            yt = sub["target_sm_anom"].to_numpy(dtype=np.float64)
            yp = sub["pred_xgb_mse"].to_numpy(dtype=np.float64)
            err = yt - yp
            rmse = float(np.sqrt(np.mean(err**2)))
            mae = float(np.mean(np.abs(err)))
            bias = float(np.mean(yp - yt))
            cov80 = float(np.mean((yt >= sub["pred_q10"].to_numpy()) & (yt <= sub["pred_q90"].to_numpy())))
            width = float(sub["interval_width_anom"].mean())
            seg_rows.append(
                {
                    "horizon": int(h),
                    "segment_type": seg_type,
                    "segment": seg_name,
                    "n_rows": int(len(sub)),
                    "rmse_anom": rmse,
                    "mae_anom": mae,
                    "bias_anom": bias,
                    "coverage_80pct": cov80,
                    "mean_interval_width": width,
                    "total_viirs_hotspots": int(sub["target_viirs_hotspot_count"].sum()),
                }
            )

    oof_err = oof.copy()
    oof_err["abs_err_anom"] = np.abs(oof_err["target_sm_anom"] - oof_err["pred_xgb_mse"])
    oof_err["abs_err_raw"] = np.abs(oof_err["target_sm_raw"] - oof_err["pred_xgb_raw"])
    spatial_mae = (
        oof_err.groupby(["horizon", "grid_id"], as_index=False)
        .agg(
            mae_anom=("abs_err_anom", "mean"),
            mae_raw=("abs_err_raw", "mean"),
            mean_interval_width=("interval_width_anom", "mean"),
            total_viirs_hotspots=("target_viirs_hotspot_count", "sum"),
            centroid_lat=("centroid_lat", "first"),
            centroid_lon=("centroid_lon", "first"),
            peat_fraction=("peat_fraction", "first"),
        )
    )
    return pd.DataFrame(seg_rows), spatial_mae


def _extract_top_false_negatives(oof: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """Extract Top 10 False Negatives (highest VIIRS hotspots predicted Low/Moderate) for h=1 & h=3."""
    fn_parts: list[pd.DataFrame] = []
    summary_by_h: dict[str, dict[str, int]] = {}

    for h in (1, 3):
        sub = oof.loc[
            (oof["horizon"] == h)
            & (oof["vuln_class_raw"].isin(["Low", "Moderate"]))
            & (oof["target_viirs_hotspot_count"] > 0)
        ].copy()
        top10 = sub.nlargest(10, "target_viirs_hotspot_count").reset_index(drop=True)
        top10["rank"] = np.arange(1, len(top10) + 1)

        # Evidence-based Type A vs Type B root-cause classification
        causes = []
        notes = []
        for _, r in top10.iterrows():
            actual_was_dry = (r["target_sm_raw"] <= r["raw_p20"]) or (r["target_sm_anom"] <= r["anom_p20"])
            rain_drop = r["target_rain_60d"] < 0.65 * max(r["rain_60d_origin"], 1.0)
            if actual_was_dry or rain_drop:
                causes.append("Type_A_Hydrology_or_Latent_Drainage")
                notes.append(
                    f"Actual moisture dropped (SM_anom={r['target_sm_anom']:+.2f} vs pred={r['pred_xgb_mse']:+.2f}; "
                    f"rain60 {r['rain_60d_origin']:.0f}->{r['target_rain_60d']:.0f} mm); rapid drying or unmodeled drainage."
                )
            else:
                causes.append("Type_B_Domain_Boundary_Ignition")
                notes.append(
                    f"Soil remained relatively moist in SMAP (SM_raw={r['target_sm_raw']:.3f} > P20={r['raw_p20']:.3f}, "
                    f"SM_anom={r['target_sm_anom']:+.2f}); likely human ignition/land-clearing or sub-grid surface fire."
                )
        top10["suspected_cause_type"] = causes
        top10["diagnostic_note"] = notes

        cols = [
            "horizon",
            "rank",
            "grid_id",
            "target_year_month",
            "centroid_lat",
            "centroid_lon",
            "peat_fraction",
            "peat_thickness_cm",
            "rain_60d_origin",
            "target_rain_60d",
            "target_sm_raw",
            "pred_xgb_raw",
            "raw_p20",
            "target_sm_anom",
            "pred_xgb_mse",
            "pred_q10",
            "pred_q90",
            "interval_width_anom",
            "vuln_class_raw",
            "vuln_class_anom",
            "target_viirs_hotspot_count",
            "target_viirs_frp_sum",
            "suspected_cause_type",
            "diagnostic_note",
        ]
        fn_parts.append(top10[cols])
        summary_by_h[f"h{h}"] = top10["suspected_cause_type"].value_counts().to_dict()

    fn_df = pd.concat(fn_parts, ignore_index=True)
    return fn_df, summary_by_h


def main() -> int:
    t0 = time.time()
    cfg = load_project_config()
    target_col = cfg["target"]["column"]
    horizons = [int(h) for h in cfg["temporal"]["horizons"]]
    random_seed = int(cfg["project"]["random_seed"])

    panel = pd.read_parquet(PROCESSED_DATA_DIR / "kalteng_panel.parquet")
    neighbors = pd.read_parquet(PROCESSED_DATA_DIR / "grid_neighbors.parquet")
    oof = pd.read_parquet(METRICS_DIR / "predictions_oof.parquet")
    oof["target_year_month"] = pd.to_datetime(oof["target_year_month"])

    print("[1/4] Attaching fold-safe grid drought z-scores and computing VIIRS Lift & threshold sensitivity...")
    oof = _attach_fold_safe_grid_zscore(oof, panel, target_col=target_col)
    lift_df, class_df, thresh_df = _compute_viirs_evaluations(oof, horizons)
    lift_df.to_csv(METRICS_DIR / "viirs_lift_metrics.csv", index=False)
    class_df.to_csv(METRICS_DIR / "viirs_class_distribution.csv", index=False)
    thresh_df.to_csv(METRICS_DIR / "threshold_sensitivity.csv", index=False)

    print("[2/4] Computing segmented errors (dry/wet, extreme/normal) & per-grid spatial MAE...")
    seg_df, spatial_mae_df = _compute_segmented_and_spatial_errors(oof)
    seg_df.to_csv(METRICS_DIR / "segmented_errors.csv", index=False)
    spatial_mae_df.to_csv(METRICS_DIR / "grid_spatial_mae.csv", index=False)

    print("[3/4] Running TreeSHAP comparison (h=1 vs h=3) on extreme El Nino fold 2023...")
    base_panel = features_mod.add_causal_base_features(panel, neighbors, target_col=target_col)
    shap_df, shap_group_payload = _compute_shap_h1_vs_h3(
        base_panel, neighbors, target_col=target_col, random_seed=random_seed
    )
    shap_df.to_csv(METRICS_DIR / "shap_comparison_h1_h3.csv", index=False)
    (METRICS_DIR / "shap_group_comparison.json").write_text(
        json.dumps(shap_group_payload, indent=2), encoding="utf-8"
    )

    print("[4/4] Extracting Top 10 False Negative cases (h=1 and h=3)...")
    fn_df, fn_summary = _extract_top_false_negatives(oof)
    fn_df.to_csv(METRICS_DIR / "false_negatives.csv", index=False)
    (METRICS_DIR / "false_negatives_summary.json").write_text(
        json.dumps(fn_summary, indent=2), encoding="utf-8"
    )

    # Print key Gate 4 findings
    print("\n=== PHASE 4 KEY FINDINGS ===")
    print("VIIRS Spatio-Temporal Capture@20% & Lift (all OOF years, pred_drought_index_zgrid):")
    sub_l = lift_df.loc[
        (lift_df["subset"] == "all_oof_years")
        & (lift_df["ranking_score"] == "pred_drought_index_zgrid")
    ]
    for _, r in sub_l.iterrows():
        print(
            f"  h={int(r['horizon'])}: Pooled Cap@20%={r['pooled_capture']*100:5.1f}% (Lift={r['pooled_lift']:.2f}x) | "
            f"Within-Month Cap@20%={r['within_month_capture']*100:5.1f}% (Lift={r['within_month_lift']:.2f}x)"
        )

    print("VIIRS Spatio-Temporal Capture@20% & Lift (dry_season_jun_oct, pred_drought_index_zgrid):")
    sub_d = lift_df.loc[
        (lift_df["subset"] == "dry_season_jun_oct")
        & (lift_df["ranking_score"] == "pred_drought_index_zgrid")
    ]
    for _, r in sub_d.iterrows():
        print(
            f"  h={int(r['horizon'])}: Pooled Cap@20%={r['pooled_capture']*100:5.1f}% (Lift={r['pooled_lift']:.2f}x) | "
            f"Within-Month Cap@20%={r['within_month_capture']*100:5.1f}% (Lift={r['within_month_lift']:.2f}x)"
        )

    print("SHAP Group Share Shift (h=1 -> h=3):")
    for g in shap_group_payload["groups"]:
        print(
            f"  {g['feature_group']:32s}: h1={g['share_pct_h1']:5.1f}% -> h3={g['share_pct_h3']:5.1f}% "
            f"(delta={g['delta_share_pct_h3_minus_h1']:+5.1f} pp)"
        )
    print(f"False Negative root causes: {fn_summary}")
    print(f"[Phase 4 COMPLETE] Elapsed={time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
