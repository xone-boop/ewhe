"""Blind out-of-sample evaluation on 2026 (Jan-Nov) trained strictly on 2015-2025."""

from __future__ import annotations

import importlib
import json
import time
from pathlib import Path

import geopandas as gpd
import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from src.clean_utils import apply_physical_cleaning
from src.config import (
    FIGURES_DIR,
    METRICS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    load_project_config,
)
from src.metrics_utils import (
    assign_vulnerability_class,
    compute_extreme_dry_classification_metrics,
    compute_quantile_metrics,
    compute_regression_metrics,
    quantile_exceedance_prob,
)

features_mod = importlib.import_module("src.04_features")
train_mod = importlib.import_module("src.05_train_evaluate")
plots_mod = importlib.import_module("src.06_plots")
FEATURE_COLUMNS: list[str] = list(features_mod.FEATURE_COLUMNS)


def build_extended_panel_through_2026(cfg: dict) -> pd.DataFrame:
    """Build clean 2015-04..2026-11 panel from real GEE & NOAA raw CSVs (no synthetic fallback)."""
    equal_area_crs = cfg["spatial"]["equal_area_crs"]
    master_grid = gpd.read_file(PROCESSED_DATA_DIR / "master_grid.gpkg").to_crs(equal_area_crs)
    smap = pd.read_csv(RAW_DATA_DIR / "gee_smap_l4.csv")
    chirps = pd.read_csv(RAW_DATA_DIR / "gee_chirps.csv")
    era5 = pd.read_csv(RAW_DATA_DIR / "gee_era5land.csv")
    noaa = pd.read_csv(RAW_DATA_DIR / "noaa_oni_dmi.csv")

    for df in (smap, chirps, era5, noaa):
        df["year_month"] = pd.to_datetime(df["year_month"])

    panel_start = max(pd.Timestamp(cfg["temporal"]["start_month"]), smap["year_month"].min())
    panel_end = min(
        smap["year_month"].max(),
        chirps["year_month"].max(),
        era5["year_month"].max(),
        noaa.loc[noaa["oni"].notna(), "year_month"].max(),
    )

    full_pre_months = pd.date_range(start=chirps["year_month"].min(), end=chirps["year_month"].max(), freq="MS")
    chirps_spine = pd.DataFrame({"grid_id": master_grid["grid_id"].astype(str)}).merge(
        pd.DataFrame({"year_month": full_pre_months}), how="cross"
    )
    chirps = (
        chirps_spine.merge(chirps, on=["grid_id", "year_month"], how="left", validate="one_to_one")
        .sort_values(["grid_id", "year_month"])
        .reset_index(drop=True)
    )
    chirps["rain_30d"] = chirps["rain_30d"].where(chirps["rain_30d"] >= 0.0)
    chirps["rain_60d"] = (
        chirps.groupby("grid_id")["rain_30d"]
        .transform(lambda s: s.rolling(2, min_periods=2).sum())
        .astype(np.float32)
    )
    chirps["rain_90d"] = (
        chirps.groupby("grid_id")["rain_30d"]
        .transform(lambda s: s.rolling(3, min_periods=3).sum())
        .astype(np.float32)
    )

    era5_months = pd.date_range(start=era5["year_month"].min(), end=era5["year_month"].max(), freq="MS")
    era5_spine = pd.DataFrame({"grid_id": master_grid["grid_id"].astype(str)}).merge(
        pd.DataFrame({"year_month": era5_months}), how="cross"
    )
    era5 = (
        era5_spine.merge(era5, on=["grid_id", "year_month"], how="left", validate="one_to_one")
        .sort_values(["grid_id", "year_month"])
        .reset_index(drop=True)
    )
    era5["vpd_kpa"] = apply_physical_cleaning(era5[["t2m_c", "d2m_c"]])[0]["vpd_kpa"]
    era5["vpd_60d"] = (
        era5.groupby("grid_id")["vpd_kpa"]
        .transform(lambda s: s.rolling(2, min_periods=2).mean())
        .astype(np.float32)
    )

    noaa_months = pd.date_range(start=noaa["year_month"].min(), end=noaa["year_month"].max(), freq="MS")
    noaa = (
        pd.DataFrame({"year_month": noaa_months})
        .merge(noaa, on="year_month", how="left", validate="one_to_one")
        .sort_values("year_month")
        .reset_index(drop=True)
    )
    for col in ("oni", "dmi"):
        noaa[f"{col}_lag1"] = noaa[col].shift(1).astype(np.float32)
        noaa[f"{col}_lag2"] = noaa[col].shift(2).astype(np.float32)

    static_cols = [
        "grid_id",
        "row_idx",
        "col_idx",
        "spatial_block_id",
        "land_fraction",
        "peat_fraction",
        "peat_dom_fraction",
        "peat_thickness_cm",
        "centroid_x_m",
        "centroid_y_m",
        "centroid_lon",
        "centroid_lat",
    ]
    static_df = pd.DataFrame(master_grid[static_cols])
    months = pd.date_range(start=panel_start, end=panel_end, freq="MS")
    spine = static_df.merge(pd.DataFrame({"year_month": months}), how="cross")

    panel = (
        spine.merge(
            smap[["grid_id", "year_month", "sm_rootzone", "sm_surface"]],
            on=["grid_id", "year_month"],
            how="left",
            validate="one_to_one",
        )
        .merge(
            chirps[["grid_id", "year_month", "rain_30d", "rain_60d", "rain_90d", "dry_days_30d"]],
            on=["grid_id", "year_month"],
            how="left",
            validate="one_to_one",
        )
        .merge(
            era5[["grid_id", "year_month", "t2m_c", "d2m_c", "vpd_kpa", "vpd_60d"]],
            on=["grid_id", "year_month"],
            how="left",
            validate="one_to_one",
        )
        .merge(
            noaa[["year_month", "oni", "oni_lag1", "oni_lag2", "dmi", "dmi_lag1", "dmi_lag2"]],
            on="year_month",
            how="left",
            validate="many_to_one",
        )
    )
    panel, _ = apply_physical_cleaning(panel)
    # External VIIRS 2026 annual archive is not yet published; keep neutral placeholder column
    # strictly outside FEATURE_COLUMNS so build_direct_horizon_table schema stays identical.
    panel["viirs_hotspot_count"] = np.int32(0)
    panel["viirs_frp_sum"] = np.float32(0.0)
    panel["year"] = panel["year_month"].dt.year.astype(np.int16)
    panel["month"] = panel["year_month"].dt.month.astype(np.int8)
    for col in (
        "land_fraction",
        "peat_fraction",
        "peat_dom_fraction",
        "peat_thickness_cm",
        "sm_rootzone",
        "sm_surface",
        "rain_30d",
        "rain_60d",
        "rain_90d",
        "dry_days_30d",
        "t2m_c",
        "d2m_c",
        "vpd_kpa",
        "vpd_60d",
        "oni",
        "oni_lag1",
        "oni_lag2",
        "dmi",
        "dmi_lag1",
        "dmi_lag2",
    ):
        panel[col] = panel[col].astype(np.float32)
    return panel.sort_values(["grid_id", "year_month"]).reset_index(drop=True)


def _conformal_qhat(y_true: np.ndarray, q_low: np.ndarray, q_high: np.ndarray, alpha: float = 0.20) -> float:
    """Compute finite-sample CQR margin strictly on historical OOF predictions."""
    scores = np.maximum(q_low - y_true, y_true - q_high)
    n = len(scores)
    if n == 0:
        return 0.0
    level = min(1.0, ((1.0 - alpha) * (n + 1)) / n)
    return float(np.quantile(scores, level, method="higher"))


def _impute_dmi_with_train_median(
    tr_df: pd.DataFrame, te_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Uniformly impute missing DMI columns in test using strictly train-set medians."""
    tr_out = tr_df.copy()
    te_out = te_df.copy()
    for col in ("dmi", "dmi_lag1", "dmi_lag2"):
        med = float(tr_out[col].median())
        tr_out[col] = tr_out[col].fillna(med).astype(np.float32)
        te_out[col] = te_out[col].fillna(med).astype(np.float32)
    return tr_out, te_out


def _plot_blind_2026(
    monthly_df: pd.DataFrame,
    pred_h1_df: pd.DataFrame,
    boundary_4326: gpd.GeoDataFrame,
    master_4326: gpd.GeoDataFrame,
    out_path: Path,
) -> str:
    """Render 300 DPI 3-panel blind 2026 verification plot (time series + actual vs pred maps)."""
    m1 = monthly_df.loc[monthly_df["horizon"] == 1].sort_values("target_year_month")
    m2 = monthly_df.loc[monthly_df["horizon"] == 2].sort_values("target_year_month")
    m3 = monthly_df.loc[monthly_df["horizon"] == 3].sort_values("target_year_month")

    # Select driest observed month in 2026 for spatial map comparison
    driest_ym = m1.loc[m1["actual_sm_anom_mean"].idxmin(), "target_year_month"]
    driest_label = pd.Timestamp(driest_ym).strftime("%B %Y")
    snap = pred_h1_df.loc[pred_h1_df["target_year_month"] == pd.Timestamp(driest_ym)].copy()
    geo_snap = master_4326[["grid_id", "geometry"]].merge(snap, on="grid_id", how="inner")

    fig = plt.figure(figsize=(14.0, 9.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15])

    # Top panel spanning both columns: Monthly provincial trajectory in 2026
    ax_ts = fig.add_subplot(gs[0, :])
    x_dates = pd.to_datetime(m1["target_year_month"])
    x_labels = [d.strftime("%b\n%Y") for d in x_dates]
    x_idx = np.arange(len(x_dates))

    ax_ts.axhline(0.0, color="#555555", ls="--", lw=1.0, label="Historical Monthly Normal (0.0)")
    ax_ts.fill_between(
        x_idx,
        m1["pred_q10_mean"],
        m1["pred_q90_mean"],
        color="#d7191c",
        alpha=0.18,
        label="XGBoost h=1 Quantile Band [Q10, Q90]",
    )
    ax_ts.plot(x_idx, m1["actual_sm_anom_mean"], marker="o", lw=2.6, color="#111111", label="Actual SMAP L4 2026 (Held-Out Ground Truth)")
    ax_ts.plot(x_idx, m1["pred_xgb_mean"], marker="s", lw=2.2, color="#d7191c", label="Blind Forecast h=1 (XGBoost MSE)")
    ax_ts.plot(x_idx, m2["pred_xgb_mean"], marker="^", lw=1.7, ls="-.", color="#fdae61", label="Blind Forecast h=2 (XGBoost MSE)")
    ax_ts.plot(x_idx, m3["pred_xgb_mean"], marker="D", lw=1.7, ls=":", color="#2b83ba", label="Blind Forecast h=3 (XGBoost MSE)")

    ax_ts.set_xticks(x_idx)
    ax_ts.set_xticklabels(x_labels)
    ax_ts.set_ylabel("Provincial Mean Root-Zone SM Anomaly (z-score)")
    ax_ts.set_title("(a) Blind Out-of-Sample 2026 Forecast vs Observed NASA SMAP L4 (Trained Strictly <= Dec 2025)")
    ax_ts.grid(alpha=0.25, ls=":")
    ax_ts.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.94)

    # Bottom-left & Bottom-right: Actual vs Predicted Vulnerability Class in driest 2026 month
    class_palette = {
        "Low": "#2b83ba",
        "Moderate": "#abdda4",
        "High": "#fdae61",
        "Extreme": "#d7191c",
    }
    for ax, col, title_prefix in (
        (fig.add_subplot(gs[1, 0]), "actual_vuln_class_raw", f"(b) Observed SMAP L4 Dryness Class ({driest_label})"),
        (fig.add_subplot(gs[1, 1]), "pred_vuln_class_raw", f"(c) Blind Predicted Dryness Class (h=1, {driest_label})"),
    ):
        boundary_4326.plot(ax=ax, facecolor="#f4f4f2", edgecolor="#444444", linewidth=0.9, zorder=1)
        handles = []
        for cls_name in ("Extreme", "High", "Moderate", "Low"):
            sub = geo_snap.loc[geo_snap[col] == cls_name]
            if not sub.empty:
                sub.plot(ax=ax, facecolor=class_palette[cls_name], edgecolor="#444444", linewidth=0.14, zorder=2)
            handles.append(
                mpatches.Patch(
                    facecolor=class_palette[cls_name],
                    edgecolor="#444444",
                    label=f"{cls_name} (n={len(sub)})",
                )
            )
        ax.set_title(title_prefix)
        ax.set_xlabel("Longitude (deg E)")
        ax.set_ylabel("Latitude (deg N)")
        ax.grid(alpha=0.25, ls=":")
        ax.legend(handles=handles, loc="upper left", frameon=True, facecolor="white", framealpha=0.92)
        plots_mod._add_north_arrow_and_scalebar(ax)

    fig.suptitle("Blind Out-of-Sample 2026 Verification (2026 Held Out 100% During Training & Climatology Fit)")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return driest_label


def main() -> int:
    t0 = time.time()
    cfg = load_project_config()
    target_col = cfg["target"]["column"]
    horizons = [int(h) for h in cfg["temporal"]["horizons"]]
    random_seed = int(cfg["project"]["random_seed"])
    features_mod.assert_no_forbidden_features(FEATURE_COLUMNS, cfg)

    print("[1/4] Building real 2015-04..2026-11 panel (holding out 2026 completely)...")
    panel_ext = build_extended_panel_through_2026(cfg)
    neighbors = pd.read_parquet(PROCESSED_DATA_DIR / "grid_neighbors.parquet")
    base_panel = features_mod.add_causal_base_features(panel_ext, neighbors, target_col=target_col)

    max_2026_month = base_panel.loc[base_panel["year"] == 2026, "year_month"].max()
    n_months_2026 = int(base_panel.loc[base_panel["year"] == 2026, "year_month"].nunique())
    dmi_2026_nonnull = int(
        base_panel.loc[base_panel["year"] == 2026].drop_duplicates("year_month")["dmi"].notna().sum()
    )
    print(
        f"      Extended panel: {len(base_panel):,} rows | 2026 months={n_months_2026} "
        f"(2026-01..{max_2026_month.strftime('%Y-%m')}) | DMI available in 2026={dmi_2026_nonnull}/{n_months_2026} months"
    )

    print("[2/4] Training strictly on 2015-2025 (origin-causal embargo) & running 3-way DMI control on Blind 2026...")
    oof_hist = pd.read_parquet(METRICS_DIR / "predictions_oof.parquet")
    metric_rows: list[dict[str, object]] = []
    dmi_ablation_rows: list[dict[str, object]] = []
    monthly_rows: list[dict[str, object]] = []
    pred_h1_df: pd.DataFrame | None = None
    prospective_dec2026_mar2027: list[dict[str, object]] = []
    dmi_cols = {"dmi", "dmi_lag1", "dmi_lag2"}
    no_dmi_cols = [c for c in FEATURE_COLUMNS if c not in dmi_cols]

    for h in horizons:
        tr_raw, te_raw, clim = features_mod.prepare_expanding_window_fold(
            base_panel,
            neighbors,
            test_year=2026,
            horizon=h,
            target_col=target_col,
        )
        # Hard guard: zero 2026 data in train or climatology
        origin_cutoff = pd.Timestamp("2026-01-01") - pd.DateOffset(months=h)
        assert tr_raw["year_month"].max() <= origin_cutoff
        assert tr_raw["target_year_month"].max() <= origin_cutoff

        # Pre-2026 OOF CQR margin (strictly <= 2025 OOF; zero 2026 leakage)
        oof_h = oof_hist.loc[oof_hist["horizon"] == h]
        qhat_pre2026 = _conformal_qhat(
            oof_h["target_sm_anom"].to_numpy(dtype=np.float64),
            oof_h["pred_q10"].to_numpy(dtype=np.float64),
            oof_h["pred_q90"].to_numpy(dtype=np.float64),
            alpha=0.20,
        )

        # Primary FAIR comparison: uniform train-median DMI imputation for ALL models (incl. XGBoost)
        tr_df, te_df = _impute_dmi_with_train_median(tr_raw, te_raw)
        res = train_mod._fit_and_predict_fold(tr_df, te_df, random_seed=random_seed, fit_surrogate=True)

        yt = te_df["target_sm_anom"].to_numpy(dtype=np.float64)
        yt_raw = te_df["target_sm_raw"].to_numpy(dtype=np.float64)
        gids = te_df["grid_id"].to_numpy()
        t_idx = te_df["target_year_month"]
        mse_pers = float(np.mean((yt - res["preds"]["Persistence"]) ** 2))
        mse_clim = float(np.mean((yt - res["preds"]["Climatology"]) ** 2))
        yt_bin = (yt <= te_df["anom_p15"].to_numpy(dtype=np.float64)).astype(int)
        q_m = compute_quantile_metrics(yt, res["q10"], res["q50"], res["q90"])
        cqr_cov = float(
            np.mean((yt >= (res["q10"] - qhat_pre2026)) & (yt <= (res["q90"] + qhat_pre2026)))
        )

        for model_name, yp in res["preds"].items():
            yp_raw = train_mod._reconstruct_raw(yp, te_df)
            reg_m = compute_regression_metrics(
                yt,
                yp,
                y_true_raw=yt_raw,
                y_pred_raw=yp_raw,
                mse_persistence=mse_pers,
                mse_climatology=mse_clim,
                grid_ids=gids,
                time_index=t_idx,
            )
            cls_m = compute_extreme_dry_classification_metrics(
                yt_bin,
                res["probs"][model_name],
                (yp <= te_df["anom_p15"].to_numpy(dtype=np.float64)).astype(int),
            )
            row = {
                "horizon": h,
                "model": model_name,
                "dmi_regime": "uniform_train_median_dmi",
                "n_train": int(len(tr_df)),
                "n_test_2026": int(len(te_df)),
                **reg_m,
                **cls_m,
            }
            if model_name == "XGBoost_Q50":
                row.update(q_m)
                row["cqr_qhat_pre2026"] = qhat_pre2026
                row["cqr_coverage_80pct"] = cqr_cov
            metric_rows.append(row)
            if model_name in ("Multiple_OLS", "Ridge", "XGBoost_MSE"):
                dmi_ablation_rows.append(
                    {
                        "horizon": h,
                        "dmi_regime": "uniform_train_median_dmi",
                        "model": model_name,
                        "rmse_anom": reg_m["rmse_anom"],
                        "r2_anom": reg_m["r2_anom"],
                        "ss_climatology": reg_m["ss_climatology"],
                        "pr_auc": cls_m["pr_auc"],
                        "brier_score": cls_m["brier_score"],
                    }
                )

        # Controlled DMI sensitivity checks: (b) raw NaN routing in XGBoost vs (c) drop DMI completely
        for regime_name, tr_r, te_r, fcols in (
            ("raw_xgb_nan_dmi", tr_raw, te_raw, FEATURE_COLUMNS),
            ("drop_dmi_features", tr_raw, te_raw, no_dmi_cols),
        ):
            res_r = train_mod._fit_and_predict_fold(
                tr_r, te_r, random_seed=random_seed, fit_surrogate=False, feature_cols=fcols
            )
            for model_name in ("Multiple_OLS", "Ridge", "XGBoost_MSE"):
                yp_r = res_r["preds"][model_name]
                yp_raw_r = train_mod._reconstruct_raw(yp_r, te_r)
                reg_r = compute_regression_metrics(
                    yt,
                    yp_r,
                    y_true_raw=yt_raw,
                    y_pred_raw=yp_raw_r,
                    mse_persistence=mse_pers,
                    mse_climatology=mse_clim,
                    grid_ids=gids,
                    time_index=t_idx,
                )
                cls_r = compute_extreme_dry_classification_metrics(
                    yt_bin,
                    res_r["probs"][model_name],
                    (yp_r <= te_r["anom_p15"].to_numpy(dtype=np.float64)).astype(int),
                )
                dmi_ablation_rows.append(
                    {
                        "horizon": h,
                        "dmi_regime": regime_name,
                        "model": model_name,
                        "rmse_anom": reg_r["rmse_anom"],
                        "r2_anom": reg_r["r2_anom"],
                        "ss_climatology": reg_r["ss_climatology"],
                        "pr_auc": cls_r["pr_auc"],
                        "brier_score": cls_r["brier_score"],
                    }
                )

        # Monthly breakdown for XGBoost (under fair uniform DMI imputation)
        pred_raw = train_mod._reconstruct_raw(res["preds"]["XGBoost_MSE"], te_df)
        eval_df = te_df[
            ["grid_id", "target_year_month", "target_sm_anom", "target_sm_raw", "anom_p15", "raw_p10", "raw_p20", "raw_p40", "oni"]
        ].copy()
        eval_df["pred_xgb_mse"] = res["preds"]["XGBoost_MSE"]
        eval_df["pred_xgb_raw"] = pred_raw
        eval_df["pred_q10"] = res["q10"]
        eval_df["pred_q90"] = res["q90"]
        eval_df["pred_cqr_q10"] = res["q10"] - qhat_pre2026
        eval_df["pred_cqr_q90"] = res["q90"] + qhat_pre2026
        eval_df["actual_vuln_class_raw"] = assign_vulnerability_class(
            eval_df["target_sm_raw"].to_numpy(),
            eval_df["raw_p10"].to_numpy(),
            eval_df["raw_p20"].to_numpy(),
            eval_df["raw_p40"].to_numpy(),
        )
        eval_df["pred_vuln_class_raw"] = assign_vulnerability_class(
            eval_df["pred_xgb_raw"].to_numpy(),
            eval_df["raw_p10"].to_numpy(),
            eval_df["raw_p20"].to_numpy(),
            eval_df["raw_p40"].to_numpy(),
        )
        if h == 1:
            pred_h1_df = eval_df.copy()

        for ym, grp in eval_df.groupby("target_year_month"):
            err = grp["target_sm_anom"] - grp["pred_xgb_mse"]
            cov = float(((grp["target_sm_anom"] >= grp["pred_q10"]) & (grp["target_sm_anom"] <= grp["pred_q90"])).mean())
            cov_cqr = float(((grp["target_sm_anom"] >= grp["pred_cqr_q10"]) & (grp["target_sm_anom"] <= grp["pred_cqr_q90"])).mean())
            monthly_rows.append(
                {
                    "horizon": h,
                    "target_year_month": pd.Timestamp(ym).strftime("%Y-%m-%d"),
                    "actual_sm_anom_mean": float(grp["target_sm_anom"].mean()),
                    "pred_xgb_mean": float(grp["pred_xgb_mse"].mean()),
                    "pred_q10_mean": float(grp["pred_q10"].mean()),
                    "pred_q90_mean": float(grp["pred_q90"].mean()),
                    "actual_sm_raw_mean": float(grp["target_sm_raw"].mean()),
                    "pred_xgb_raw_mean": float(grp["pred_xgb_raw"].mean()),
                    "rmse_anom": float(np.sqrt(np.mean(err**2))),
                    "mae_anom": float(np.mean(np.abs(err))),
                    "coverage_80pct": cov,
                    "cqr_coverage_80pct": cov_cqr,
                    "actual_extreme_grids": int((grp["actual_vuln_class_raw"] == "Extreme").sum()),
                    "pred_extreme_grids": int((grp["pred_vuln_class_raw"] == "Extreme").sum()),
                    "actual_high_plus_extreme_grids": int(grp["actual_vuln_class_raw"].isin(["Extreme", "High"]).sum()),
                    "pred_high_plus_extreme_grids": int(grp["pred_vuln_class_raw"].isin(["Extreme", "High"]).sum()),
                }
            )

        # Pure prospective forecast from latest observed origin (2026-11-01 -> 2026-12..2027-03)
        full_trans_2026 = clim.transform_panel(base_panel, neighbors)
        origin_nov2026 = full_trans_2026.loc[
            full_trans_2026["year_month"] == max_2026_month
        ].reset_index(drop=True)
        _, origin_nov2026 = _impute_dmi_with_train_median(tr_df, origin_nov2026)
        xgb_full = train_mod._make_xgb_mse(random_seed)
        xgb_full.fit(
            tr_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32),
            tr_df["target_sm_anom"].to_numpy(dtype=np.float64),
        )
        fut_pred = xgb_full.predict(origin_nov2026[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
        fut_ym = (max_2026_month + pd.DateOffset(months=h)).strftime("%Y-%m-%d")
        prospective_dec2026_mar2027.append(
            {
                "origin_month": max_2026_month.strftime("%Y-%m-%d"),
                "horizon": h,
                "forecast_target_month": fut_ym,
                "pred_sm_anom_mean": float(np.mean(fut_pred)),
                "pred_sm_anom_p10_spatial": float(np.percentile(fut_pred, 10)),
                "pred_sm_anom_p90_spatial": float(np.percentile(fut_pred, 90)),
                "pred_extreme_anom_grids_le_p15": int(
                    np.sum(fut_pred <= origin_nov2026["anom_p15"].to_numpy())
                ),
                "note": "Prospective forecast without observed ground truth yet; trained strictly <= origin_cutoff (pre-2026).",
            }
        )

        xgb_row = [r for r in metric_rows if r["horizon"] == h and r["model"] == "XGBoost_MSE"][-1]
        print(
            f"  Blind 2026 h={h} (uniform DMI) | XGB R2={xgb_row['r2_anom']:+.3f} | RMSE={xgb_row['rmse_anom']:.3f} | "
            f"SS_pers={xgb_row['ss_persistence']:+.3f} | SS_clim={xgb_row['ss_climatology']:+.3f} | "
            f"PR-AUC={xgb_row['pr_auc']:.3f} | Cov80 raw={q_m['coverage_80pct']*100:.1f}% -> CQR={cqr_cov*100:.1f}%"
        )

    metrics_df = pd.DataFrame(metric_rows)
    dmi_ablation_df = pd.DataFrame(dmi_ablation_rows)
    monthly_df = pd.DataFrame(monthly_rows)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(METRICS_DIR / "blind_test_2026_metrics.csv", index=False)
    dmi_ablation_df.to_csv(METRICS_DIR / "blind_test_2026_dmi_ablation.csv", index=False)
    monthly_df.to_csv(METRICS_DIR / "blind_test_2026_monthly.csv", index=False)

    print("[3/4] Rendering 300 DPI blind 2026 verification figure...")
    boundary_4326 = gpd.read_file(RAW_DATA_DIR / "kalteng_boundary.gpkg").to_crs("EPSG:4326")
    master_4326 = gpd.read_file(PROCESSED_DATA_DIR / "master_grid.gpkg").to_crs("EPSG:4326")
    assert pred_h1_df is not None
    driest_label = _plot_blind_2026(
        monthly_df,
        pred_h1_df,
        boundary_4326,
        master_4326,
        FIGURES_DIR / "fig6_blind_holdout_2026.png",
    )

    summary_payload = {
        "train_window": "2015-04-01 .. 2025-12-01 (with h-month embargo gap; zero 2026 leakage)",
        "blind_test_window": f"2026-01-01 .. {max_2026_month.strftime('%Y-%m-%d')} ({n_months_2026} months, {n_months_2026 * 704:,} grid-months)",
        "dmi_observed_months_in_2026": dmi_2026_nonnull,
        "viirs_2026_status": "Not yet published by NASA FIRMS yearly archive as of 2026-12-31",
        "driest_observed_month_2026": driest_label,
        "prospective_forecasts_from_2026_11": prospective_dec2026_mar2027,
    }
    (METRICS_DIR / "blind_test_2026_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    print("\n[4/4] Monthly Blind 2026 Comparison (h=1, Provincial Mean):")
    m1 = monthly_df.loc[monthly_df["horizon"] == 1]
    print(
        m1[
            [
                "target_year_month",
                "actual_sm_anom_mean",
                "pred_xgb_mean",
                "rmse_anom",
                "coverage_80pct",
                "actual_extreme_grids",
                "pred_extreme_grids",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(f"\n[Blind Test 2026 COMPLETE] Elapsed={time.time() - t0:.1f}s | Driest month={driest_label}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
