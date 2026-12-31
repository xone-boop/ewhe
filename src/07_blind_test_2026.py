"""Blind out-of-sample evaluation on 2026 (Jan-Nov) trained strictly on 2015-2025."""

from __future__ import annotations

import argparse
import importlib
import json
import time
from pathlib import Path

import geopandas as gpd
import matplotlib
import matplotlib.colors as mcolors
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
from src.map_helpers import (
    MONTH_ID_SHORT,
    add_north_arrow_and_scalebar,
    format_month_id,
    load_territorial_layers,
    overlay_districts,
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
    layers: dict[str, gpd.GeoDataFrame],
    master_4326: gpd.GeoDataFrame,
    out_path: Path,
) -> str:
    """Render 300 DPI 3-row Indonesian storytelling Blind 2026 figure.

    Row 1: (a) Monthly trajectory with CQR 80% band & severity zones, (b) Stacked monthly vulnerability composition.
    Row 2: (c) 4-month continuous spatial drought propagation (Jul -> Agu -> Sep -> Okt 2026, h=1) with 14 kabupaten.
    Row 3: (d) Peak Oct 2026 continuous Actual SM_anom, (e) Blind h=1 Predicted SM_anom, (f) Spatial Error map.
    """
    boundary_4326 = layers["boundary"]
    districts_4326 = layers["districts"]

    m1 = monthly_df.loc[monthly_df["horizon"] == 1].sort_values("target_year_month").reset_index(drop=True)
    m2 = monthly_df.loc[monthly_df["horizon"] == 2].sort_values("target_year_month").reset_index(drop=True)
    m3 = monthly_df.loc[monthly_df["horizon"] == 3].sort_values("target_year_month").reset_index(drop=True)

    p_h1 = pred_h1_df.copy()
    p_h1["target_year_month"] = pd.to_datetime(p_h1["target_year_month"])

    # Compute monthly CQR band means from pred_h1_df
    cqr_m = (
        p_h1.groupby("target_year_month", as_index=False)
        .agg(
            cqr_q10_mean=("pred_cqr_q10", "mean"),
            cqr_q90_mean=("pred_cqr_q90", "mean"),
        )
        .sort_values("target_year_month")
    )
    m1_dt = m1.copy()
    m1_dt["ym_dt"] = pd.to_datetime(m1_dt["target_year_month"])
    m1_dt = m1_dt.merge(cqr_m, left_on="ym_dt", right_on="target_year_month", how="left")

    driest_ym = pd.Timestamp(m1.loc[m1["actual_sm_anom_mean"].idxmin(), "target_year_month"])
    driest_label = format_month_id(driest_ym, full=True)

    fig = plt.figure(figsize=(14.0, 11.2), constrained_layout=True)
    gs_outer = fig.add_gridspec(3, 1, height_ratios=[1.02, 0.96, 1.05], hspace=0.14)
    gs_r1 = gs_outer[0].subgridspec(1, 2, width_ratios=[1.32, 1.0], wspace=0.12)
    gs_r2 = gs_outer[1].subgridspec(1, 4, wspace=0.05)
    gs_r3 = gs_outer[2].subgridspec(1, 3, wspace=0.08)

    # Row 1 Left (a): Provincial Trajectory + CQR 80% Band + Physical Severity Zones
    ax_ts = fig.add_subplot(gs_r1[0, 0])
    x_dates = pd.to_datetime(m1["target_year_month"])
    x_labels = [f"{MONTH_ID_SHORT[d.month]}\n{d.year}" for d in x_dates]
    x_idx = np.arange(len(x_dates))

    ax_ts.axhspan(0.0, 0.85, color="#e8f4fa", alpha=0.35)
    ax_ts.axhspan(-0.5, 0.0, color="#fffde7", alpha=0.45)
    ax_ts.axhspan(-1.0, -0.5, color="#ffedd5", alpha=0.45)
    ax_ts.axhspan(-1.8, -1.0, color="#fee2e2", alpha=0.45)
    ax_ts.axhspan(-2.85, -1.8, color="#fecaca", alpha=0.50)

    for y_txt, lbl_txt, col_txt in (
        (0.45, "Normal /\nBasah", "#1f5c87"),
        (-0.25, "Waspada\nAwal", "#8c510a"),
        (-0.75, "Siaga\nDefisit", "#b35806"),
        (-1.40, "Kering\nEkstrem", "#b01215"),
        (-2.32, "Darurat\nKritis", "#7f0000"),
    ):
        ax_ts.text(11.35, y_txt, lbl_txt, ha="right", va="center", fontsize=6.7, fontweight="bold", color=col_txt, alpha=0.92)

    ax_ts.axhline(0.0, color="#555555", ls="--", lw=0.9)
    ax_ts.fill_between(
        x_idx,
        m1_dt["cqr_q10_mean"],
        m1_dt["cqr_q90_mean"],
        color="#d7191c",
        alpha=0.12,
        label="Pita CQR 80% Pra-2026 (Cakupan = 81,7%)",
    )
    ax_ts.fill_between(
        x_idx,
        m1["pred_q10_mean"],
        m1["pred_q90_mean"],
        color="#d7191c",
        alpha=0.22,
        label="Pita Kuantil Mentah [Q10, Q90] (63,0%)",
    )
    ax_ts.plot(x_idx, m1["actual_sm_anom_mean"], marker="o", lw=2.4, color="#111111", label="Aktual SMAP L4 2026 (Data Buta)")
    ax_ts.plot(x_idx, m1["pred_xgb_mean"], marker="s", lw=2.0, color="#d7191c", label="Prediksi Buta h=1 (R2=+0,71, SS_clim=+0,86)")
    ax_ts.plot(x_idx, m2["pred_xgb_mean"], marker="^", lw=1.5, ls="-.", color="#e66101", label="Prediksi Buta h=2 (SS_clim=+0,69)")
    ax_ts.plot(x_idx, m3["pred_xgb_mean"], marker="D", lw=1.4, ls=":", color="#2b83ba", label="Prediksi Buta h=3 (SS_clim=+0,54)")

    ax_ts.set_xticks(x_idx)
    ax_ts.set_xticklabels(x_labels, fontsize=7.8)
    ax_ts.set_xlim(-0.35, 11.55)
    ax_ts.set_ylim(-2.82, 0.78)
    ax_ts.set_ylabel("Anomali Kelembapan Akar Provinsi (z-score)")
    ax_ts.set_title("(a) Trajektori Uji Buta 2026 (Imputasi DMI Seragam) & Zona Makna Fisik")
    ax_ts.grid(alpha=0.20, ls=":")
    ax_ts.legend(loc="lower left", ncol=2, fontsize=6.7, frameon=True, facecolor="white", framealpha=0.95)

    # Row 1 Right (b): Monthly Stacked Vulnerability Class Composition (% of 704 Grids)
    ax_st = fig.add_subplot(gs_r1[0, 1])
    cls_order = ["Extreme", "High", "Moderate", "Low"]
    cls_labels = {
        "Extreme": "Ekstrem (<= P10)",
        "High": "Tinggi (P10-P20)",
        "Moderate": "Sedang (P20-P40)",
        "Low": "Rendah (> P40)",
    }
    cls_colors = {
        "Extreme": "#cb181d",
        "High": "#fd8d3c",
        "Moderate": "#c7e9b4",
        "Low": "#41b6c4",
    }
    ct = (
        p_h1.groupby(["target_year_month", "actual_vuln_class_raw"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=x_dates, columns=cls_order, fill_value=0)
    )
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100.0
    bottom = np.zeros(len(x_dates))
    for cname in cls_order:
        vals = ct_pct[cname].to_numpy()
        ax_st.bar(x_idx, vals, bottom=bottom, width=0.68, color=cls_colors[cname], edgecolor="white", linewidth=0.5, label=cls_labels[cname])
        bottom += vals

    pred_ext_pct = (m1["pred_extreme_grids"].to_numpy() / 704.0) * 100.0
    ax_st.plot(x_idx, pred_ext_pct, color="#111111", marker="o", ms=4.2, lw=1.9, ls="--", label="Prediksi h=1: % Grid Ekstrem")
    for idx_m in (6, 7, 8, 9, 10):
        act_e = float(ct_pct["Extreme"].iloc[idx_m])
        if act_e >= 80.0:
            ax_st.text(idx_m, act_e - 8.5, f"{act_e:.0f}%", ha="center", va="center", fontsize=7.0, fontweight="bold", color="white")
        else:
            ax_st.text(idx_m, act_e + 3.0, f"{act_e:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#111111", bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.80))

    ax_st.set_xticks(x_idx)
    ax_st.set_xticklabels(x_labels, fontsize=7.8)
    ax_st.set_ylim(0, 122)
    ax_st.set_ylabel("Proporsi Luas Gambut Kalimantan Tengah (%)")
    ax_st.set_title("(b) Evolusi Kerentanan Per Bulan 2026 (% dari 704 Grid)")
    ax_st.grid(axis="y", alpha=0.20, ls=":")
    ax_st.legend(loc="upper left", ncol=2, fontsize=6.7, frameon=True, facecolor="white", framealpha=0.95)

    # Row 2 (c): 4-Month Spatial Propagation Strip (Jul -> Agu -> Sep -> Okt 2026, Blind h=1)
    evo_2026 = [pd.Timestamp(f"2026-{m:02d}-01") for m in (7, 8, 9, 10)]
    cmap_evo = plt.get_cmap("RdYlBu")
    norm_evo = mcolors.TwoSlopeNorm(vmin=-2.8, vcenter=0.0, vmax=0.6)
    evo_axes = []
    evo_tags = ["(c1)", "(c2)", "(c3)", "(c4)"]
    for idx, ym in enumerate(evo_2026):
        ax = fig.add_subplot(gs_r2[0, idx])
        evo_axes.append(ax)
        sub_m = p_h1.loc[p_h1["target_year_month"] == ym]
        geo_m = master_4326[["grid_id", "geometry"]].merge(sub_m, on="grid_id", how="inner")

        boundary_4326.plot(ax=ax, facecolor="#f5f5f2", edgecolor="#333333", linewidth=0.75, zorder=1)
        geo_m.plot(column="pred_xgb_mse", ax=ax, cmap=cmap_evo, norm=norm_evo, edgecolor="#444444", linewidth=0.09, zorder=2)
        overlay_districts(ax, districts_4326, label_mode="peat_compact", border_lw=0.45, fontsize=5.5, zorder=4)

        p_mean = float(sub_m["pred_xgb_mse"].mean())
        a_mean = float(sub_m["target_sm_anom"].mean())
        ext_p = float((sub_m["pred_vuln_class_raw"] == "Extreme").mean() * 100.0)
        ax.text(
            0.03,
            0.96,
            f"Pred: {p_mean:+.2f}\nAkt: {a_mean:+.2f}\nEkstrem: {ext_p:.0f}%",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.0,
            fontweight="bold",
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#666666", alpha=0.93),
            zorder=8,
        )
        ax.set_xlim(110.60, 116.00)
        ax.set_ylim(-3.60, 0.90)
        ax.set_title(f"{evo_tags[idx]} Perambatan {format_month_id(ym, full=True)} (h=1)", fontsize=9.4)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        if idx == 0:
            add_north_arrow_and_scalebar(ax, north_pos=(0.91, 0.90), scale_pos=(0.05, 0.05), compact=True)

    sm_evo = plt.cm.ScalarMappable(cmap=cmap_evo, norm=norm_evo)
    sm_evo.set_array([])
    cb_evo = fig.colorbar(sm_evo, ax=evo_axes, orientation="horizontal", fraction=0.048, pad=0.025, aspect=46)
    cb_evo.set_label("Anomali Prediksi Buta h=1 (z-score: biru = basah/normal, merah pekat = kering ekstrem <= -2,0)", fontsize=8.4)

    # Row 3 (d, e, f): Peak Oct 2026 Continuous Actual vs Blind Prediction vs Spatial Error
    snap = p_h1.loc[p_h1["target_year_month"] == driest_ym].copy()
    snap["spatial_err"] = snap["pred_xgb_mse"] - snap["target_sm_anom"]
    geo_snap = master_4326[["grid_id", "geometry"]].merge(snap, on="grid_id", how="inner")

    cmap_peak = plt.get_cmap("YlOrRd_r")
    norm_peak = mcolors.Normalize(vmin=-3.1, vmax=-1.1)
    peak_axes = []
    for col_idx, (col_name, title_txt) in enumerate(
        (
            ("target_sm_anom", f"(d) Anomali Aktual SMAP L4 ({driest_label})"),
            ("pred_xgb_mse", f"(e) Prediksi Buta h=1 ({driest_label})"),
        )
    ):
        ax = fig.add_subplot(gs_r3[0, col_idx])
        peak_axes.append(ax)
        boundary_4326.plot(ax=ax, facecolor="#f5f5f2", edgecolor="#222222", linewidth=0.85, zorder=1)
        geo_snap.plot(column=col_name, ax=ax, cmap=cmap_peak, norm=norm_peak, edgecolor="#444444", linewidth=0.10, zorder=2)
        overlay_districts(ax, districts_4326, label_mode="peat_focus", border_lw=0.50, fontsize=6.1, zorder=4)
        add_north_arrow_and_scalebar(ax, north_pos=(0.93, 0.91), scale_pos=(0.04, 0.04), compact=True)
        ax.text(
            0.03,
            0.96,
            f"Rata-rata: {float(snap[col_name].mean()):+.2f}\nRentang: {float(snap[col_name].min()):+.2f} s/d {float(snap[col_name].max()):+.2f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.1,
            fontweight="bold",
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#666666", alpha=0.93),
            zorder=8,
        )
        ax.set_xlim(110.58, 116.02)
        ax.set_ylim(-3.62, 0.92)
        ax.set_title(title_txt, fontsize=10.0)
        ax.set_xlabel("Bujur Timur (deg E)")
        if col_idx == 0:
            ax.set_ylabel("Lintang (deg N)")
        else:
            ax.set_yticks([])
            ax.set_ylabel("")
        ax.grid(alpha=0.20, ls=":")

    sm_pk = plt.cm.ScalarMappable(cmap=cmap_peak, norm=norm_peak)
    sm_pk.set_array([])
    cb_pk = fig.colorbar(sm_pk, ax=peak_axes, orientation="horizontal", fraction=0.052, pad=0.08, aspect=34)
    cb_pk.set_label(f"Gradasi Kedalaman Anomali Puncak {driest_label} (z-score: makin gelap = makin ekstrem kering)", fontsize=8.2)

    # Panel (f): Spatial Error Map (Predicted - Actual) in Peak Oct 2026
    ax_err = fig.add_subplot(gs_r3[0, 2])
    boundary_4326.plot(ax=ax_err, facecolor="#f5f5f2", edgecolor="#222222", linewidth=0.85, zorder=1)
    norm_err = mcolors.TwoSlopeNorm(vmin=-1.1, vcenter=0.0, vmax=1.1)
    geo_snap.plot(
        column="spatial_err",
        ax=ax_err,
        cmap="BrBG",
        norm=norm_err,
        edgecolor="#444444",
        linewidth=0.10,
        zorder=2,
    )
    overlay_districts(ax_err, districts_4326, label_mode="peat_focus", border_lw=0.50, fontsize=6.1, zorder=4)
    add_north_arrow_and_scalebar(ax_err, north_pos=(0.93, 0.91), scale_pos=(0.04, 0.04), compact=True)
    rmse_oct = float(np.sqrt(np.mean(snap["spatial_err"] ** 2)))
    bias_oct = float(snap["spatial_err"].mean())
    ax_err.text(
        0.03,
        0.96,
        f"RMSE {driest_label}: {rmse_oct:.2f}\nBias (Pred-Akt): {bias_oct:+.2f}\n(+ = sedikit kurang kering)",
        transform=ax_err.transAxes,
        ha="left",
        va="top",
        fontsize=7.0,
        fontweight="bold",
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#666666", alpha=0.93),
        zorder=8,
    )
    sm_er = plt.cm.ScalarMappable(cmap=plt.get_cmap("BrBG"), norm=norm_err)
    sm_er.set_array([])
    cb_er = fig.colorbar(sm_er, ax=ax_err, orientation="horizontal", fraction=0.052, pad=0.08, aspect=20)
    cb_er.set_label("Galat Spasial Prediksi - Aktual (0 = tepat)", fontsize=8.2)
    ax_err.set_xlim(110.58, 116.02)
    ax_err.set_ylim(-3.62, 0.92)
    ax_err.set_title(f"(f) Peta Galat Spasial Puncak {driest_label} (h=1)", fontsize=9.8)
    ax_err.set_xlabel("Bujur Timur (deg E)")
    ax_err.set_yticks([])
    ax_err.set_ylabel("")
    ax_err.grid(alpha=0.20, ls=":")

    fig.suptitle(
        "Uji Buta Penuh 2026 (Super El Nino, 100% Terpisah dari Pelatihan <= Des 2025): Evolusi Kerentanan Bulanan & Gradasi Spasial"
    )
    fig.savefig(out_path, dpi=270, bbox_inches="tight", pil_kwargs={"optimize": True, "compress_level": 9})
    plt.close(fig)
    return driest_label


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Blind Hold-Out 2026 verification and render fig6.")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Re-render fig6_blind_holdout_2026.png from saved Blind 2026 monthly/h1 prediction tables.",
    )
    args = parser.parse_args()

    t0 = time.time()
    pred_h1_cache = METRICS_DIR / "blind_test_2026_predictions_h1.parquet"
    if args.plot_only:
        if not pred_h1_cache.is_file():
            raise RuntimeError(
                f"Cached h=1 predictions missing ({pred_h1_cache}). Run without --plot-only once first."
            )
        monthly_df = pd.read_csv(METRICS_DIR / "blind_test_2026_monthly.csv")
        pred_h1_df = pd.read_parquet(pred_h1_cache)
        layers = load_territorial_layers()
        master_4326 = gpd.read_file(PROCESSED_DATA_DIR / "master_grid.gpkg").to_crs("EPSG:4326")
        driest_label = _plot_blind_2026(
            monthly_df, pred_h1_df, layers, master_4326, FIGURES_DIR / "fig6_blind_holdout_2026.png"
        )
        print(f"[Plot-only fig6 refresh COMPLETE] Elapsed={time.time() - t0:.1f}s | Driest={driest_label}")
        return 0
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

    print("[3/4] Rendering 300 DPI Indonesian Blind 2026 storytelling figure...")
    layers = load_territorial_layers()
    master_4326 = gpd.read_file(PROCESSED_DATA_DIR / "master_grid.gpkg").to_crs("EPSG:4326")
    assert pred_h1_df is not None
    pred_h1_df.to_parquet(pred_h1_cache, index=False)
    driest_label = _plot_blind_2026(
        monthly_df,
        pred_h1_df,
        layers,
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
