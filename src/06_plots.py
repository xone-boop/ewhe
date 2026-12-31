"""Phase 5: Render publication-ready 300 DPI figures directly from outputs/metrics and processed data."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import matplotlib
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from src.config import FIGURES_DIR, METRICS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.titlesize": 13,
        "figure.titleweight": "bold",
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _add_north_arrow_and_scalebar(ax: plt.Axes) -> None:
    """Add a clean north arrow and ~100 km scale bar (at ~2 deg S, 1 deg lon ~ 111.2 km)."""
    ax.annotate(
        "N",
        xy=(0.95, 0.94),
        xytext=(0.95, 0.84),
        xycoords="axes fraction",
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color="#222222", lw=1.4),
    )
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    x0 = xlim[0] + 0.05 * (xlim[1] - xlim[0])
    y0 = ylim[0] + 0.06 * (ylim[1] - ylim[0])
    deg_100km = 100.0 / 111.2
    ax.plot([x0, x0 + deg_100km], [y0, y0], color="#222222", lw=2.5, solid_capstyle="butt")
    ax.text(
        x0 + deg_100km / 2.0,
        y0 + 0.018 * (ylim[1] - ylim[0]),
        "100 km",
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color="#222222",
    )


def plot_fig0_eda_distributions(panel: pd.DataFrame, out_path: Path) -> None:
    """Render 2x2 seasonal EDA histograms (Dry Jun-Oct vs Wet Nov-May) + peat distribution."""
    dry_mask = panel["month"].isin([6, 7, 8, 9, 10])
    dry = panel.loc[dry_mask]
    wet = panel.loc[~dry_mask]
    grid_static = panel.drop_duplicates("grid_id")

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), constrained_layout=True)

    specs = [
        (axes[0, 0], "sm_rootzone", "SMAP L4 Root-Zone Soil Moisture (m3/m3)", (0.0, 0.95)),
        (axes[0, 1], "rain_60d", "CHIRPS 60-Day Cumulative Rainfall (mm)", (0.0, 1300.0)),
        (axes[1, 0], "vpd_kpa", "ERA5-Land Vapor Pressure Deficit (kPa)", (0.15, 1.85)),
    ]
    for ax, col, xlabel, xlim in specs:
        ax.hist(
            wet[col].dropna(),
            bins=36,
            range=xlim,
            density=True,
            alpha=0.55,
            color="#2b83ba",
            label=f"Wet Season Nov-May (med={wet[col].median():.2f})",
        )
        ax.hist(
            dry[col].dropna(),
            bins=36,
            range=xlim,
            density=True,
            alpha=0.55,
            color="#d7191c",
            label=f"Dry Season Jun-Oct (med={dry[col].median():.2f})",
        )
        ax.axvline(wet[col].median(), color="#1f5c87", ls="--", lw=1.3)
        ax.axvline(dry[col].median(), color="#9e1114", ls="--", lw=1.3)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.grid(alpha=0.22, ls=":")
        ax.legend(frameon=True, facecolor="white", framealpha=0.9)

    ax4 = axes[1, 1]
    ax4.hist(
        grid_static["peat_fraction"].dropna(),
        bins=24,
        range=(0.20, 1.0),
        color="#4d9221",
        alpha=0.75,
        edgecolor="white",
    )
    ax4.axvline(
        grid_static["peat_fraction"].median(),
        color="#1b4d12",
        ls="--",
        lw=1.4,
        label=f"Median={grid_static['peat_fraction'].median():.2f} (n={len(grid_static)} grids)",
    )
    ax4.set_xlabel("Grid Peatland Fraction (GPM 2.0, Locked >= 0.20)")
    ax4.set_ylabel("Number of 9 km Grid Cells")
    ax4.grid(alpha=0.22, ls=":")
    ax4.legend(frameon=True, facecolor="white", framealpha=0.9)

    axes[0, 0].set_title("(a) Root-Zone Soil Moisture by Season")
    axes[0, 1].set_title("(b) 60-Day Rainfall Supply by Season")
    axes[1, 0].set_title("(c) Atmospheric Evaporative Demand (VPD)")
    axes[1, 1].set_title("(d) Peatland Area Fraction Distribution")
    fig.suptitle("Exploratory Distributions of Core Hydro-Climatic & Peatland Variables (2015-2025)")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig1_master_grid_peat(
    boundary_4326: gpd.GeoDataFrame,
    master_4326: gpd.GeoDataFrame,
    out_path: Path,
) -> None:
    """Render side-by-side maps of Central Kalimantan Master Grid peat fraction & 5 spatial blocks."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.2), constrained_layout=True)

    # Panel A: Peat Fraction
    ax = axes[0]
    boundary_4326.plot(ax=ax, facecolor="#f4f4f2", edgecolor="#444444", linewidth=0.9, zorder=1)
    master_4326.plot(
        column="peat_fraction",
        ax=ax,
        cmap="YlGn",
        vmin=0.20,
        vmax=1.00,
        edgecolor="#555555",
        linewidth=0.15,
        legend=True,
        legend_kwds={"label": "Peatland Fraction (GPM 2.0)", "shrink": 0.78, "pad": 0.02},
        zorder=2,
    )
    ax.set_title(f"(a) Master Grid 9 km (EPSG:6933, n={len(master_4326)} Peat Grids)")
    ax.set_xlabel("Longitude (deg E)")
    ax.set_ylabel("Latitude (deg N)")
    ax.grid(alpha=0.25, ls=":")
    _add_north_arrow_and_scalebar(ax)

    # Panel B: 5 Spatial CV Blocks
    ax2 = axes[1]
    boundary_4326.plot(ax=ax2, facecolor="#f4f4f2", edgecolor="#444444", linewidth=0.9, zorder=1)
    block_colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]
    handles = []
    for blk_id in sorted(master_4326["spatial_block_id"].unique()):
        sub = master_4326.loc[master_4326["spatial_block_id"] == blk_id]
        color = block_colors[int(blk_id) % len(block_colors)]
        sub.plot(ax=ax2, facecolor=color, edgecolor="#333333", linewidth=0.18, alpha=0.88, zorder=2)
        handles.append(
            mpatches.Patch(
                facecolor=color,
                edgecolor="#333333",
                label=f"Block {int(blk_id)} (n={len(sub)})",
            )
        )
    ax2.set_title("(b) Compact Spatial Block CV Partitions (K=5)")
    ax2.set_xlabel("Longitude (deg E)")
    ax2.set_ylabel("Latitude (deg N)")
    ax2.grid(alpha=0.25, ls=":")
    ax2.legend(handles=handles, loc="upper left", frameon=True, facecolor="white", framealpha=0.92)
    _add_north_arrow_and_scalebar(ax2)

    fig.suptitle("Central Kalimantan Equal-Area Peatland Master Grid & Spatial Cross-Validation Blocks")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_skill_decay(
    summary_df: pd.DataFrame,
    spatial_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render Forecast Skill Decay (SS_clim, SS_pers, R2_anom, PR-AUC) across horizons h=1..4."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4), constrained_layout=True)

    horizons = sorted(summary_df["horizon"].unique())

    def _series(df: pd.DataFrame, model: str, col: str) -> list[float]:
        return [
            float(df.loc[(df["horizon"] == h) & (df["model"] == model), col].iloc[0])
            for h in horizons
        ]

    # Panel A: Forecast Skill Score vs Climatology & Persistence
    ax = axes[0]
    xgb_ss_clim = _series(summary_df, "XGBoost_MSE", "ss_climatology")
    xgb_ss_pers = _series(summary_df, "XGBoost_MSE", "ss_persistence")
    ridge_ss_clim = _series(summary_df, "Ridge", "ss_climatology")
    sp_ss_clim = _series(spatial_df, "XGBoost_MSE", "ss_climatology")

    ax.axhline(0.0, color="#333333", ls="--", lw=1.1, label="Zero Skill Baseline (SS = 0)")
    ax.plot(horizons, xgb_ss_clim, marker="o", lw=2.4, color="#d7191c", label="XGBoost SS vs Climatology (Temporal CV)")
    ax.plot(horizons, xgb_ss_pers, marker="s", lw=2.2, color="#2b83ba", label="XGBoost SS vs Persistence (Temporal CV)")
    ax.plot(horizons, ridge_ss_clim, marker="^", lw=1.8, ls="-.", color="#fdae61", label="Ridge SS vs Climatology (Temporal CV)")
    ax.plot(horizons, sp_ss_clim, marker="D", lw=1.8, ls=":", color="#1a9641", label="XGBoost SS vs Climatology (Spatio-Temporal Block CV)")

    for h, v1, v2 in zip(horizons, xgb_ss_clim, xgb_ss_pers):
        if v1 >= v2:
            ax.annotate(f"{v1:+.2f}", (h, v1), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#b01215", fontweight="bold")
            off_y = 8 if h == 1 else -14
            off_x = 18 if h == 1 else 0
            ax.annotate(f"{v2:+.2f}", (h, v2), textcoords="offset points", xytext=(off_x, off_y), ha="center", fontsize=8.5, color="#1f5c87")
        else:
            ax.annotate(f"{v1:+.2f}", (h, v1), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color="#b01215", fontweight="bold")
            ax.annotate(f"{v2:+.2f}", (h, v2), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#1f5c87")

    ax.set_xticks(horizons)
    ax.set_xticklabels([f"h = {h}" for h in horizons])
    ax.set_ylim(-0.32, 0.88)
    ax.set_xlabel("Forecast Lead Time (Months Ahead)")
    ax.set_ylabel("Forecast Skill Score (SS)")
    ax.set_title("(a) Forecast Skill Decay Across Lead Times")
    ax.grid(alpha=0.25, ls=":")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94)

    # Panel B: PR-AUC for Extreme Dry (<= P15) & Model Progression
    ax2 = axes[1]
    xgb_pr = _series(summary_df, "XGBoost_MSE", "pr_auc")
    ridge_pr = _series(summary_df, "Ridge", "pr_auc")
    ols_pr = _series(summary_df, "Simple_OLS", "pr_auc")
    surr_pr = _series(summary_df, "Surrogate_Entropy_DT", "pr_auc")
    pers_pr = _series(summary_df, "Persistence", "pr_auc")
    prev = float(summary_df.loc[(summary_df["horizon"] == 1) & (summary_df["model"] == "XGBoost_MSE"), "prevalence"].iloc[0])

    ax2.axhline(prev, color="#555555", ls="--", lw=1.1, label=f"No-Skill Prevalence ({prev:.2f})")
    ax2.plot(horizons, xgb_pr, marker="o", lw=2.4, color="#d7191c", label="XGBoost MSE (Residual-Calibrated)")
    ax2.plot(horizons, ridge_pr, marker="^", lw=1.9, color="#fdae61", label="Ridge Regression")
    ax2.plot(horizons, ols_pr, marker="v", lw=1.6, ls="--", color="#7570b3", label="Simple OLS (1 Feature)")
    ax2.plot(horizons, surr_pr, marker="s", lw=1.8, ls="-.", color="#1b9e77", label="Surrogate Entropy DT (depth=3)")
    ax2.plot(horizons, pers_pr, marker="x", lw=1.5, ls=":", color="#2b83ba", label="Persistence")

    for h, v in zip(horizons, xgb_pr):
        ax2.annotate(f"{v:.2f}", (h, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color="#b01215", fontweight="bold")

    ax2.set_xticks(horizons)
    ax2.set_xticklabels([f"h = {h}" for h in horizons])
    ax2.set_xlabel("Forecast Lead Time (Months Ahead)")
    ax2.set_ylabel("PR-AUC (Extreme Dry <= P15)")
    ax2.set_ylim(0.0, min(1.0, max(xgb_pr) + 0.14))
    ax2.set_title("(b) Extreme Drought Detection PR-AUC by Model & Horizon")
    ax2.grid(alpha=0.25, ls=":")
    ax2.legend(loc="best", frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle("Multi-Horizon Predictability & Forecast Skill Decay (Expanding Window OOF & Spatio-Temporal Block CV)")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_viirs_lift(
    lift_df: pd.DataFrame,
    class_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render external NASA VIIRS Capture@20%/Lift and hotspot concentration across 4 vulnerability classes."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), constrained_layout=True)

    # Panel A: Capture@20% and Lift@20% across horizons h=1..4 (explicitly separating Pooled vs Within-Month)
    ax = axes[0]
    sub_all = lift_df.loc[
        (lift_df["subset"] == "all_oof_years")
        & (lift_df["ranking_score"] == "pred_drought_index_zgrid")
    ].sort_values("horizon")
    sub_dry = lift_df.loc[
        (lift_df["subset"] == "dry_season_jun_oct")
        & (lift_df["ranking_score"] == "pred_drought_index_zgrid")
    ].sort_values("horizon")
    sub_wm = lift_df.loc[
        (lift_df["subset"] == "all_oof_years")
        & (lift_df["ranking_score"] == "pred_sm_anom_calendar")
    ].sort_values("horizon")
    sub_seas = lift_df.loc[
        (lift_df["subset"] == "all_oof_years")
        & (lift_df["ranking_score"] == "month_only_seasonality_baseline")
    ].sort_values("horizon")

    x = np.arange(len(sub_all))
    w = 0.27
    b1 = ax.bar(x - w, sub_all["pooled_capture"] * 100.0, width=w, color="#d7191c", alpha=0.88, label="Pooled Spatio-Temporal: All OOF (z_grid)")
    b2 = ax.bar(x, sub_dry["pooled_capture"] * 100.0, width=w, color="#fdae61", alpha=0.92, edgecolor="#8c510a", label="Pooled Spatio-Temporal: Dry Jun-Oct (z_grid)")
    b3 = ax.bar(x + w, sub_wm["within_month_capture"] * 100.0, width=w, color="#2b83ba", alpha=0.90, edgecolor="#1b4f72", label="Within-Month Spatial Only: All OOF (sm_anom)")
    if not sub_seas.empty:
        seas_cap = float(sub_seas["pooled_capture"].iloc[0]) * 100.0
        seas_lift = float(sub_seas["pooled_lift"].iloc[0])
        ax.axhline(
            seas_cap,
            color="#6a3d9a",
            ls=":",
            lw=1.6,
            label=f"Month-Only Seasonality Baseline ({seas_cap:.1f}%, Lift = {seas_lift:.2f}x)",
        )
    ax.axhline(20.0, color="#333333", ls="--", lw=1.2, label="Random Guessing Baseline (20%, Lift = 1.0x)")

    for bar, lift in zip(b1, sub_all["pooled_lift"]):
        h_val = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h_val + 1.4, f"{h_val:.1f}%\n({lift:.2f}x)", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#9e1114")
    for bar, lift in zip(b2, sub_dry["pooled_lift"]):
        h_val = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h_val + 1.4, f"{h_val:.1f}%\n({lift:.2f}x)", ha="center", va="bottom", fontsize=7.4, color="#7a4206")
    for bar, lift in zip(b3, sub_wm["within_month_lift"]):
        h_val = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h_val + 1.4, f"{h_val:.1f}%\n({lift:.2f}x)", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1b4f72")

    ax.set_xticks(x)
    ax.set_xticklabels([f"h = {int(h)}" for h in sub_all["horizon"]])
    ax.set_ylim(0, 146)
    ax.set_xlabel("Forecast Lead Time (Months Ahead)")
    ax.set_ylabel("VIIRS Hotspot Capture@20% (%)")
    ax.set_title("(a) Top-20% VIIRS Capture & Lift: Pooled vs Within-Month Spatial")
    ax.grid(axis="y", alpha=0.25, ls=":")
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95)

    # Panel B: Hotspot Share vs Area Share across 4 vulnerability classes (h=1 and h=3)
    ax2 = axes[1]
    order = ["Extreme", "High", "Moderate", "Low"]
    c_h1 = (
        class_df.loc[
            (class_df["horizon"] == 1)
            & (class_df["subset"] == "all_oof_years")
            & (class_df["class_basis"] == "physical_grid_percentile")
        ]
        .set_index("vulnerability_class")
        .reindex(order)
    )
    c_h3 = (
        class_df.loc[
            (class_df["horizon"] == 3)
            & (class_df["subset"] == "all_oof_years")
            & (class_df["class_basis"] == "physical_grid_percentile")
        ]
        .set_index("vulnerability_class")
        .reindex(order)
    )

    x2 = np.arange(len(order))
    w2 = 0.27
    bars_area = ax2.bar(x2 - w2, c_h1["area_share"] * 100.0, width=w2, color="#bdbdbd", edgecolor="#555555", label="Area Share (h=1, %)")
    bars_hs1 = ax2.bar(x2, c_h1["hotspot_share"] * 100.0, width=w2, color="#d7191c", label="VIIRS Hotspot Share (h=1, %)")
    bars_hs3 = ax2.bar(x2 + w2, c_h3["hotspot_share"] * 100.0, width=w2, color="#2b83ba", label="VIIRS Hotspot Share (h=3, %)")

    for bars in (bars_area, bars_hs1, bars_hs3):
        for bar in bars:
            hv = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, hv + 1.1, f"{hv:.1f}%", ha="center", va="bottom", fontsize=7.1)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Extreme\n(<= P10)", "High\n(P10-P20)", "Moderate\n(P20-P40)", "Low\n(> P40)"])
    ax2.set_ylim(0, max(c_h1["hotspot_share"].max(), c_h3["hotspot_share"].max(), c_h1["area_share"].max()) * 118)
    ax2.set_xlabel("Predicted Drought Vulnerability Class (Train Grid Percentiles)")
    ax2.set_ylabel("Share of Total (%)")
    ax2.set_title("(b) Independent VIIRS Hotspot Concentration by Risk Class")
    ax2.grid(axis="y", alpha=0.25, ls=":")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94)

    fig.suptitle("External Independent Validation Against NASA FIRMS VIIRS 375m Hotspots (Unseen During Training)")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_vulnerability_uncertainty_map(
    boundary_4326: gpd.GeoDataFrame,
    master_4326: gpd.GeoDataFrame,
    oof_df: pd.DataFrame,
    out_path: Path,
) -> str:
    """Render side-by-side vulnerability class + VIIRS overlay and Quantile Q90-Q10 width map (peak 2023)."""
    oof_2023_h1 = oof_df.loc[(oof_df["horizon"] == 1) & (oof_df["target_year"] == 2023)].copy()
    peak_ym = (
        oof_2023_h1.groupby("target_year_month")["target_viirs_hotspot_count"]
        .sum()
        .idxmax()
    )
    peak_df = oof_2023_h1.loc[oof_2023_h1["target_year_month"] == peak_ym].copy()
    peak_label = pd.Timestamp(peak_ym).strftime("%B %Y")

    geo_peak = master_4326[["grid_id", "geometry"]].merge(peak_df, on="grid_id", how="inner")

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.2), constrained_layout=True)

    # Panel A: 4-Class Vulnerability Map + VIIRS Hotspots Overlay
    ax = axes[0]
    boundary_4326.plot(ax=ax, facecolor="#f4f4f2", edgecolor="#444444", linewidth=0.9, zorder=1)
    class_palette = {
        "Low": "#2b83ba",
        "Moderate": "#abdda4",
        "High": "#fdae61",
        "Extreme": "#d7191c",
    }
    handles = []
    for cls_name in ("Extreme", "High", "Moderate", "Low"):
        sub = geo_peak.loc[geo_peak["vuln_class_raw"] == cls_name]
        if not sub.empty:
            sub.plot(ax=ax, facecolor=class_palette[cls_name], edgecolor="#444444", linewidth=0.14, zorder=2)
        handles.append(
            mpatches.Patch(
                facecolor=class_palette[cls_name],
                edgecolor="#444444",
                label=f"{cls_name} (n={len(sub)})",
            )
        )

    hs_grids = geo_peak.loc[geo_peak["target_viirs_hotspot_count"] >= 5]
    if not hs_grids.empty:
        sizes = np.clip(np.sqrt(hs_grids["target_viirs_hotspot_count"].to_numpy()) * 6.0, 12.0, 120.0)
        ax.scatter(
            hs_grids["centroid_lon"],
            hs_grids["centroid_lat"],
            s=sizes,
            facecolor="none",
            edgecolor="#111111",
            linewidth=0.85,
            alpha=0.85,
            zorder=3,
            label="VIIRS >= 5 Hotspots",
        )
        handles.append(
            plt.Line2D(
                [0], [0], marker="o", color="w", markerfacecolor="none",
                markeredgecolor="#111111", markersize=6.5, label="VIIRS >= 5 Hotspots",
            )
        )

    ax.set_title(f"(a) Predicted Drought Vulnerability (h=1, {peak_label})")
    ax.set_xlabel("Longitude (deg E)")
    ax.set_ylabel("Latitude (deg N)")
    ax.grid(alpha=0.25, ls=":")
    ax.legend(handles=handles, loc="upper left", frameon=True, facecolor="white", framealpha=0.92)
    _add_north_arrow_and_scalebar(ax)

    # Panel B: Quantile Prediction Uncertainty Width (Q90 - Q10)
    ax2 = axes[1]
    boundary_4326.plot(ax=ax2, facecolor="#f4f4f2", edgecolor="#444444", linewidth=0.9, zorder=1)
    vmax = float(np.percentile(geo_peak["interval_width_anom"].dropna(), 98))
    vmin = float(np.percentile(geo_peak["interval_width_anom"].dropna(), 2))
    geo_peak.plot(
        column="interval_width_anom",
        ax=ax2,
        cmap="magma_r",
        vmin=vmin,
        vmax=vmax,
        edgecolor="#444444",
        linewidth=0.14,
        legend=True,
        legend_kwds={"label": "Quantile Interval Width (Q90 - Q10, z-score)", "shrink": 0.78, "pad": 0.02},
        zorder=2,
    )
    ax2.set_title(f"(b) Predictive Uncertainty Width Q90-Q10 (h=1, {peak_label})")
    ax2.set_xlabel("Longitude (deg E)")
    ax2.set_ylabel("Latitude (deg N)")
    ax2.grid(alpha=0.25, ls=":")
    _add_north_arrow_and_scalebar(ax2)

    total_hs = int(peak_df["target_viirs_hotspot_count"].sum())
    fig.suptitle(
        f"Peak 2023 El Nino Forecast Map ({peak_label}, h=1 Lead, {total_hs:,} Independent VIIRS Hotspots)"
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return peak_label


def plot_fig5_shap_comparison(
    shap_df: pd.DataFrame,
    shap_group_payload: dict[str, object],
    out_path: Path,
) -> None:
    """Render side-by-side TreeSHAP feature & feature-group shift from h=1 to h=3."""
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.8), constrained_layout=True)

    # Panel A: Top 12 Individual Features by max(share_h1, share_h3)
    df_top = shap_df.copy()
    df_top["max_share"] = np.maximum(df_top["share_pct_h1"], df_top["share_pct_h3"])
    df_top = df_top.nlargest(12, "max_share").iloc[::-1]

    y = np.arange(len(df_top))
    h_bar = 0.36
    ax = axes[0]
    ax.barh(y + h_bar / 2, df_top["share_pct_h1"], height=h_bar, color="#2b83ba", label="Horizon h = 1 month")
    ax.barh(y - h_bar / 2, df_top["share_pct_h3"], height=h_bar, color="#d7191c", label="Horizon h = 3 months")
    for idx, (_, row) in enumerate(df_top.iterrows()):
        ax.text(row["share_pct_h1"] + 0.35, idx + h_bar / 2, f"{row['share_pct_h1']:.1f}%", va="center", fontsize=8, color="#1f5c87")
        ax.text(row["share_pct_h3"] + 0.35, idx - h_bar / 2, f"{row['share_pct_h3']:.1f}%", va="center", fontsize=8, color="#9e1114")

    ax.set_yticks(y)
    ax.set_yticklabels(df_top["feature"])
    ax.set_xlim(0, float(df_top["max_share"].max()) * 1.22)
    ax.set_xlabel("Relative Mean |SHAP| Share (%)")
    ax.set_title("(a) Top 12 Individual Predictors (h=1 vs h=3)")
    ax.grid(axis="x", alpha=0.25, ls=":")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: 6 Predictor Groups Shift
    grp_df = pd.DataFrame(shap_group_payload["groups"]).sort_values("share_pct_h1", ascending=True)
    y2 = np.arange(len(grp_df))
    ax2 = axes[1]
    ax2.barh(y2 + h_bar / 2, grp_df["share_pct_h1"], height=h_bar, color="#2b83ba", label="Horizon h = 1 month")
    ax2.barh(y2 - h_bar / 2, grp_df["share_pct_h3"], height=h_bar, color="#d7191c", label="Horizon h = 3 months")
    for idx, (_, row) in enumerate(grp_df.iterrows()):
        delta = row["delta_share_pct_h3_minus_h1"]
        ax2.text(
            max(row["share_pct_h1"], row["share_pct_h3"]) + 0.7,
            idx,
            f"{row['share_pct_h1']:.1f}% -> {row['share_pct_h3']:.1f}% ({delta:+.1f} pp)",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color="#333333",
        )

    ax2.set_yticks(y2)
    ax2.set_yticklabels(grp_df["feature_group"])
    ax2.set_xlim(0, float(max(grp_df["share_pct_h1"].max(), grp_df["share_pct_h3"].max())) * 1.48)
    ax2.set_xlabel("Group Mean |SHAP| Share (%)")
    ax2.set_title("(b) Shift Across 7 Hydro-Climatic Predictor Groups")
    ax2.grid(axis="x", alpha=0.25, ls=":")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle("TreeSHAP Attribution Shift from Short-Range (h=1) to Medium-Range (h=3) Forecasting (2023 El Nino)")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    boundary_4326 = gpd.read_file(RAW_DATA_DIR / "kalteng_boundary.gpkg").to_crs("EPSG:4326")
    master_4326 = gpd.read_file(PROCESSED_DATA_DIR / "master_grid.gpkg").to_crs("EPSG:4326")
    panel = pd.read_parquet(PROCESSED_DATA_DIR / "kalteng_panel.parquet")
    summary_df = pd.read_csv(METRICS_DIR / "summary_metrics.csv")
    spatial_df = pd.read_csv(METRICS_DIR / "spatial_block_metrics.csv")
    lift_df = pd.read_csv(METRICS_DIR / "viirs_lift_metrics.csv")
    class_df = pd.read_csv(METRICS_DIR / "viirs_class_distribution.csv")
    oof_df = pd.read_parquet(METRICS_DIR / "predictions_oof.parquet")
    oof_df["target_year_month"] = pd.to_datetime(oof_df["target_year_month"])
    shap_df = pd.read_csv(METRICS_DIR / "shap_comparison_h1_h3.csv")
    shap_group = json.loads((METRICS_DIR / "shap_group_comparison.json").read_text(encoding="utf-8"))

    print("[1/6] Rendering fig0_eda_seasonal_distributions.png (300 DPI)...")
    plot_fig0_eda_distributions(panel, FIGURES_DIR / "fig0_eda_seasonal_distributions.png")

    print("[2/6] Rendering fig1_master_grid_peat.png (300 DPI)...")
    plot_fig1_master_grid_peat(boundary_4326, master_4326, FIGURES_DIR / "fig1_master_grid_peat.png")

    print("[3/6] Rendering fig2_skill_decay_horizons.png (300 DPI)...")
    plot_fig2_skill_decay(summary_df, spatial_df, FIGURES_DIR / "fig2_skill_decay_horizons.png")

    print("[4/6] Rendering fig3_viirs_hotspot_lift.png (300 DPI)...")
    plot_fig3_viirs_lift(lift_df, class_df, FIGURES_DIR / "fig3_viirs_hotspot_lift.png")

    print("[5/6] Rendering fig4_vulnerability_uncertainty_map.png (300 DPI)...")
    peak_label = plot_fig4_vulnerability_uncertainty_map(
        boundary_4326, master_4326, oof_df, FIGURES_DIR / "fig4_vulnerability_uncertainty_map.png"
    )
    print(f"      Peak 2023 map month selected: {peak_label}")

    print("[6/6] Rendering fig5_shap_comparison_h1_h3.png (300 DPI)...")
    plot_fig5_shap_comparison(shap_df, shap_group, FIGURES_DIR / "fig5_shap_comparison_h1_h3.png")

    for p in sorted(FIGURES_DIR.glob("*.png")):
        size_kb = p.stat().st_size / 1024.0
        print(f"      Generated {p.name} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
