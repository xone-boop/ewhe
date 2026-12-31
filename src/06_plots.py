"""Phase 5: Render publication-ready 300 DPI Indonesian storytelling figures directly from outputs/metrics."""

from __future__ import annotations

import importlib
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

from src.config import (
    FIGURES_DIR,
    METRICS_DIR,
    PROCESSED_DATA_DIR,
    load_project_config,
)
from src.map_helpers import (
    MONTH_ID_SHORT,
    add_kalimantan_inset,
    add_key_landmarks,
    add_north_arrow_and_scalebar,
    assign_grid_districts,
    format_month_id,
    load_territorial_layers,
    overlay_districts,
)

features_mod = importlib.import_module("src.04_features")
blind2026_mod = importlib.import_module("src.07_blind_test_2026")

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.8,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.3,
        "figure.titlesize": 13.0,
        "figure.titleweight": "bold",
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

# Backwards-compatible alias used by experimental branch scripts
_add_north_arrow_and_scalebar = add_north_arrow_and_scalebar

INDONESIAN_FEATURE_LABELS: dict[str, str] = {
    "sm_anom_lag0": "Anomali Kelembapan Saat Ini (sm_anom_lag0)",
    "rain_anom_60d": "Anomali Curah Hujan 60 Hari (rain_anom_60d)",
    "dmi": "Indeks Dipole Samudra Hindia (dmi)",
    "month_cos": "Siklus Musiman Kosinus (month_cos)",
    "month_sin": "Siklus Musiman Sinus (month_sin)",
    "oni_lag2": "Indeks El Nino ONI Lag-2 (oni_lag2)",
    "oni_lag1": "Indeks El Nino ONI Lag-1 (oni_lag1)",
    "oni": "Indeks El Nino ONI Saat Ini (oni)",
    "sm_delta_1m": "Laju Perubahan Kelembapan 1 Bln (sm_delta_1m)",
    "dry_days_30d": "Jumlah Hari Kering 30 Hari (dry_days_30d)",
    "nb_sm_anom_lag0": "Anomali Kelembapan Tetangga (nb_sm_anom_lag0)",
    "nb_rain_30d": "Curah Hujan Tetangga 30 Hari (nb_rain_30d)",
    "vpd_kpa": "Defisit Tekanan Uap / VPD (vpd_kpa)",
    "vpd_60d": "Rata-Rata VPD 60 Hari (vpd_60d)",
    "dmi_lag1": "Indeks IOD DMI Lag-1 (dmi_lag1)",
    "dmi_lag2": "Indeks IOD DMI Lag-2 (dmi_lag2)",
    "inter_vpd_rain_ratio": "Rasio VPD terhadap Hujan (inter_vpd_rain)",
    "sm_lag0": "Kelembapan Tanah Mentah (sm_lag0)",
}

INDONESIAN_GROUP_LABELS: dict[str, str] = {
    "Local Hydrological Memory": "Memori Hidrologi Lokal",
    "Macro-Climate & Seasonality": "Iklim Makro (ONI/DMI) & Musim",
    "Water Supply (CHIRPS)": "Pasokan Curah Hujan (CHIRPS)",
    "Spatial Neighbor Context": "Konteks Tetangga Spasial",
    "Atmospheric Demand (ERA5-Land)": "Permintaan Penguapan (ERA5-Land)",
    "Physical Interactions": "Interaksi Fisik (VPD/Hujan & Gambut)",
    "Peatland Physical Properties": "Sifat Fisik Statis Gambut",
}


def plot_fig0_eda_distributions(panel: pd.DataFrame, out_path: Path) -> None:
    """Render 2x2 Indonesian EDA storytelling figure: seasonal cycle, 11-year timeline, bimodal SM, VPD."""
    df = panel.copy()
    df["year_month"] = pd.to_datetime(df["year_month"])
    dry_mask = df["month"].isin([6, 7, 8, 9, 10])
    dry = df.loc[dry_mask]
    wet = df.loc[~dry_mask]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0), constrained_layout=True)

    # Panel (a): 12-Month Hydro-Climatic & VIIRS Hotspot Seasonal Cycle
    ax = axes[0, 0]
    m_agg = (
        df.groupby("month", as_index=False)
        .agg(
            rain_60d=("rain_60d", "mean"),
            sm_rootzone=("sm_rootzone", "mean"),
            viirs_mean=("viirs_hotspot_count", "mean"),
        )
        .sort_values("month")
    )
    months = m_agg["month"].to_numpy()
    ax.axvspan(5.5, 10.5, color="#fee0d2", alpha=0.50, label="Musim Kemarau (Jun-Okt)")
    ax.bar(
        months,
        m_agg["rain_60d"],
        width=0.62,
        color="#6baed6",
        edgecolor="#2171b5",
        alpha=0.82,
        label="Rata-Rata Hujan 60 Hari (mm)",
    )
    ax.set_ylabel("Curah Hujan 60 Hari (mm)", color="#1f5c87")
    ax.tick_params(axis="y", labelcolor="#1f5c87")
    ax.set_xticks(months)
    ax.set_xticklabels([MONTH_ID_SHORT[int(m)] for m in months])
    ax.set_ylim(0, 780)
    ax.grid(axis="y", alpha=0.22, ls=":")

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.plot(
        months,
        m_agg["viirs_mean"],
        color="#cb181d",
        marker="o",
        lw=2.3,
        label="Kepadatan Hotspot VIIRS (/grid-bln)",
    )
    ax_r.set_ylabel("Rata-Rata Hotspot VIIRS per Grid-Bulan", color="#cb181d")
    ax_r.tick_params(axis="y", labelcolor="#cb181d")
    ax_r.set_ylim(0, float(m_agg["viirs_mean"].max()) * 1.28)
    ax.annotate(
        "Puncak kemarau Agu-Okt:\nhujan turun 38%,\nhotspot melonjak 30x",
        xy=(9, float(m_agg.loc[m_agg["month"] == 9, "rain_60d"].iloc[0])),
        xytext=(6.2, 625),
        fontsize=8.0,
        fontweight="bold",
        color="#8b0000",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5f5", edgecolor="#cb181d", alpha=0.92),
        arrowprops=dict(arrowstyle="-|>", color="#cb181d", lw=1.0),
    )
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.94)
    ax.set_title("(a) Siklus Kerentanan 12 Bulan: Hujan Turun & Hotspot Meledak (Jun-Okt)")

    # Panel (b): 11-Year Provincial Timeline (2015-2025) with Extreme Climate Events
    ax2 = axes[0, 1]
    ts = (
        df.groupby("year_month", as_index=False)
        .agg(
            sm_mean=("sm_rootzone", "mean"),
            viirs_sum=("viirs_hotspot_count", "sum"),
        )
        .sort_values("year_month")
    )
    ax2.plot(ts["year_month"], ts["sm_mean"], color="#1f78b4", lw=1.9, label="Kelembapan Akar SMAP L4 (m3/m3)")
    ax2.set_ylabel("Rata-Rata Kelembapan Akar (m3/m3)", color="#1f78b4")
    ax2.tick_params(axis="y", labelcolor="#1f78b4")
    ax2.set_ylim(0.35, 0.74)
    ax2.grid(alpha=0.22, ls=":")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.bar(
        ts["year_month"],
        ts["viirs_sum"] / 1000.0,
        width=26,
        color="#e31a1c",
        alpha=0.55,
        label="Total Hotspot VIIRS Bulanan (ribuan)",
    )
    ax2_r.set_ylabel("Total Hotspot VIIRS Bulanan (ribuan)", color="#b01215")
    ax2_r.tick_params(axis="y", labelcolor="#b01215")
    ax2_r.set_ylim(0, float(ts["viirs_sum"].max()) / 1000.0 * 1.24)

    events = [
        ("2015-10-01", 0.39, "El Nino 2015\n(172 rb)", (pd.Timestamp("2016-05-01"), 0.42)),
        ("2019-09-01", 0.45, "IOD+ 2019\n(77 rb)", (pd.Timestamp("2018-09-01"), 0.385)),
        ("2021-09-01", 0.61, "La Nina 2021-22\n(basah, <500)", (pd.Timestamp("2020-02-01"), 0.665)),
        ("2023-10-01", 0.46, "El Nino 2023\n(25 rb)", (pd.Timestamp("2024-02-01"), 0.40)),
    ]
    for dt_str, y_val, txt, (tx, ty) in events:
        ax2.annotate(
            txt,
            xy=(pd.Timestamp(dt_str), y_val),
            xytext=(tx, ty),
            fontsize=7.6,
            fontweight="bold",
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#888888", alpha=0.92),
            arrowprops=dict(arrowstyle="-|>", color="#555555", lw=0.85),
        )
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.94)
    ax2.set_title("(b) Linimasa 11 Tahun (2015-2025): Sinkronisasi Defisit Akar & Kebakaran")

    # Panel (c): Root-Zone Soil Moisture Seasonal Histogram with Bimodal Porosity Explanation
    ax3 = axes[1, 0]
    ax3.hist(
        wet["sm_rootzone"].dropna(),
        bins=36,
        range=(0.0, 0.95),
        density=True,
        alpha=0.55,
        color="#2b83ba",
        label=f"Musim Hujan Nov-Mei (median = {wet['sm_rootzone'].median():.2f})",
    )
    ax3.hist(
        dry["sm_rootzone"].dropna(),
        bins=36,
        range=(0.0, 0.95),
        density=True,
        alpha=0.55,
        color="#d7191c",
        label=f"Musim Kemarau Jun-Okt (median = {dry['sm_rootzone'].median():.2f})",
    )
    ax3.axvline(wet["sm_rootzone"].median(), color="#1f5c87", ls="--", lw=1.3)
    ax3.axvline(dry["sm_rootzone"].median(), color="#9e1114", ls="--", lw=1.3)
    ax3.annotate(
        "Puncak kiri (~0,17):\nporositas/kapasitas simpan\nlebih rendah pada sebagian grid",
        xy=(0.17, 2.8),
        xytext=(0.05, 8.8),
        fontsize=7.6,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fafafa", edgecolor="#777777", alpha=0.92),
        arrowprops=dict(arrowstyle="-|>", color="#555555", lw=0.85),
    )
    ax3.annotate(
        "Puncak kanan (~0,91):\ngambut jenuh air saat hujan\n(alasan normalisasi per grid!)",
        xy=(0.90, 12.2),
        xytext=(0.45, 11.2),
        fontsize=7.6,
        color="#1f5c87",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f0f7fc", edgecolor="#2b83ba", alpha=0.92),
        arrowprops=dict(arrowstyle="-|>", color="#1f5c87", lw=0.85),
    )
    ax3.set_xlabel("Kelembapan Tanah Zona Akar SMAP L4 (m3/m3)")
    ax3.set_ylabel("Kepadatan Probabilitas")
    ax3.grid(alpha=0.22, ls=":")
    ax3.legend(loc="center left", bbox_to_anchor=(0.01, 0.38), fontsize=7.8, frameon=True, facecolor="white", framealpha=0.93)
    ax3.set_title("(c) Distribusi Bimodal Kelembapan Akar: Alasan Perlu Anomali Per Grid")

    # Panel (d): Atmospheric Evaporative Demand (VPD) with Fire-Weather Threshold Callout
    ax4 = axes[1, 1]
    ax4.hist(
        wet["vpd_kpa"].dropna(),
        bins=36,
        range=(0.15, 1.85),
        density=True,
        alpha=0.55,
        color="#2b83ba",
        label=f"Musim Hujan Nov-Mei (median = {wet['vpd_kpa'].median():.2f} kPa)",
    )
    ax4.hist(
        dry["vpd_kpa"].dropna(),
        bins=36,
        range=(0.15, 1.85),
        density=True,
        alpha=0.55,
        color="#d7191c",
        label=f"Musim Kemarau Jun-Okt (median = {dry['vpd_kpa'].median():.2f} kPa)",
    )
    ax4.axvline(0.644, color="#7f0000", ls=":", lw=1.7, label="Ambang Pohon Keputusan (VPD > 0,64 kPa)")
    ax4.axvspan(0.644, 1.85, color="#fee0d2", alpha=0.25)
    ax4.annotate(
        "Ekor kanan VPD > 0,64 kPa:\nudara sangat kering menarik air\ndari gambut saat El Nino / IOD+",
        xy=(1.05, 0.65),
        xytext=(0.90, 2.55),
        fontsize=7.8,
        fontweight="bold",
        color="#8b0000",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fff5f5", edgecolor="#cb181d", alpha=0.92),
        arrowprops=dict(arrowstyle="-|>", color="#8b0000", lw=0.9),
    )
    ax4.set_xlabel("Defisit Tekanan Uap Atmosfer / VPD ERA5-Land (kPa)")
    ax4.set_ylabel("Kepadatan Probabilitas")
    ax4.grid(alpha=0.22, ls=":")
    ax4.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.94)
    ax4.set_title("(d) Permintaan Penguapan Atmosfer (VPD) & Zona Cuaca Api Kering")

    fig.suptitle("Dinamika Hidro-Klimatologi & Siklus Kerentanan Gambut Kalimantan Tengah (2015-2025)")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig1_master_grid_peat(
    layers: dict[str, gpd.GeoDataFrame],
    master_4326: gpd.GeoDataFrame,
    grid_dist_df: pd.DataFrame,
    isolated_grids: list[str],
    out_path: Path,
) -> None:
    """Render 3-panel Indonesian territorial selection map: 14 kabupaten, excluded mineral north, 5 CV blocks, district bars."""
    boundary_4326 = layers["boundary"]
    districts_4326 = layers["districts"]
    kalimantan_4326 = layers["kalimantan"]
    land_grid_4326 = layers.get("land_grid")

    master_m = master_4326.merge(grid_dist_df, on="grid_id", how="left")

    fig = plt.figure(figsize=(14.6, 10.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.38, 0.78])

    # Panel (a): Territorial Selection Map (1,151 excluded mineral north vs 704 selected peat south)
    ax = fig.add_subplot(gs[0, 0])
    boundary_4326.plot(ax=ax, facecolor="#f7f7f5", edgecolor="#222222", linewidth=1.0, zorder=1)
    if land_grid_4326 is not None:
        excluded = land_grid_4326.loc[~land_grid_4326["grid_id"].isin(master_4326["grid_id"])]
        excluded.plot(
            ax=ax,
            facecolor="#e3e2dc",
            edgecolor="#ffffff",
            linewidth=0.14,
            alpha=0.88,
            zorder=2,
        )
    master_4326.plot(
        column="peat_fraction",
        ax=ax,
        cmap="YlGn",
        vmin=0.20,
        vmax=1.00,
        edgecolor="#444444",
        linewidth=0.12,
        legend=True,
        legend_kwds={"label": "Proporsi Luas Gambut (GPM 2.0, >= 0,20)", "shrink": 0.76, "pad": 0.02},
        zorder=3,
    )
    if isolated_grids:
        iso_sub = master_4326.loc[master_4326["grid_id"].isin(isolated_grids)]
        ax.scatter(
            iso_sub["centroid_lon"],
            iso_sub["centroid_lat"],
            marker="D",
            s=28,
            facecolor="#e7298a",
            edgecolor="#111111",
            linewidth=0.6,
            zorder=7,
        )
    overlay_districts(ax, districts_4326, label_mode="full", fontsize=6.4, zorder=4)
    add_key_landmarks(ax, fontsize=6.5, zorder=7)
    add_kalimantan_inset(ax, kalimantan_4326, boundary_4326, bounds=(0.02, 0.62, 0.29, 0.34))
    add_north_arrow_and_scalebar(ax, north_pos=(0.94, 0.92), scale_pos=(0.04, 0.04))

    ax.text(
        0.02,
        0.57,
        "Seleksi Teritorial:\n- 1.855 grid daratan (>=70% darat)\n- 1.151 grid mineral utara disaring\n- 704 grid gambut lolos (~50.057 km2)\n- Diamond ungu: 4 grid terisolasi",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.7,
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#666666", alpha=0.93),
        zorder=9,
    )
    ax.set_xlim(110.55, 116.05)
    ax.set_ylim(-3.65, 0.95)
    ax.set_title("(a) Seleksi Wilayah Gambut 9 km (EPSG:6933) & 14 Kabupaten/Kota")
    ax.set_xlabel("Bujur Timur (deg E)")
    ax.set_ylabel("Lintang (deg N)")
    ax.grid(alpha=0.22, ls=":")

    # Panel (b): 5 Compact Spatio-Temporal Block CV Partitions with District Names
    ax2 = fig.add_subplot(gs[0, 1])
    boundary_4326.plot(ax=ax2, facecolor="#f7f7f5", edgecolor="#222222", linewidth=1.0, zorder=1)
    if land_grid_4326 is not None:
        excluded.plot(ax=ax2, facecolor="#ebebea", edgecolor="#ffffff", linewidth=0.12, alpha=0.80, zorder=2)

    block_colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]
    block_desc = {
        0: "Blok 0: Kobar-Seruyan Brt-Skm (124)",
        1: "Blok 1: Kotim-Seruyan Tmr (133)",
        2: "Blok 2: Katingan-P. Raya (137)",
        3: "Blok 3: Pulang Pisau-Kapuas Slt (161)",
        4: "Blok 4: Kapuas Tgh-Barsel-Bartim (149)",
    }
    handles = []
    for blk_id in sorted(master_4326["spatial_block_id"].unique()):
        sub = master_4326.loc[master_4326["spatial_block_id"] == blk_id]
        color = block_colors[int(blk_id) % len(block_colors)]
        sub.plot(ax=ax2, facecolor=color, edgecolor="#333333", linewidth=0.15, alpha=0.88, zorder=3)
        handles.append(
            mpatches.Patch(
                facecolor=color,
                edgecolor="#333333",
                label=block_desc.get(int(blk_id), f"Blok {int(blk_id)} (n={len(sub)})"),
            )
        )
    handles.append(
        mpatches.Patch(facecolor="#ebebea", edgecolor="#999999", label="Area mineral utara (disaring keluar)")
    )
    overlay_districts(ax2, districts_4326, label_mode="peat_focus", fontsize=6.6, zorder=4)
    add_north_arrow_and_scalebar(ax2, north_pos=(0.94, 0.92), scale_pos=(0.04, 0.04))
    ax2.set_xlim(110.55, 116.05)
    ax2.set_ylim(-3.65, 0.95)
    ax2.set_title("(b) Pembagian 5 Blok Spatio-Temporal CV (Tanpa Fitur Koordinat)")
    ax2.set_xlabel("Bujur Timur (deg E)")
    ax2.set_ylabel("Lintang (deg N)")
    ax2.grid(alpha=0.22, ls=":")
    ax2.legend(handles=handles, loc="upper left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.94)

    # Panel (c): Territorial Peatland Distribution & Mean Thickness across All 14 Kabupaten
    ax3 = fig.add_subplot(gs[1, :])
    master_m["peat_area_km2"] = master_m["cell_area_km2"] * master_m["peat_fraction"]
    dist_stats = (
        master_m.groupby("district_name", as_index=False)
        .agg(
            n_grids=("grid_id", "count"),
            peat_area_km2=("peat_area_km2", "sum"),
            mean_thick_cm=("peat_thickness_cm", "mean"),
        )
        .sort_values("peat_area_km2", ascending=False)
        .reset_index(drop=True)
    )
    x = np.arange(len(dist_stats))
    norm = mcolors.Normalize(vmin=220.0, vmax=345.0)
    cmap_t = plt.get_cmap("YlOrBr")
    bar_colors = [cmap_t(norm(v)) for v in dist_stats["mean_thick_cm"]]

    bars = ax3.bar(x, dist_stats["peat_area_km2"], color=bar_colors, edgecolor="#333333", linewidth=0.65, width=0.68)
    ax3.axvline(9.5, color="#b01215", ls="--", lw=1.4)
    ax3.text(4.5, float(dist_stats["peat_area_km2"].max()) * 1.07, "10 Kabupaten Gambut Inti (682 grid = 96,9% sampel studi)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1b5e20")
    ax3.text(11.5, float(dist_stats["peat_area_km2"].max()) * 0.56, "4 Kabupaten Utara\nDominan Tanah Mineral\n(22 grid = 3,1% sampel)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#8b0000", bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5f5", edgecolor="#cb181d", alpha=0.92))

    for bar, (_, row) in zip(bars, dist_stats.iterrows()):
        hv = bar.get_height()
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            hv + 180,
            f"{int(row['n_grids'])} grid\n({row['mean_thick_cm']:.0f} cm)",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="#222222",
        )

    sm = plt.cm.ScalarMappable(cmap=cmap_t, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax3, orientation="vertical", pad=0.015, shrink=0.92)
    cbar.set_label("Rata-Rata Ketebalan\nGambut (cm)", fontsize=8.4)

    ax3.set_xticks(x)
    ax3.set_xticklabels(
        [n.replace("Kotawaringin ", "Kotawaringin\n").replace("Barito ", "Barito\n").replace("Palangka ", "Palangka\n").replace("Pulang ", "Pulang\n").replace("Gunung ", "Gunung\n").replace("Murung ", "Murung\n") for n in dist_stats["district_name"]],
        fontsize=8.0,
    )
    ax3.set_ylim(0, float(dist_stats["peat_area_km2"].max()) * 1.24)
    ax3.set_ylabel("Estimasi Luas Gambut Terpilih (km2)")
    ax3.set_title("(c) Alokasi Teritorial 704 Grid Gambut & Rata-Rata Ketebalan (PEATGRIDS) pada 14 Kabupaten/Kota")
    ax3.grid(axis="y", alpha=0.22, ls=":")

    fig.suptitle("Seleksi Teritorial Lahan Gambut Kalimantan Tengah (1.855 Grid Daratan -> 704 Grid Gambut) & Pembagian 5 Blok CV")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_skill_decay(
    summary_df: pd.DataFrame,
    spatial_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render Indonesian Forecast Skill Decay (incl. XGBoost Q50 & trust zones) and fair PR-AUC across h=1..4."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.8), constrained_layout=True)
    horizons = sorted(summary_df["horizon"].unique())

    def _series(df: pd.DataFrame, model: str, col: str) -> list[float]:
        return [
            float(df.loc[(df["horizon"] == h) & (df["model"] == model), col].iloc[0])
            for h in horizons
        ]

    # Panel (a): Forecast Skill Score with Operational Trust Zones & XGBoost Q50
    ax = axes[0]
    ax.axvspan(0.75, 2.35, color="#e5f5e0", alpha=0.42)
    ax.axvspan(2.35, 3.45, color="#fff7bc", alpha=0.42)
    ax.axvspan(3.45, 4.25, color="#f0f0f0", alpha=0.55)
    ax.text(1.55, 0.82, "Skill Tinggi\n(1-2 Bln)", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#1b5e20")
    ax.text(2.90, 0.82, "Waspada\nModerat", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#8c510a")
    ax.text(3.85, 0.82, "Batas\nKlimatologi", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#555555")

    xgb_ss_clim = _series(summary_df, "XGBoost_MSE", "ss_climatology")
    q50_ss_clim = _series(summary_df, "XGBoost_Q50", "ss_climatology")
    xgb_ss_pers = _series(summary_df, "XGBoost_MSE", "ss_persistence")
    ridge_ss_clim = _series(summary_df, "Ridge", "ss_climatology")
    sp_ss_clim = _series(spatial_df, "XGBoost_MSE", "ss_climatology")

    ax.axhline(0.0, color="#222222", ls="--", lw=1.2, label="Garis Nol Skill (Klimatologi = 0)")
    ax.plot(horizons, xgb_ss_clim, marker="o", lw=2.4, color="#d7191c", label="XGBoost MSE vs Klimatologi (Temporal CV)")
    ax.plot(horizons, q50_ss_clim, marker="P", lw=2.0, ls="--", color="#7570b3", label="XGBoost Q50/Median vs Klimatologi (Unggul h=3)")
    ax.plot(horizons, sp_ss_clim, marker="D", lw=1.8, ls=":", color="#1a9641", label="XGBoost MSE (Spatio-Temporal Block CV)")
    ax.plot(horizons, xgb_ss_pers, marker="s", lw=2.0, color="#2b83ba", label="XGBoost MSE vs Persistensi (Temporal CV)")
    ax.plot(horizons, ridge_ss_clim, marker="^", lw=1.8, ls="-.", color="#fdae61", label="Regresi Ridge vs Klimatologi (Gagal h>=3)")

    for h, v_mse, v_q50 in zip(horizons, xgb_ss_clim, q50_ss_clim):
        if h == 3:
            ax.annotate(f"Q50 {v_q50:+.2f}", (h, v_q50), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.0, color="#542788", fontweight="bold")
            ax.annotate(f"MSE {v_mse:+.2f}", (h, v_mse), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.0, color="#b01215", fontweight="bold")
        else:
            ax.annotate(f"{v_mse:+.2f}", (h, v_mse), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.2, color="#b01215", fontweight="bold")

    ax.set_xticks(horizons)
    ax.set_xticklabels([f"h = {h} bln" for h in horizons])
    ax.set_xlim(0.75, 4.25)
    ax.set_ylim(-0.26, 0.88)
    ax.set_xlabel("Horizon Prediksi ke Depan (Bulan)")
    ax.set_ylabel("Forecast Skill Score (SS; > 0 Melampaui Baseline)")
    ax.set_title("(a) Peluruhan Skill Prediksi & Konsistensi Spatio-Temporal Block CV")
    ax.grid(alpha=0.22, ls=":")
    ax.legend(loc="lower left", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.95)

    # Panel (b): Fair Residual-Calibrated PR-AUC
    ax2 = axes[1]
    xgb_pr = _series(summary_df, "XGBoost_MSE", "pr_auc")
    q50_pr = _series(summary_df, "XGBoost_Q50", "pr_auc")
    ridge_pr = _series(summary_df, "Ridge", "pr_auc")
    ols_pr = _series(summary_df, "Simple_OLS", "pr_auc")
    surr_pr = _series(summary_df, "Surrogate_Entropy_DT", "pr_auc")
    pers_pr = _series(summary_df, "Persistence", "pr_auc")
    prev = float(summary_df.loc[(summary_df["horizon"] == 1) & (summary_df["model"] == "XGBoost_MSE"), "prevalence"].iloc[0])

    ax2.axhline(prev, color="#444444", ls="--", lw=1.1, label=f"Baseline Tanpa Skill / Prevalensi ({prev:.2f})")
    ax2.plot(horizons, xgb_pr, marker="o", lw=2.4, color="#d7191c", label="XGBoost MSE (Prob. Residual-Terkalibrasi)")
    ax2.plot(horizons, q50_pr, marker="P", lw=1.9, ls="--", color="#7570b3", label="XGBoost Q50/Kuantil")
    ax2.plot(horizons, ridge_pr, marker="^", lw=1.8, color="#fdae61", label="Regresi Ridge (Residual-Terkalibrasi)")
    ax2.plot(horizons, ols_pr, marker="v", lw=1.5, ls="--", color="#8c6bb1", label="Simple OLS (1 Fitur)")
    ax2.plot(horizons, surr_pr, marker="s", lw=1.8, ls="-.", color="#1b9e77", label="Pohon Keputusan Entropy (depth=3)")
    ax2.plot(horizons, pers_pr, marker="x", lw=1.5, ls=":", color="#2b83ba", label="Persistensi")

    for h, v in zip(horizons, xgb_pr):
        off_y = 8 if h != 3 else -14
        ax2.annotate(f"{v:.2f}", (h, v), textcoords="offset points", xytext=(0, off_y), ha="center", fontsize=8.2, color="#b01215", fontweight="bold")

    ax2.set_xticks(horizons)
    ax2.set_xticklabels([f"h = {h} bln" for h in horizons])
    ax2.set_xlabel("Horizon Prediksi ke Depan (Bulan)")
    ax2.set_ylabel("PR-AUC Deteksi Kering Ekstrem (<= P15)")
    ax2.set_ylim(0.0, 1.02)
    ax2.set_title("(b) Akurasi Deteksi Kering Ekstrem (<= P15) dengan Penilaian Setara")
    ax2.grid(alpha=0.22, ls=":")
    ax2.legend(loc="lower left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.95)

    fig.suptitle("Peluruhan Keterprediksian Multi-Horizon (h = 1..4 Bulan) pada Expanding Window & Spatio-Temporal Block CV")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_viirs_lift(
    lift_df: pd.DataFrame,
    class_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render Indonesian external NASA VIIRS Capture@20%/Lift & hotspot density per vulnerability class."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.8), constrained_layout=True)

    # Panel (a): Capture@20% & Lift (Pooled vs Seasonality-Only vs Within-Month Spatial)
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
    b1 = ax.bar(x - w, sub_all["pooled_capture"] * 100.0, width=w, color="#d7191c", alpha=0.88, label="Pooled Lintas Bulan/Tahun: Semua OOF (z_grid)")
    b2 = ax.bar(x, sub_dry["pooled_capture"] * 100.0, width=w, color="#fdae61", alpha=0.92, edgecolor="#8c510a", label="Pooled Lintas Bulan: Khusus Kemarau Jun-Okt")
    b3 = ax.bar(x + w, sub_wm["within_month_capture"] * 100.0, width=w, color="#2b83ba", alpha=0.90, edgecolor="#1b4f72", label="Spasial Murni Dalam Bulan Sama (Within-Month)")

    if not sub_seas.empty:
        seas_cap = float(sub_seas["pooled_capture"].iloc[0]) * 100.0
        seas_lift = float(sub_seas["pooled_lift"].iloc[0])
        ax.axhline(
            seas_cap,
            color="#6a3d9a",
            ls=":",
            lw=1.7,
            label=f"Baseline Kalender Musim Saja ({seas_cap:.1f}%, Lift {seas_lift:.2f}x)",
        )
    ax.axhline(20.0, color="#333333", ls="--", lw=1.2, label="Baseline Tebakan Acak (20%, Lift 1,0x)")

    for bar, lift in zip(b1, sub_all["pooled_lift"]):
        h_val = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h_val + 1.5, f"{h_val:.1f}%\n({lift:.2f}x)", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#9e1114")
    for bar, lift in zip(b2, sub_dry["pooled_lift"]):
        h_val = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h_val + 1.5, f"{h_val:.1f}%\n({lift:.2f}x)", ha="center", va="bottom", fontsize=7.2, color="#7a4206")
    for bar, lift in zip(b3, sub_wm["within_month_lift"]):
        h_val = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h_val + 1.5, f"{h_val:.1f}%\n({lift:.2f}x)", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#1b4f72")

    ax.set_xticks(x)
    ax.set_xticklabels([f"h = {int(h)} bln" for h in sub_all["horizon"]])
    ax.set_ylim(0, 148)
    ax.set_xlabel("Horizon Prediksi ke Depan (Bulan)")
    ax.set_ylabel("Persentase Hotspot VIIRS Tertangkap @20% (%)")
    ax.set_title("(a) Penangkapan Hotspot VIIRS: Pooled vs Musiman Saja vs Within-Month")
    ax.grid(axis="y", alpha=0.22, ls=":")
    ax.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.95)

    # Panel (b): Hotspot Share + Real Hotspot Density per Grid-Month across 4 Classes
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
    bars_area = ax2.bar(x2 - w2, c_h1["area_share"] * 100.0, width=w2, color="#bdbdbd", edgecolor="#555555", label="Porsi Luas Grid-Bulan (h=1, %)")
    bars_hs1 = ax2.bar(x2, c_h1["hotspot_share"] * 100.0, width=w2, color="#d7191c", label="Porsi Hotspot VIIRS (h=1, %)")
    bars_hs3 = ax2.bar(x2 + w2, c_h3["hotspot_share"] * 100.0, width=w2, color="#2b83ba", label="Porsi Hotspot VIIRS (h=3, %)")

    for bars in (bars_area, bars_hs1, bars_hs3):
        for bar in bars:
            hv = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, hv + 1.1, f"{hv:.1f}%", ha="center", va="bottom", fontsize=7.1)

    ext_dens = float(c_h1.loc["Extreme", "hotspots_per_grid_month"])
    low_dens = float(c_h1.loc["Low", "hotspots_per_grid_month"])
    ratio = ext_dens / max(low_dens, 1e-6)
    ax2.annotate(
        f"Makna Operasional (h=1):\nKelas Ekstrem (12,1% area)\nberisi {ext_dens:.1f} hotspot/grid-bln\nvs Rendah {low_dens:.2f} ({ratio:.0f}x lebih padat!)",
        xy=(0.0, float(c_h1.loc["Extreme", "hotspot_share"]) * 100.0),
        xytext=(1.15, 76.0),
        fontsize=7.8,
        fontweight="bold",
        color="#8b0000",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#fff5f5", edgecolor="#d7191c", alpha=0.94),
        arrowprops=dict(arrowstyle="-|>", color="#d7191c", lw=1.0),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([
        f"Ekstrem\n(<= P10)\n{c_h1.loc['Extreme', 'hotspots_per_grid_month']:.1f}/grid-bln",
        f"Tinggi\n(P10-P20)\n{c_h1.loc['High', 'hotspots_per_grid_month']:.1f}/grid-bln",
        f"Sedang\n(P20-P40)\n{c_h1.loc['Moderate', 'hotspots_per_grid_month']:.2f}/grid-bln",
        f"Rendah\n(> P40)\n{c_h1.loc['Low', 'hotspots_per_grid_month']:.2f}/grid-bln",
    ], fontsize=8.0)
    ax2.set_ylim(0, 108)
    ax2.set_xlabel("Kelas Kerawanan Kekeringan Prediksi (Persentil Historis Grid)")
    ax2.set_ylabel("Proporsi dari Total (%)")
    ax2.set_title("(b) Konsentrasi & Kepadatan Nyata Hotspot VIIRS per Kelas Kerawanan")
    ax2.grid(axis="y", alpha=0.22, ls=":")
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95)

    fig.suptitle("Validasi Eksternal Independen terhadap 103.706 Titik Panas NASA FIRMS VIIRS 375m (Tidak Pernah Masuk Pelatihan)")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_vulnerability_uncertainty_map(
    layers: dict[str, gpd.GeoDataFrame],
    master_4326: gpd.GeoDataFrame,
    grid_dist_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    out_path: Path,
) -> str:
    """Render 2-row Indonesian storytelling map: 4-month 2023 drought evolution + Oct uncertainty & district bars."""
    boundary_4326 = layers["boundary"]
    districts_4326 = layers["districts"]

    oof_2023_h1 = oof_df.loc[(oof_df["horizon"] == 1) & (oof_df["target_year"] == 2023)].copy()
    oof_2023_h1 = oof_2023_h1.merge(grid_dist_df, on="grid_id", how="left")

    evo_months = [pd.Timestamp(f"2023-{m:02d}-01") for m in (7, 8, 9, 10)]
    peak_ym = pd.Timestamp("2023-10-01")
    peak_df = oof_2023_h1.loc[oof_2023_h1["target_year_month"] == peak_ym].copy()
    peak_label = format_month_id(peak_ym, full=True)

    fig = plt.figure(figsize=(15.4, 9.8), constrained_layout=True)
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.08, 1.05], hspace=0.14)
    gs_top = gs_outer[0].subgridspec(1, 4, wspace=0.06)
    gs_bot = gs_outer[1].subgridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.14)

    # Top row: 4-month continuous SM anomaly propagation (Jul -> Agu -> Sep -> Okt 2023) + VIIRS overlay
    cmap_anom = plt.get_cmap("RdYlBu")
    norm_anom = mcolors.TwoSlopeNorm(vmin=-2.2, vcenter=0.0, vmax=0.8)
    panel_tags = ["(a)", "(b)", "(c)", "(d)"]

    for idx, ym in enumerate(evo_months):
        ax = fig.add_subplot(gs_top[0, idx])
        sub_m = oof_2023_h1.loc[oof_2023_h1["target_year_month"] == ym].copy()
        geo_m = master_4326[["grid_id", "geometry"]].merge(sub_m, on="grid_id", how="inner")

        boundary_4326.plot(ax=ax, facecolor="#f5f5f2", edgecolor="#333333", linewidth=0.8, zorder=1)
        geo_m.plot(
            column="pred_xgb_mse",
            ax=ax,
            cmap=cmap_anom,
            norm=norm_anom,
            edgecolor="#444444",
            linewidth=0.10,
            zorder=2,
        )
        overlay_districts(ax, districts_4326, label_mode="peat_compact", border_lw=0.45, fontsize=5.6, zorder=4)

        hs_sub = geo_m.loc[geo_m["target_viirs_hotspot_count"] >= 5]
        if not hs_sub.empty:
            sizes = np.clip(np.sqrt(hs_sub["target_viirs_hotspot_count"].to_numpy()) * 4.5, 8.0, 75.0)
            ax.scatter(
                hs_sub["centroid_lon"],
                hs_sub["centroid_lat"],
                s=sizes,
                facecolor="none",
                edgecolor="#111111",
                linewidth=0.75,
                alpha=0.85,
                zorder=6,
            )

        n_hs = int(sub_m["target_viirs_hotspot_count"].sum())
        pct_ext = float((sub_m["vuln_class_raw"] == "Extreme").mean() * 100.0)
        mean_anom = float(sub_m["pred_xgb_mse"].mean())
        ax.text(
            0.03,
            0.96,
            f"Pred Anom: {mean_anom:+.2f}\n<=P10 Fisik: {pct_ext:.0f}%\nVIIRS: {n_hs:,}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.1,
            fontweight="bold",
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#666666", alpha=0.93),
            zorder=8,
        )
        ax.set_xlim(110.60, 116.00)
        ax.set_ylim(-3.60, 0.90)
        ax.set_title(f"{panel_tags[idx]} {format_month_id(ym, full=True)} (h=1)", fontsize=10.2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        if idx == 0:
            add_north_arrow_and_scalebar(ax, north_pos=(0.91, 0.90), scale_pos=(0.05, 0.05), compact=True)

    sm_top = plt.cm.ScalarMappable(cmap=cmap_anom, norm=norm_anom)
    sm_top.set_array([])
    cbar_top = fig.colorbar(sm_top, ax=[fig.axes[i] for i in range(4)], orientation="horizontal", fraction=0.045, pad=0.03, aspect=42)
    cbar_top.set_label("Prediksi Anomali Kelembapan Akar h=1 (z-score bulanan | Lingkaran Hitam = >= 5 Hotspot VIIRS Aktual)", fontsize=8.8)

    # Bottom-left (e): Uncertainty Width Q90-Q10 with 14 kabupaten borders & names
    ax_u = fig.add_subplot(gs_bot[0, 0])
    geo_peak = master_4326[["grid_id", "geometry"]].merge(peak_df, on="grid_id", how="inner")
    boundary_4326.plot(ax=ax_u, facecolor="#f5f5f2", edgecolor="#222222", linewidth=0.9, zorder=1)
    vmax = float(np.percentile(geo_peak["interval_width_anom"].dropna(), 98))
    vmin = float(np.percentile(geo_peak["interval_width_anom"].dropna(), 2))
    geo_peak.plot(
        column="interval_width_anom",
        ax=ax_u,
        cmap="magma_r",
        vmin=vmin,
        vmax=vmax,
        edgecolor="#444444",
        linewidth=0.12,
        legend=True,
        legend_kwds={"label": "Lebar Ketidakpastian Q90 - Q10 (z-score)", "shrink": 0.80, "pad": 0.02},
        zorder=2,
    )
    overlay_districts(ax_u, districts_4326, label_mode="full", border_lw=0.55, fontsize=6.4, zorder=4)
    add_north_arrow_and_scalebar(ax_u, north_pos=(0.94, 0.92), scale_pos=(0.04, 0.04))
    ax_u.annotate(
        "Ketidakpastian tertinggi (>0,85):\nzona transisi tepi utara gambut\n(Katingan-P. Raya-Kapuas-Barsel)",
        xy=(113.85, -1.75),
        xytext=(110.82, 0.12),
        fontsize=7.4,
        fontweight="bold",
        color="#3b0f70",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#faf5ff", edgecolor="#7570b3", alpha=0.94),
        arrowprops=dict(arrowstyle="-|>", color="#3b0f70", lw=1.0),
        zorder=9,
    )
    ax_u.set_xlim(110.55, 116.05)
    ax_u.set_ylim(-3.62, 0.98)
    ax_u.set_xlabel("Bujur Timur (deg E)")
    ax_u.set_ylabel("Lintang (deg N)")
    ax_u.set_title(f"(e) Peta Ketidakpastian Prediksi Q90-Q10 ({peak_label}) Berbatas Kabupaten")
    ax_u.grid(alpha=0.22, ls=":")

    # Bottom-right (f): Top 10 Peat Kabupaten Vulnerability & VIIRS Hotspots in Peak Oct 2023
    ax_d = fig.add_subplot(gs_bot[0, 1])
    dist_oct = (
        peak_df.groupby("district_name", as_index=False)
        .agg(
            n_grids=("grid_id", "count"),
            actual_anom=("target_sm_anom", "mean"),
            pred_anom=("pred_xgb_mse", "mean"),
            viirs_sum=("target_viirs_hotspot_count", "sum"),
        )
    )
    top10 = dist_oct.nlargest(10, "n_grids").sort_values("viirs_sum", ascending=True).reset_index(drop=True)
    y = np.arange(len(top10))
    colors_d = plt.get_cmap("YlOrRd")(np.clip((-top10["pred_anom"].to_numpy() - 0.6) / 1.2, 0.2, 0.95))
    bars_d = ax_d.barh(y, top10["viirs_sum"], color=colors_d, edgecolor="#333333", linewidth=0.6, height=0.66)
    for idx, (bar, (_, row)) in enumerate(zip(bars_d, top10.iterrows())):
        wv = bar.get_width()
        ax_d.text(
            wv + 55,
            idx,
            f"{int(row['viirs_sum']):,} hotspot | Pred {row['pred_anom']:+.2f} (Akt {row['actual_anom']:+.2f})",
            va="center",
            fontsize=7.6,
            color="#222222",
            fontweight="bold" if row["viirs_sum"] >= 1500 else "normal",
        )
    ax_d.set_yticks(y)
    ax_d.set_yticklabels([f"{r['district_name']} ({int(r['n_grids'])})" for _, r in top10.iterrows()], fontsize=8.3)
    ax_d.set_xlim(0, float(top10["viirs_sum"].max()) * 1.62)
    ax_d.set_xlabel("Jumlah Titik Panas VIIRS Aktual Oktober 2023 (Warna = Kedalaman Anomali Prediksi)")
    ax_d.set_title("(f) Prioritas 10 Kabupaten Gambut Utama pada Puncak Oktober 2023")
    ax_d.grid(axis="x", alpha=0.22, ls=":")

    total_hs = int(peak_df["target_viirs_hotspot_count"].sum())
    fig.suptitle(
        f"Evolusi Spasial Kekeringan El Nino 2023 (Jul-Okt, h=1), Ketidakpastian Wilayah, & Profil Kabupaten ({total_hs:,} Hotspot Okt 2023)"
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return peak_label


def plot_fig5_shap_comparison(
    shap_df: pd.DataFrame,
    shap_group_payload: dict[str, object],
    out_path: Path,
) -> None:
    """Render Indonesian TreeSHAP feature & 7-group attribution shift from h=1 to h=3."""
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.2), constrained_layout=True)

    # Panel (a): Top 12 Individual Predictors with Human-Readable Indonesian Labels
    df_top = shap_df.copy()
    df_top["max_share"] = np.maximum(df_top["share_pct_h1"], df_top["share_pct_h3"])
    df_top = df_top.nlargest(12, "max_share").iloc[::-1]

    y = np.arange(len(df_top))
    h_bar = 0.37
    ax = axes[0]
    ax.barh(y + h_bar / 2, df_top["share_pct_h1"], height=h_bar, color="#2b83ba", label="Horizon h = 1 bulan (jangka pendek)")
    ax.barh(y - h_bar / 2, df_top["share_pct_h3"], height=h_bar, color="#d7191c", label="Horizon h = 3 bulan (jangka menengah)")
    for idx, (_, row) in enumerate(df_top.iterrows()):
        ax.text(row["share_pct_h1"] + 0.35, idx + h_bar / 2, f"{row['share_pct_h1']:.1f}%", va="center", fontsize=7.8, color="#1f5c87")
        ax.text(row["share_pct_h3"] + 0.35, idx - h_bar / 2, f"{row['share_pct_h3']:.1f}%", va="center", fontsize=7.8, color="#9e1114")

    ax.set_yticks(y)
    ax.set_yticklabels([INDONESIAN_FEATURE_LABELS.get(f, f) for f in df_top["feature"]], fontsize=8.1)
    ax.set_xlim(0, float(df_top["max_share"].max()) * 1.24)
    ax.set_xlabel("Kontribusi Relatif Mean |SHAP| (%)")
    ax.set_title("(a) 12 Prediktor Individu Terkuat (h = 1 vs h = 3)")
    ax.grid(axis="x", alpha=0.22, ls=":")
    ax.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.94)

    # Panel (b): 7 Hydro-Climatic Predictor Groups Shift
    grp_df = pd.DataFrame(shap_group_payload["groups"]).sort_values("share_pct_h1", ascending=True)
    y2 = np.arange(len(grp_df))
    ax2 = axes[1]
    ax2.barh(y2 + h_bar / 2, grp_df["share_pct_h1"], height=h_bar, color="#2b83ba", label="Horizon h = 1 bulan")
    ax2.barh(y2 - h_bar / 2, grp_df["share_pct_h3"], height=h_bar, color="#d7191c", label="Horizon h = 3 bulan")
    for idx, (_, row) in enumerate(grp_df.iterrows()):
        delta = row["delta_share_pct_h3_minus_h1"]
        ax2.text(
            max(row["share_pct_h1"], row["share_pct_h3"]) + 0.8,
            idx,
            f"{row['share_pct_h1']:.1f}% -> {row['share_pct_h3']:.1f}% ({delta:+.1f} pp)",
            va="center",
            fontsize=8.1,
            fontweight="bold",
            color="#222222",
        )

    ax2.text(
        0.97,
        0.24,
        "Kesimpulan Fisik:\n- h = 1 dikuasai memori kelembapan\n  tanah lokal (39,3%) & hujan (22,6%)\n- h = 3 bergeser ke telekoneksi iklim\n  makro DMI/ONI & musim (62,5%)",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.9,
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffbf0", edgecolor="#d95f02", alpha=0.95),
    )

    ax2.set_yticks(y2)
    ax2.set_yticklabels([INDONESIAN_GROUP_LABELS.get(g, g) for g in grp_df["feature_group"]], fontsize=8.5)
    ax2.set_xlim(0, float(max(grp_df["share_pct_h1"].max(), grp_df["share_pct_h3"].max())) * 1.50)
    ax2.set_xlabel("Kontribusi Kelompok Mean |SHAP| (%)")
    ax2.set_title("(b) Pergeseran Kendali Lintas 7 Kelompok Prediktor")
    ax2.grid(axis="x", alpha=0.22, ls=":")
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.94)

    fig.suptitle("Pergeseran Faktor Pengendali Kekeringan Gambut (TreeSHAP): Jangka Pendek (h=1) vs Menengah (h=3) pada El Nino 2023")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig7_monthly_district_vulnerability(
    cfg: dict[str, object],
    panel_2015_2025: pd.DataFrame,
    grid_dist_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render NEW Indonesian Fig 7: 12-Year Monthly Vulnerability Calendar (2015-2026) & 10-Kabupaten Monthly Matrix."""
    target_col = cfg["target"]["column"]
    panel_ext = blind2026_mod.build_extended_panel_through_2026(cfg)
    panel_ext["year_month"] = pd.to_datetime(panel_ext["year_month"])

    # Fit baseline climatology strictly on 2015-2025 (matching Blind 2026 evaluation basis)
    p_base = panel_ext.loc[panel_ext["year"] <= 2025].copy()
    clim_base = features_mod.FoldSafeClimatology.fit(p_base, target_col=target_col)

    lk = (
        panel_ext[["grid_id", "year_month", "year", "month", target_col]]
        .merge(clim_base.sm_grid_month, on=["grid_id", "month"], how="left")
        .merge(clim_base.sm_grid_std, on="grid_id", how="left")
        .merge(grid_dist_df, on="grid_id", how="left")
    )
    lk["sm_anom"] = (lk[target_col] - lk["sm_clim_mean"]) / lk["sm_clim_std"].clip(lower=0.02)

    # Annual VIIRS totals from 2015-2025 real panel
    viirs_annual = (
        panel_2015_2025.groupby("year")["viirs_hotspot_count"].sum().to_dict()
    )

    fig = plt.figure(figsize=(15.2, 7.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.14], width_ratios=[1.12, 1.05])

    cmap = plt.get_cmap("RdYlBu")
    norm = mcolors.TwoSlopeNorm(vmin=-2.4, vcenter=0.0, vmax=1.2)

    # Panel (a): 12-Year x 12-Month Vulnerability Calendar (2015-2026)
    ax1 = fig.add_subplot(gs[0, 0])
    years = list(range(2015, 2027))
    cal = (
        lk.groupby(["year", "month"], as_index=False)["sm_anom"]
        .mean()
        .pivot(index="year", columns="month", values="sm_anom")
        .reindex(index=years, columns=range(1, 13))
    )
    mat1 = cal.to_numpy(dtype=np.float64)
    ax1.imshow(mat1, cmap=cmap, norm=norm, aspect="auto")

    for i, yr in enumerate(years):
        for j in range(12):
            val = mat1[i, j]
            if np.isfinite(val):
                col_t = "white" if (val <= -1.35 or val >= 0.90) else "#111111"
                ax1.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7.0, fontweight="bold" if val <= -1.0 else "normal", color=col_t)
            else:
                ax1.text(j, i, "-", ha="center", va="center", fontsize=7.5, color="#888888")

    # Highlight dry season window Jun-Oct (columns 5..9)
    rect = plt.Rectangle((4.5, -0.49), 5.0, len(years) - 0.02, fill=False, edgecolor="#222222", lw=1.6, ls="--")
    ax1.add_patch(rect)

    y_labels_1 = []
    for yr in years:
        if yr in viirs_annual:
            cnt = int(viirs_annual[yr])
            tag = f"{cnt/1000:.0f} rb" if cnt >= 10000 else f"{cnt:,}"
            y_labels_1.append(f"{yr} ({tag})")
        else:
            y_labels_1.append(f"{yr} (Blind)")

    ax1.set_xticks(range(12))
    ax1.set_xticklabels([MONTH_ID_SHORT[m] for m in range(1, 13)])
    ax1.set_yticks(range(len(years)))
    ax1.set_yticklabels(y_labels_1, fontsize=8.3)
    ax1.set_xlabel("Bulan Kalender (Kotak Putus-Putus = Jendela Kemarau Jun-Okt)")
    ax1.set_ylabel("Tahun (Total Hotspot VIIRS Gambut)")
    ax1.set_title("(a) Kalender 12 Tahun (2015-2026): Anomali Provinsi", fontsize=10.2)

    # Panel (b): Top 10 Peat Kabupaten x 12-Month Extreme-Year Severity Profile (2015, 2019, 2023, 2026)
    ax2 = fig.add_subplot(gs[0, 1])
    dist_counts = grid_dist_df["district_name"].value_counts()
    top10_dists = dist_counts.head(10).index.tolist()

    lk_ext = lk.loc[lk["year"].isin([2015, 2019, 2023, 2026]) & lk["district_name"].isin(top10_dists)]
    d_mat_df = (
        lk_ext.groupby(["district_name", "month"], as_index=False)["sm_anom"]
        .mean()
        .pivot(index="district_name", columns="month", values="sm_anom")
        .reindex(columns=range(1, 13))
    )
    # Sort kabupaten from driest dry-season average (Jun-Oct) at top to wettest at bottom
    d_mat_df["_dry_mean"] = d_mat_df[[6, 7, 8, 9, 10]].mean(axis=1)
    d_mat_df = d_mat_df.sort_values("_dry_mean", ascending=True).drop(columns=["_dry_mean"])
    mat2 = d_mat_df.to_numpy(dtype=np.float64)

    im2 = ax2.imshow(mat2, cmap=cmap, norm=norm, aspect="auto")
    for i in range(len(d_mat_df)):
        for j in range(12):
            val = mat2[i, j]
            if np.isfinite(val):
                col_t = "white" if (val <= -1.35 or val >= 0.90) else "#111111"
                ax2.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7.0, fontweight="bold" if val <= -1.0 else "normal", color=col_t)

    rect2 = plt.Rectangle((4.5, -0.49), 5.0, len(d_mat_df) - 0.02, fill=False, edgecolor="#222222", lw=1.6, ls="--")
    ax2.add_patch(rect2)

    cbar = fig.colorbar(im2, ax=ax2, shrink=0.92, pad=0.02)
    cbar.set_label("Anomali Kelembapan Akar (z-score)", fontsize=8.8)

    ax2.set_xticks(range(12))
    ax2.set_xticklabels([MONTH_ID_SHORT[m] for m in range(1, 13)])
    ax2.set_yticks(range(len(d_mat_df)))
    ax2.set_yticklabels([f"{d} ({int(dist_counts[d])})" for d in d_mat_df.index], fontsize=8.3)
    ax2.set_xlabel("Bulan Kalender (Urutan Atas = Kabupaten Paling Kering saat Kemarau)")
    ax2.set_title("(b) 10 Kabupaten Gambut pada Tahun Ekstrem (2015, 2019, 2023, 2026)", fontsize=10.2)

    # Bottom operational legend strip explaining exact physical meaning of anomaly z-score bands
    ax_leg = fig.add_subplot(gs[1, :])
    ax_leg.axis("off")
    legend_bands = [
        ("#2b83ba", "white", "> 0,0 : Normal / Basah\n(Risiko api rendah; ~0,04 hotspot/grid)"),
        ("#fee090", "#111111", "0,0 s/d -0,5 : Waspada Awal\n(Defisit hujan mulai terasa)"),
        ("#fdae61", "#111111", "-0,5 s/d -1,0 : Siaga Defisit Akar\n(TMA menurun; patroli aktif)"),
        ("#f46d43", "white", "-1,0 s/d -1,8 : Kering Ekstrem (<= P15)\n(Risiko smoldering tinggi; 16-22 hotspot/grid)"),
        ("#a50026", "white", "< -1,8 : Darurat Kritis El Nino\n(Pengeringan masif lintas kabupaten)"),
    ]
    n_b = len(legend_bands)
    for k, (bg, fg, label) in enumerate(legend_bands):
        x0 = k / n_b + 0.005
        w_box = 1.0 / n_b - 0.010
        rect_b = mpatches.FancyBboxPatch(
            (x0, 0.08),
            w_box,
            0.84,
            boxstyle="round,pad=0.015",
            facecolor=bg,
            edgecolor="#333333",
            linewidth=0.7,
            transform=ax_leg.transAxes,
        )
        ax_leg.add_patch(rect_b)
        ax_leg.text(
            x0 + w_box / 2,
            0.50,
            label,
            transform=ax_leg.transAxes,
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color=fg,
        )

    fig.suptitle("Kalender Kerentanan Gambut 12 Tahun (2015-2026) & Peta Risiko Bulanan per Kabupaten Kalimantan Tengah")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_project_config()

    layers = load_territorial_layers()
    master_4326 = gpd.read_file(PROCESSED_DATA_DIR / "master_grid.gpkg").to_crs("EPSG:4326")
    grid_dist_df = assign_grid_districts(master_4326, layers["districts"])

    panel = pd.read_parquet(PROCESSED_DATA_DIR / "kalteng_panel.parquet")
    summary_df = pd.read_csv(METRICS_DIR / "summary_metrics.csv")
    spatial_df = pd.read_csv(METRICS_DIR / "spatial_block_metrics.csv")
    lift_df = pd.read_csv(METRICS_DIR / "viirs_lift_metrics.csv")
    class_df = pd.read_csv(METRICS_DIR / "viirs_class_distribution.csv")
    oof_df = pd.read_parquet(METRICS_DIR / "predictions_oof.parquet")
    oof_df["target_year_month"] = pd.to_datetime(oof_df["target_year_month"])
    shap_df = pd.read_csv(METRICS_DIR / "shap_comparison_h1_h3.csv")
    shap_group = json.loads((METRICS_DIR / "shap_group_comparison.json").read_text(encoding="utf-8"))
    target_audit = json.loads((METRICS_DIR / "target_selection_audit.json").read_text(encoding="utf-8"))
    isolated_grids = target_audit.get("neighbor_graph_audit", {}).get("isolated_zero_neighbor_grids", [])

    print("[1/7] Rendering fig0_eda_seasonal_distributions.png (300 DPI, Indonesian)...")
    plot_fig0_eda_distributions(panel, FIGURES_DIR / "fig0_eda_seasonal_distributions.png")

    print("[2/7] Rendering fig1_master_grid_peat.png (300 DPI, 14 kabupaten + Kalimantan inset)...")
    plot_fig1_master_grid_peat(
        layers, master_4326, grid_dist_df, isolated_grids, FIGURES_DIR / "fig1_master_grid_peat.png"
    )

    print("[3/7] Rendering fig2_skill_decay_horizons.png (300 DPI, Indonesian)...")
    plot_fig2_skill_decay(summary_df, spatial_df, FIGURES_DIR / "fig2_skill_decay_horizons.png")

    print("[4/7] Rendering fig3_viirs_hotspot_lift.png (300 DPI, Indonesian)...")
    plot_fig3_viirs_lift(lift_df, class_df, FIGURES_DIR / "fig3_viirs_hotspot_lift.png")

    print("[5/7] Rendering fig4_vulnerability_uncertainty_map.png (300 DPI, 4-month 2023 evolution)...")
    peak_label = plot_fig4_vulnerability_uncertainty_map(
        layers, master_4326, grid_dist_df, oof_df, FIGURES_DIR / "fig4_vulnerability_uncertainty_map.png"
    )
    print(f"      Peak 2023 map month selected: {peak_label}")

    print("[6/7] Rendering fig5_shap_comparison_h1_h3.png (300 DPI, Indonesian)...")
    plot_fig5_shap_comparison(shap_df, shap_group, FIGURES_DIR / "fig5_shap_comparison_h1_h3.png")

    print("[7/7] Rendering fig7_monthly_district_vulnerability.png (300 DPI, 12-yr calendar & districts)...")
    plot_fig7_monthly_district_vulnerability(
        cfg, panel, grid_dist_df, FIGURES_DIR / "fig7_monthly_district_vulnerability.png"
    )

    for p in sorted(FIGURES_DIR.glob("*.png")):
        size_kb = p.stat().st_size / 1024.0
        print(f"      Generated {p.name} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
