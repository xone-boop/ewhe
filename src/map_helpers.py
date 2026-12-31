"""Shared cartographic and Indonesian visualization helpers for publication-grade maps.

Provides official GADM v4.1 Level-2 district (kabupaten/kota) overlays, Kalimantan Island
inset maps, deterministic EPSG:6933 grid-to-district spatial joins, key peatland landmark
annotations, and clean Indonesian formatting utilities.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import INTERIM_DATA_DIR, RAW_DATA_DIR
from src.open_data import (
    GADM_IDN_L2_ZIP_URL,
    download_file,
    extract_kalimantan_provinces,
    extract_kalteng_districts,
)

MONTH_ID_SHORT: dict[int, str] = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "Mei",
    6: "Jun",
    7: "Jul",
    8: "Agu",
    9: "Sep",
    10: "Okt",
    11: "Nov",
    12: "Des",
}

MONTH_ID_FULL: dict[int, str] = {
    1: "Januari",
    2: "Februari",
    3: "Maret",
    4: "April",
    5: "Mei",
    6: "Juni",
    7: "Juli",
    8: "Agustus",
    9: "September",
    10: "Oktober",
    11: "November",
    12: "Desember",
}

# Hand-tuned display label positions (lon, lat) in EPSG:4326 to prevent text overlap across all 14 districts
DISTRICT_LABEL_SPECS: dict[str, tuple[float, float, str, str]] = {
    # district_name: (lon, lat, full_label, compact_label)
    "Murung Raya": (114.24, -0.05, "Murung Raya", "Mura"),
    "Barito Utara": (115.05, -0.78, "Barito Utara", "Barut"),
    "Gunung Mas": (113.52, -1.04, "Gunung Mas", "Gumas"),
    "Lamandau": (111.42, -1.78, "Lamandau", "Lmd"),
    "Sukamara": (111.06, -2.52, "Sukamara", "Skm"),
    "Kotawaringin Barat": (111.68, -2.62, "Kotawaringin\nBarat", "Kobar"),
    "Seruyan": (112.14, -2.02, "Seruyan", "Seruyan"),
    "Kotawaringin Timur": (112.78, -2.26, "Kotawaringin\nTimur", "Kotim"),
    "Katingan": (113.26, -1.68, "Katingan", "Katingan"),
    "Palangka Raya": (113.78, -1.97, "Palangka\nRaya", "P. Raya"),
    "Pulang Pisau": (113.94, -2.90, "Pulang\nPisau", "Pulpis"),
    "Kapuas": (114.44, -2.42, "Kapuas", "Kapuas"),
    "Barito Selatan": (114.88, -1.76, "Barito\nSelatan", "Barsel"),
    "Barito Timur": (115.22, -2.14, "Barito\nTimur", "Bartim"),
}

PEAT_FOCUS_DISTRICTS: set[str] = {
    "Kotawaringin Barat",
    "Seruyan",
    "Kotawaringin Timur",
    "Katingan",
    "Palangka Raya",
    "Pulang Pisau",
    "Kapuas",
    "Barito Selatan",
}

TEXT_HALO = [pe.withStroke(linewidth=2.3, foreground="white", alpha=0.92)]
TEXT_HALO_THIN = [pe.withStroke(linewidth=1.7, foreground="white", alpha=0.90)]


def ensure_territorial_gpkgs() -> tuple[Path, Path]:
    """Ensure local GADM Kalimantan provinces and Central Kalimantan 14-district GPKGs exist."""
    kal_gpkg = RAW_DATA_DIR / "kalimantan_provinces.gpkg"
    if not kal_gpkg.is_file():
        extract_kalimantan_provinces(RAW_DATA_DIR / "gadm41_IDN_1.json.zip", kal_gpkg)

    dist_gpkg = RAW_DATA_DIR / "kalteng_districts.gpkg"
    if not dist_gpkg.is_file():
        l2_zip = download_file(GADM_IDN_L2_ZIP_URL, RAW_DATA_DIR / "gadm41_IDN_2.json.zip", timeout=180)
        extract_kalteng_districts(l2_zip, dist_gpkg)
    return kal_gpkg, dist_gpkg


def load_territorial_layers() -> dict[str, gpd.GeoDataFrame]:
    """Load EPSG:4326 territorial GeoDataFrames (province, 14 districts, Kalimantan inset, land grid)."""
    kal_gpkg, dist_gpkg = ensure_territorial_gpkgs()
    layers = {
        "boundary": gpd.read_file(RAW_DATA_DIR / "kalteng_boundary.gpkg").to_crs("EPSG:4326"),
        "districts": gpd.read_file(dist_gpkg).to_crs("EPSG:4326"),
        "kalimantan": gpd.read_file(kal_gpkg).to_crs("EPSG:4326"),
    }
    land_path = INTERIM_DATA_DIR / "kalteng_land_grid.gpkg"
    if land_path.is_file():
        layers["land_grid"] = gpd.read_file(land_path).to_crs("EPSG:4326")
    return layers


def assign_grid_districts(
    master_gdf: gpd.GeoDataFrame,
    districts_gdf: gpd.GeoDataFrame,
    equal_area_crs: str = "EPSG:6933",
) -> pd.DataFrame:
    """Assign each master grid cell to its official kabupaten/kota in equal-area EPSG:6933."""
    mg_eq = master_gdf[["grid_id", "geometry"]].to_crs(equal_area_crs).copy()
    dist_eq = districts_gdf[["district_name", "geometry"]].to_crs(equal_area_crs).copy()
    pts = mg_eq.copy()
    pts["geometry"] = mg_eq.geometry.centroid

    joined = gpd.sjoin(pts, dist_eq, how="left", predicate="within")
    joined = joined.drop_duplicates(subset=["grid_id"], keep="first").reset_index(drop=True)
    if joined["district_name"].isna().any():
        miss = joined["district_name"].isna()
        near = gpd.sjoin_nearest(
            pts.loc[pts["grid_id"].isin(joined.loc[miss, "grid_id"])],
            dist_eq,
            how="left",
        ).drop_duplicates(subset=["grid_id"], keep="first")
        near_map = dict(zip(near["grid_id"], near["district_name"]))
        joined.loc[miss, "district_name"] = joined.loc[miss, "grid_id"].map(near_map)

    return joined[["grid_id", "district_name"]].copy()


def overlay_districts(
    ax: plt.Axes,
    districts_4326: gpd.GeoDataFrame,
    *,
    label_mode: str = "peat_focus",
    border_color: str = "#3d3d3d",
    border_lw: float = 0.55,
    fontsize: float = 6.8,
    zorder: int = 4,
) -> None:
    """Overlay crisp kabupaten borders and haloed non-overlapping district labels."""
    districts_4326.boundary.plot(
        ax=ax,
        color=border_color,
        linewidth=border_lw,
        alpha=0.72,
        zorder=zorder,
    )
    if label_mode == "none":
        return

    use_compact = label_mode in ("compact", "peat_compact")
    only_peat = label_mode in ("peat_focus", "peat_compact")
    halo = TEXT_HALO_THIN if use_compact else TEXT_HALO

    for dname, (lon, lat, full_lbl, comp_lbl) in DISTRICT_LABEL_SPECS.items():
        if only_peat and dname not in PEAT_FOCUS_DISTRICTS:
            continue
        lbl = comp_lbl if use_compact else full_lbl
        is_mineral_north = dname in ("Murung Raya", "Barito Utara", "Gunung Mas", "Lamandau")
        ax.text(
            lon,
            lat,
            lbl,
            ha="center",
            va="center",
            fontsize=fontsize if not is_mineral_north else max(fontsize - 0.5, 5.8),
            fontweight="bold" if not is_mineral_north else "normal",
            color="#1f1f1f" if not is_mineral_north else "#666666",
            path_effects=halo,
            zorder=zorder + 2,
        )


def add_key_landmarks(ax: plt.Axes, *, fontsize: float = 6.8, zorder: int = 7) -> None:
    """Mark key peatland geographic landmarks (Palangka Raya, Eks-PLG, TN Sebangau, TN Tanjung Puting)."""
    # Capital city star: Palangka Raya
    ax.scatter(
        [113.92],
        [-2.21],
        marker="*",
        s=62,
        facecolor="#ffd700",
        edgecolor="#111111",
        linewidth=0.7,
        zorder=zorder + 1,
    )
    landmarks = [
        (111.90, -3.14, "TN Tanjung Puting", (112.26, -3.48), "center"),
        (113.68, -2.68, "TN Sebangau", (113.28, -3.44), "center"),
        (114.36, -2.76, "Kawasan Eks-PLG", (114.98, -3.30), "center"),
    ]
    for x, y, text, (tx, ty), ha in landmarks:
        ax.annotate(
            text,
            xy=(x, y),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=fontsize,
            fontweight="bold",
            color="#0b3c5d",
            path_effects=TEXT_HALO,
            arrowprops=dict(arrowstyle="-|>", color="#0b3c5d", lw=0.85, shrinkA=2, shrinkB=2),
            zorder=zorder,
        )


def add_kalimantan_inset(
    ax: plt.Axes,
    kalimantan_4326: gpd.GeoDataFrame,
    boundary_4326: gpd.GeoDataFrame,
    *,
    bounds: tuple[float, float, float, float] = (0.02, 0.62, 0.30, 0.34),
) -> plt.Axes:
    """Add a clean inset map of Kalimantan Island highlighting Central Kalimantan."""
    ax_in = ax.inset_axes(list(bounds))
    ax_in.set_facecolor("#e8f1f8")
    kalimantan_4326.plot(ax=ax_in, facecolor="#e0dfd8", edgecolor="#666666", linewidth=0.55, zorder=1)
    boundary_4326.plot(ax=ax_in, facecolor="#2b83ba", edgecolor="#0f3d5e", linewidth=0.85, zorder=2)

    ax_in.text(
        113.4,
        -1.6,
        "Kalteng",
        ha="center",
        va="center",
        fontsize=6.5,
        fontweight="bold",
        color="white",
        path_effects=[pe.withStroke(linewidth=1.5, foreground="#0f3d5e")],
        zorder=3,
    )
    ax_in.text(
        0.5,
        0.92,
        "P. Kalimantan",
        transform=ax_in.transAxes,
        ha="center",
        va="top",
        fontsize=6.4,
        fontweight="bold",
        color="#333333",
        path_effects=TEXT_HALO_THIN,
        zorder=4,
    )
    ax_in.set_xlim(108.5, 119.3)
    ax_in.set_ylim(-4.6, 4.6)
    ax_in.set_xticks([])
    ax_in.set_yticks([])
    ax_in.set_xlabel("")
    ax_in.set_ylabel("")
    for spine in ax_in.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("#444444")
        spine.set_linewidth(0.8)
    return ax_in


def add_north_arrow_and_scalebar(
    ax: plt.Axes,
    *,
    north_pos: tuple[float, float] = (0.94, 0.92),
    scale_pos: tuple[float, float] = (0.04, 0.05),
    compact: bool = False,
) -> None:
    """Add an Indonesian North arrow ('U') and 100 km scale bar."""
    nx, ny = north_pos
    arrow_len = 0.09 if not compact else 0.11
    ax.annotate(
        "U",
        xy=(nx, ny),
        xytext=(nx, ny - arrow_len),
        xycoords="axes fraction",
        ha="center",
        va="center",
        fontsize=8.5 if not compact else 7.2,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color="#222222", lw=1.25 if not compact else 1.0),
        zorder=8,
    )
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    sx, sy = scale_pos
    x0 = xlim[0] + sx * (xlim[1] - xlim[0])
    y0 = ylim[0] + sy * (ylim[1] - ylim[0])
    deg_100km = 100.0 / 111.2
    ax.plot([x0, x0 + deg_100km], [y0, y0], color="#222222", lw=2.3 if not compact else 1.8, solid_capstyle="butt", zorder=8)
    ax.text(
        x0 + deg_100km / 2.0,
        y0 + 0.018 * (ylim[1] - ylim[0]),
        "100 km",
        ha="center",
        va="bottom",
        fontsize=7.8 if not compact else 6.6,
        fontweight="bold",
        color="#222222",
        path_effects=TEXT_HALO_THIN,
        zorder=8,
    )


def format_month_id(ts: pd.Timestamp, *, full: bool = False) -> str:
    """Format a timestamp into Indonesian month + year string."""
    t = pd.Timestamp(ts)
    table = MONTH_ID_FULL if full else MONTH_ID_SHORT
    return f"{table[int(t.month)]} {t.year}"
