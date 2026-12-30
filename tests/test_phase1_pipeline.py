"""Unit tests for Phase 1 parsers, equal-area grid construction, and Queen contiguity."""

from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from src.config import (
    METRICS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    crs_to_gee_wkt,
)
from src.grid_utils import (
    assign_spatial_blocks,
    build_fishnet_equal_area,
    build_queen_neighbors,
    compute_peat_threshold_sensitivity,
)
from src.open_data import parse_noaa_dmi_text, parse_noaa_oni_text


def test_oni_parser_enforces_end_of_window_anti_leakage() -> None:
    sample = """
 SEAS  YR   TOTAL   ANOM
  OND 2025  26.04  -0.61
  NDJ 2025  25.96  -0.60
  DJF 2026  26.15  -0.39
  SON 2026  29.44   2.73
"""
    df = parse_noaa_oni_text(sample)
    mapping = dict(zip(df["oni_season"], df["year_month"].dt.strftime("%Y-%m-%d")))
    assert mapping["OND_2025"] == "2025-12-01"
    # NDJ 2025 includes Jan 2026, so it must align to 2026-01-01 (never Dec 2025).
    assert mapping["NDJ_2025"] == "2026-01-01"
    # DJF 2026 includes Feb 2026, so it must align to 2026-02-01 (never Jan 2026).
    assert mapping["DJF_2026"] == "2026-02-01"
    assert mapping["SON_2026"] == "2026-11-01"


def test_dmi_parser_converts_sentinel_to_nan() -> None:
    sample = """ 2025 2026
2025   -0.196  0.017  0.058  0.149  0.107 -0.014 -0.072 -0.420 -0.467 -0.448 -0.256 -0.017
2026    0.123  0.529  0.285  0.279  0.146 -9999.000 -9999.000 -9999.000 -9999.000 -9999.000 -9999.000 -9999.000
-9999
DMI HadISST1.1
"""
    df = parse_noaa_dmi_text(sample)
    assert len(df) == 24
    jan_2025 = df.loc[df["year_month"] == pd.Timestamp("2025-01-01"), "dmi"].iloc[0]
    jun_2026 = df.loc[df["year_month"] == pd.Timestamp("2026-06-01"), "dmi"].iloc[0]
    assert np.isclose(jan_2025, -0.196)
    assert np.isnan(jun_2026)


def test_fishnet_rejects_geographic_crs_and_builds_queen_neighbors() -> None:
    # 3x3 square block (27 km x 27 km) in EPSG:6933 near Palangka Raya
    poly = box(10_980_000.0, -297_000.0, 11_007_000.0, -270_000.0)
    boundary = gpd.GeoDataFrame({"name": ["test_area"]}, geometry=[poly], crs="EPSG:6933")

    with pytest.raises(ValueError, match="projected"):
        build_fishnet_equal_area(boundary, equal_area_crs="EPSG:4326", grid_size_m=9000.0)

    grid = build_fishnet_equal_area(
        boundary,
        equal_area_crs="EPSG:6933",
        grid_size_m=9000.0,
        min_land_fraction=0.70,
    )
    assert len(grid) == 9
    assert np.allclose(grid["land_fraction"].to_numpy(), 1.0)
    assert grid.crs.to_epsg() == 6933

    grid["peat_fraction"] = [0.10, 0.20, 0.35, 0.25, 0.50, 0.15, 0.40, 0.05, 0.60]
    sens = compute_peat_threshold_sensitivity(grid, thresholds=(0.15, 0.20, 0.30))
    counts = {row["min_peat_fraction"]: row["n_grids"] for row in sens}
    assert counts == {0.15: 7, 0.20: 6, 0.30: 4}

    blocked = assign_spatial_blocks(grid, n_blocks=3, random_seed=42)
    assert set(blocked["spatial_block_id"].unique()) == {0, 1, 2}

    neighbors = build_queen_neighbors(grid)
    # 3x3 grid has 4 corners (3 nb) + 4 edges (5 nb) + 1 center (8 nb) = 40 directed edges
    assert len(neighbors) == 40
    assert not (neighbors["grid_id"] == neighbors["neighbor_id"]).any()
    edge_set = set(zip(neighbors["grid_id"], neighbors["neighbor_id"]))
    assert all((b, a) in edge_set for a, b in edge_set)


def test_crs_to_gee_wkt_produces_valid_wkt1() -> None:
    wkt = crs_to_gee_wkt("EPSG:6933")
    assert wkt.startswith("PROJCS[")
    assert "Cylindrical_Equal_Area" in wkt


def test_gate1_real_datasets_integrity_when_present() -> None:
    master_gpkg = PROCESSED_DATA_DIR / "master_grid.gpkg"
    if not master_gpkg.is_file():
        pytest.skip("Phase 1 local datasets not present in this environment.")

    mg = gpd.read_file(master_gpkg)
    nb = pd.read_parquet(PROCESSED_DATA_DIR / "grid_neighbors.parquet")
    smap = pd.read_csv(RAW_DATA_DIR / "gee_smap_l4.csv")
    chirps = pd.read_csv(RAW_DATA_DIR / "gee_chirps.csv")
    era5 = pd.read_csv(RAW_DATA_DIR / "gee_era5land.csv")
    noaa = pd.read_csv(RAW_DATA_DIR / "noaa_oni_dmi.csv")
    sens = json.loads((METRICS_DIR / "grid_sensitivity.json").read_text(encoding="utf-8"))

    assert mg.crs.to_epsg() == 6933
    assert len(mg) > 300
    assert (mg["land_fraction"] >= 0.70).all()
    assert (mg["peat_fraction"] >= 0.20).all()
    assert set(mg["spatial_block_id"].unique()) == {0, 1, 2, 3, 4}

    mg_ids = set(mg["grid_id"].astype(str))
    assert set(nb["grid_id"]).issubset(mg_ids)
    assert set(nb["neighbor_id"]).issubset(mg_ids)

    for df in (smap, chirps, era5):
        assert set(df["grid_id"].astype(str)) == mg_ids
        assert not df.duplicated(subset=["grid_id", "year_month"]).any()

    assert smap["year_month"].min() == "2015-04-01"
    assert smap["year_month"].max() >= "2025-12-01"
    assert smap["sm_rootzone"].between(0.0, 1.0).all()
    assert smap["sm_surface"].between(0.0, 1.0).all()
    assert (chirps["rain_30d"] >= 0.0).all()
    assert chirps["dry_days_30d"].between(0.0, 31.0).all()
    assert (era5["t2m_c"] > era5["d2m_c"] - 0.5).all()
    assert noaa["oni"].notna().all()
    assert len(sens["thresholds"]) == 3
