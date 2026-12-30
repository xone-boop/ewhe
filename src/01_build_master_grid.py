"""Phase 1 Step 2: Build Central Kalimantan Equal-Area Master Grid (EPSG:6933)."""

from __future__ import annotations

import argparse
import json
import time

import ee
import geopandas as gpd
import pandas as pd

from src.config import (
    INTERIM_DATA_DIR,
    METRICS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    crs_to_gee_wkt,
    get_gee_project_id,
    load_project_config,
)
from src.grid_utils import (
    assign_spatial_blocks,
    build_fishnet_equal_area,
    build_queen_neighbors,
    compute_peat_threshold_sensitivity,
)

GPM_ASSET_ID = "projects/sat-io/open-datasets/GLOBAL-PEATLAND-DATABASE"
PEATGRIDS_THICKNESS_ASSET_ID = "projects/sat-io/open-datasets/PEATGRIDS/THICKNESS_CM"


def _extract_peat_attributes_from_gee(
    land_grid_gdf: gpd.GeoDataFrame,
    *,
    equal_area_crs: str = "EPSG:6933",
    batch_size: int = 400,
) -> pd.DataFrame:
    """Compute peat_fraction (GPM 2.0) and peat_thickness_cm (PEATGRIDS) per grid cell via GEE."""
    project_id = get_gee_project_id()
    if not project_id:
        raise RuntimeError("GEE_PROJECT_ID is required to compute peat attributes from GEE.")
    ee.Initialize(project=project_id)

    gpm = ee.Image(GPM_ASSET_ID).select("b1")
    peat_any = gpm.gte(1).unmask(0).toFloat().rename("peat_fraction")
    peat_dom = gpm.eq(1).unmask(0).toFloat().rename("peat_dom_fraction")
    thickness = (
        ee.Image(PEATGRIDS_THICKNESS_ASSET_ID)
        .select("THICKNESS_CM_MEAN")
        .toFloat()
        .rename("peat_thickness_cm")
    )
    peat_stack = ee.Image.cat([peat_any, peat_dom, thickness])

    grid_wgs84 = land_grid_gdf[["grid_id", "geometry"]].to_crs("EPSG:4326")
    gee_crs_wkt = crs_to_gee_wkt(equal_area_crs)
    records: list[dict[str, object]] = []
    total = len(grid_wgs84)

    for start in range(0, total, batch_size):
        batch = grid_wgs84.iloc[start : start + batch_size]
        features = []
        for gid, geom in zip(batch["grid_id"], batch.geometry):
            coords = [list(pt) for pt in geom.exterior.coords]
            ee_geom = ee.Geometry.Polygon([coords])
            features.append(ee.Feature(ee_geom, {"grid_id": str(gid)}))

        fc = ee.FeatureCollection(features)
        reduced = peat_stack.reduceRegions(
            collection=fc,
            reducer=ee.Reducer.mean(),
            scale=1000,
            crs=gee_crs_wkt,
        )

        last_err: Exception | None = None
        info = None
        for attempt in range(1, 4):
            try:
                info = reduced.getInfo()
                break
            except Exception as exc:
                last_err = exc
                time.sleep(2**attempt)
        if info is None:
            raise RuntimeError(f"GEE peat extraction failed on batch {start}: {last_err}")

        for feat in info["features"]:
            props = feat["properties"]
            records.append(
                {
                    "grid_id": str(props["grid_id"]),
                    "peat_fraction": float(props.get("peat_fraction") or 0.0),
                    "peat_dom_fraction": float(props.get("peat_dom_fraction") or 0.0),
                    "peat_thickness_cm": (
                        float(props["peat_thickness_cm"])
                        if props.get("peat_thickness_cm") is not None
                        else float("nan")
                    ),
                }
            )
        print(f"      GEE peat attributes extracted: {min(start + batch_size, total)}/{total} cells")

    df = pd.DataFrame(records)
    if len(df) != total:
        raise RuntimeError(f"Expected {total} peat attribute rows from GEE, got {len(df)}")
    return df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Central Kalimantan Master Grid in EPSG:6933.")
    parser.add_argument(
        "--skip-gee-cache",
        action="store_true",
        help="Recompute peat attributes from GEE even if interim land grid exists.",
    )
    args = parser.parse_args(argv)

    cfg = load_project_config()
    equal_area_crs = cfg["spatial"]["equal_area_crs"]
    display_crs = cfg["spatial"]["display_crs"]
    grid_size_m = float(cfg["spatial"]["grid_size_m"])
    min_land_fraction = float(cfg["spatial"]["min_land_fraction"])
    min_peat_fraction = float(cfg["spatial"]["min_peat_fraction"])
    n_blocks = int(cfg["spatial"]["spatial_blocks_k"])
    random_seed = int(cfg["project"]["random_seed"])

    boundary_gpkg = RAW_DATA_DIR / "kalteng_boundary.gpkg"
    if not boundary_gpkg.is_file():
        raise RuntimeError(
            f"Boundary file missing: {boundary_gpkg}. Run `python -m src.00_download_open_data` first."
        )

    interim_land_grid = INTERIM_DATA_DIR / "kalteng_land_grid.gpkg"
    if interim_land_grid.is_file() and not args.skip_gee_cache:
        print(f"[1/4] Loading cached land grid with GEE peat attributes: {interim_land_grid.name}")
        land_grid = gpd.read_file(interim_land_grid).to_crs(equal_area_crs)
    else:
        print(f"[1/4] Building {int(grid_size_m)}m equal-area fishnet ({equal_area_crs})...")
        boundary = gpd.read_file(boundary_gpkg)
        land_grid = build_fishnet_equal_area(
            boundary,
            equal_area_crs=equal_area_crs,
            display_crs=display_crs,
            grid_size_m=grid_size_m,
            min_land_fraction=min_land_fraction,
        )
        print(
            f"      Candidate land cells (land_fraction >= {min_land_fraction:.2f}): {len(land_grid)}"
        )
        print("[2/4] Extracting GPM 2.0 peat_fraction & PEATGRIDS thickness_cm via GEE...")
        peat_df = _extract_peat_attributes_from_gee(land_grid, equal_area_crs=equal_area_crs)
        land_grid = land_grid.merge(peat_df, on="grid_id", how="left", validate="one_to_one")
        land_grid["peat_fraction"] = land_grid["peat_fraction"].clip(0.0, 1.0)
        land_grid["peat_dom_fraction"] = land_grid["peat_dom_fraction"].clip(0.0, 1.0)
        INTERIM_DATA_DIR.mkdir(parents=True, exist_ok=True)
        land_grid.to_file(interim_land_grid, driver="GPKG")

    # Sensitivity analysis across 0.15 / 0.20 / 0.30
    sensitivity = compute_peat_threshold_sensitivity(land_grid, thresholds=(0.15, 0.20, 0.30))
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    sens_path = METRICS_DIR / "grid_sensitivity.json"
    sens_payload = {
        "equal_area_crs": equal_area_crs,
        "grid_size_m": grid_size_m,
        "min_land_fraction": min_land_fraction,
        "locked_min_peat_fraction": min_peat_fraction,
        "n_candidate_land_grids": int(len(land_grid)),
        "peat_source_extent": GPM_ASSET_ID,
        "peat_source_thickness": PEATGRIDS_THICKNESS_ASSET_ID,
        "thresholds": sensitivity,
    }
    sens_path.write_text(json.dumps(sens_payload, indent=2), encoding="utf-8")
    print("[3/4] Peat fraction threshold sensitivity:")
    for row in sensitivity:
        marker = " <-- LOCKED" if abs(row["min_peat_fraction"] - min_peat_fraction) < 1e-9 else ""
        print(
            f"      peat_fraction >= {row['min_peat_fraction']:.2f}: "
            f"{row['n_grids']:4d} grids | est_peat_area={row['est_peat_area_km2']:,.0f} km2 | "
            f"mean_peat={row['mean_peat_fraction']:.3f} | "
            f"mean_thickness={row['mean_peat_thickness_cm']:.1f} cm{marker}"
        )

    master_grid = land_grid.loc[land_grid["peat_fraction"] >= min_peat_fraction].copy()
    master_grid = master_grid.sort_values(["row_idx", "col_idx"]).reset_index(drop=True)
    master_grid = assign_spatial_blocks(master_grid, n_blocks=n_blocks, random_seed=random_seed)
    neighbors_df = build_queen_neighbors(master_grid)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    master_gpkg = PROCESSED_DATA_DIR / "master_grid.gpkg"
    neighbors_parquet = PROCESSED_DATA_DIR / "grid_neighbors.parquet"
    master_grid.to_file(master_gpkg, driver="GPKG")
    neighbors_df.to_parquet(neighbors_parquet, index=False)

    block_counts = master_grid["spatial_block_id"].value_counts().sort_index().to_dict()
    deg = neighbors_df.groupby("grid_id").size()
    isolated = int(len(master_grid) - len(deg))
    print(f"[4/4] Saved {master_gpkg.name} ({len(master_grid)} peat grids) & {neighbors_parquet.name}")
    print(f"      Spatial block counts: {block_counts}")
    print(
        f"      Queen neighbor edges: {len(neighbors_df)} | "
        f"mean_degree={deg.mean():.2f} | isolated_cells={isolated}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
