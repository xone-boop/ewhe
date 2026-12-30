"""Equal-area Master Grid construction, spatial blocks, and Queen contiguity utilities."""

from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
from shapely.geometry import box
from sklearn.cluster import KMeans


def build_fishnet_equal_area(
    boundary_gdf: gpd.GeoDataFrame,
    *,
    equal_area_crs: str = "EPSG:6933",
    display_crs: str = "EPSG:4326",
    grid_size_m: float = 9000.0,
    min_land_fraction: float = 0.70,
) -> gpd.GeoDataFrame:
    """Build a deterministic equal-area fishnet grid and compute land_fraction."""
    if boundary_gdf.crs is None:
        raise ValueError("boundary_gdf must define a CRS.")

    target_crs = pyproj.CRS.from_user_input(equal_area_crs)
    if not target_crs.is_projected:
        raise ValueError(f"equal_area_crs must be projected in meters, got: {equal_area_crs}")

    boundary_proj = boundary_gdf.to_crs(target_crs)
    union_geom = boundary_proj.geometry.union_all()
    if union_geom.is_empty:
        raise ValueError("Boundary geometry is empty.")

    minx, miny, maxx, maxy = union_geom.bounds
    origin_x = math.floor(minx / grid_size_m) * grid_size_m
    origin_y = math.floor(miny / grid_size_m) * grid_size_m
    n_cols = int(math.ceil((maxx - origin_x) / grid_size_m))
    n_rows = int(math.ceil((maxy - origin_y) / grid_size_m))

    cell_area = float(grid_size_m * grid_size_m)
    records: list[dict[str, object]] = []
    geometries: list[object] = []

    for row_idx in range(n_rows):
        y0 = origin_y + row_idx * grid_size_m
        y1 = y0 + grid_size_m
        for col_idx in range(n_cols):
            x0 = origin_x + col_idx * grid_size_m
            x1 = x0 + grid_size_m
            cell = box(x0, y0, x1, y1)
            if not cell.intersects(union_geom):
                continue
            inter_area = float(cell.intersection(union_geom).area)
            land_fraction = min(1.0, max(0.0, inter_area / cell_area))
            if land_fraction < min_land_fraction:
                continue
            records.append(
                {
                    "grid_id": f"KTG_R{row_idx:03d}_C{col_idx:03d}",
                    "row_idx": int(row_idx),
                    "col_idx": int(col_idx),
                    "cell_area_km2": cell_area / 1e6,
                    "land_area_km2": inter_area / 1e6,
                    "land_fraction": float(land_fraction),
                    "centroid_x_m": float((x0 + x1) / 2.0),
                    "centroid_y_m": float((y0 + y1) / 2.0),
                }
            )
            geometries.append(cell)

    if not records:
        raise RuntimeError("No grid cells met the min_land_fraction threshold.")

    grid_gdf = gpd.GeoDataFrame(records, geometry=geometries, crs=target_crs)
    centroids_4326 = gpd.GeoSeries(grid_gdf.geometry.centroid, crs=target_crs).to_crs(display_crs)
    grid_gdf["centroid_lon"] = centroids_4326.x.astype("float64")
    grid_gdf["centroid_lat"] = centroids_4326.y.astype("float64")
    return grid_gdf.sort_values(["row_idx", "col_idx"]).reset_index(drop=True)


def assign_spatial_blocks(
    grid_gdf: gpd.GeoDataFrame,
    *,
    n_blocks: int = 5,
    random_seed: int = 42,
) -> gpd.GeoDataFrame:
    """Assign compact deterministic spatial CV blocks via KMeans on equal-area centroids."""
    if len(grid_gdf) < n_blocks:
        raise ValueError(f"Cannot assign {n_blocks} spatial blocks to {len(grid_gdf)} cells.")

    result = grid_gdf.copy()
    coords = result[["centroid_x_m", "centroid_y_m"]].to_numpy(dtype=float)
    model = KMeans(n_clusters=n_blocks, random_state=random_seed, n_init=20)
    raw_labels = model.fit_predict(coords)

    # Relabel clusters deterministically west-to-east (then south-to-north) by centroid_x_m.
    centers = model.cluster_centers_
    order = sorted(range(n_blocks), key=lambda idx: (centers[idx, 0], centers[idx, 1]))
    remap = {old_id: new_id for new_id, old_id in enumerate(order)}
    result["spatial_block_id"] = np.array([remap[lbl] for lbl in raw_labels], dtype=np.int8)
    return result


def build_queen_neighbors(grid_gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """Build symmetric 8-direction (Queen contiguity) neighbor pairs for filtered grid cells."""
    coord_to_id = {
        (int(row), int(col)): str(gid)
        for row, col, gid in zip(grid_gdf["row_idx"], grid_gdf["col_idx"], grid_gdf["grid_id"])
    }
    offsets = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    ]
    pairs: list[tuple[str, str]] = []
    for (r, c), gid in sorted(coord_to_id.items()):
        for dr, dc in offsets:
            nb = coord_to_id.get((r + dr, c + dc))
            if nb is not None:
                pairs.append((gid, nb))

    neighbors = pd.DataFrame(pairs, columns=["grid_id", "neighbor_id"])
    neighbors = neighbors.sort_values(["grid_id", "neighbor_id"]).reset_index(drop=True)
    return neighbors


def compute_peat_threshold_sensitivity(
    land_grid_gdf: gpd.GeoDataFrame,
    thresholds: tuple[float, ...] = (0.15, 0.20, 0.30),
) -> list[dict[str, float | int]]:
    """Summarize grid count and peat coverage across candidate peat_fraction thresholds."""
    summary: list[dict[str, float | int]] = []
    for thr in thresholds:
        sub = land_grid_gdf.loc[land_grid_gdf["peat_fraction"] >= thr]
        summary.append(
            {
                "min_peat_fraction": float(thr),
                "n_grids": int(len(sub)),
                "total_cell_area_km2": float(sub["cell_area_km2"].sum()),
                "est_peat_area_km2": float((sub["cell_area_km2"] * sub["peat_fraction"]).sum()),
                "mean_peat_fraction": float(sub["peat_fraction"].mean()) if len(sub) else 0.0,
                "mean_peat_thickness_cm": (
                    float(sub["peat_thickness_cm"].mean())
                    if "peat_thickness_cm" in sub.columns and sub["peat_thickness_cm"].notna().any()
                    else 0.0
                ),
            }
        )
    return summary
