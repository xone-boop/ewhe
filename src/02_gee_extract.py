"""Phase 1 Step 3: Extract monthly SMAP L4, CHIRPS Daily, and ERA5-Land via GEE reduceRegions."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ee
import geopandas as gpd
import pandas as pd

from src.config import (
    INTERIM_DATA_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    crs_to_gee_wkt,
    get_gee_project_id,
    load_project_config,
)

SMAP_ASSET_ID = "NASA/SMAP/SPL4SMGP/008"
CHIRPS_ASSET_ID = "UCSB-CHG/CHIRPS/DAILY"
ERA5_ASSET_ID = "ECMWF/ERA5_LAND/MONTHLY_AGGR"


def _month_list(start_month: str, end_month: str) -> list[pd.Timestamp]:
    return list(pd.date_range(start=start_month, end=end_month, freq="MS"))


def _build_ee_grid_fc(master_grid: gpd.GeoDataFrame) -> ee.FeatureCollection:
    grid_wgs84 = master_grid[["grid_id", "geometry"]].to_crs("EPSG:4326")
    features = []
    for gid, geom in zip(grid_wgs84["grid_id"], grid_wgs84.geometry):
        coords = [list(pt) for pt in geom.exterior.coords]
        features.append(ee.Feature(ee.Geometry.Polygon([coords]), {"grid_id": str(gid)}))
    return ee.FeatureCollection(features)


def _fetch_fc_with_retry(fc: ee.FeatureCollection, *, label: str, max_retries: int = 4) -> dict:
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            return fc.getInfo()
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(2**attempt)
    raise RuntimeError(f"GEE extraction failed for {label} after {max_retries} attempts: {last_err}")


def _extract_smap_month(
    ym: pd.Timestamp, grid_fc: ee.FeatureCollection, equal_area_crs: str
) -> pd.DataFrame:
    start_str = ym.strftime("%Y-%m-%d")
    end_str = (ym + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d")
    ic = (
        ee.ImageCollection(SMAP_ASSET_ID)
        .filterDate(start_str, end_str)
        .select(["sm_rootzone", "sm_surface"])
    )
    img_count = int(ic.size().getInfo())
    if img_count == 0:
        raise RuntimeError(f"SMAP L4 returned 0 images for {start_str}")

    monthly_img = ic.mean()
    reduced = monthly_img.reduceRegions(
        collection=grid_fc,
        reducer=ee.Reducer.mean(),
        scale=9000,
        crs=equal_area_crs,
    )
    info = _fetch_fc_with_retry(reduced, label=f"SMAP {start_str}")
    rows = []
    for feat in info["features"]:
        props = feat["properties"]
        rows.append(
            {
                "grid_id": str(props["grid_id"]),
                "year_month": start_str,
                "sm_rootzone": props.get("sm_rootzone"),
                "sm_surface": props.get("sm_surface"),
                "smap_img_count": img_count,
            }
        )
    return pd.DataFrame(rows)


def _extract_chirps_month(
    ym: pd.Timestamp, grid_fc: ee.FeatureCollection, equal_area_crs: str
) -> pd.DataFrame:
    start_str = ym.strftime("%Y-%m-%d")
    end_str = (ym + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d")
    ic = ee.ImageCollection(CHIRPS_ASSET_ID).filterDate(start_str, end_str).select("precipitation")
    day_count = int(ic.size().getInfo())
    if day_count < 28:
        raise RuntimeError(f"CHIRPS Daily returned only {day_count} days for {start_str}")

    rain_sum = ic.sum().rename("rain_30d")
    dry_days = ic.map(lambda img: img.lt(1.0).toFloat()).sum().rename("dry_days_30d")
    monthly_img = ee.Image.cat([rain_sum, dry_days])
    reduced = monthly_img.reduceRegions(
        collection=grid_fc,
        reducer=ee.Reducer.mean(),
        scale=5500,
        crs=equal_area_crs,
    )
    info = _fetch_fc_with_retry(reduced, label=f"CHIRPS {start_str}")
    rows = []
    for feat in info["features"]:
        props = feat["properties"]
        rows.append(
            {
                "grid_id": str(props["grid_id"]),
                "year_month": start_str,
                "rain_30d": props.get("rain_30d"),
                "dry_days_30d": props.get("dry_days_30d"),
                "chirps_days_count": day_count,
            }
        )
    return pd.DataFrame(rows)


def _extract_era5_month(
    ym: pd.Timestamp, grid_fc: ee.FeatureCollection, equal_area_crs: str
) -> pd.DataFrame:
    start_str = ym.strftime("%Y-%m-%d")
    end_str = (ym + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d")
    ic = (
        ee.ImageCollection(ERA5_ASSET_ID)
        .filterDate(start_str, end_str)
        .select(["temperature_2m", "dewpoint_temperature_2m"])
    )
    img_count = int(ic.size().getInfo())
    if img_count == 0:
        raise RuntimeError(f"ERA5-Land Monthly returned 0 images for {start_str}")

    img = ic.first()
    t2m_c = img.select("temperature_2m").subtract(273.15).rename("t2m_c")
    d2m_c = img.select("dewpoint_temperature_2m").subtract(273.15).rename("d2m_c")
    monthly_img = ee.Image.cat([t2m_c, d2m_c])
    reduced = monthly_img.reduceRegions(
        collection=grid_fc,
        reducer=ee.Reducer.mean(),
        scale=10000,
        crs=equal_area_crs,
    )
    info = _fetch_fc_with_retry(reduced, label=f"ERA5 {start_str}")
    rows = []
    for feat in info["features"]:
        props = feat["properties"]
        rows.append(
            {
                "grid_id": str(props["grid_id"]),
                "year_month": start_str,
                "t2m_c": props.get("t2m_c"),
                "d2m_c": props.get("d2m_c"),
            }
        )
    return pd.DataFrame(rows)


def _run_dataset_extraction(
    *,
    dataset_key: str,
    months: list[pd.Timestamp],
    grid_fc: ee.FeatureCollection,
    expected_grid_ids: set[str],
    equal_area_crs: str,
    out_csv: Path,
    chunk_dir: Path,
    workers: int,
    force: bool,
) -> pd.DataFrame:
    extractors = {
        "smap_l4": _extract_smap_month,
        "chirps": _extract_chirps_month,
        "era5land": _extract_era5_month,
    }
    extractor = extractors[dataset_key]
    ds_chunk_dir = chunk_dir / dataset_key
    ds_chunk_dir.mkdir(parents=True, exist_ok=True)

    pending: list[pd.Timestamp] = []
    for ym in months:
        chunk_file = ds_chunk_dir / f"{dataset_key}_{ym.strftime('%Y_%m')}.csv"
        if not (chunk_file.is_file() and chunk_file.stat().st_size > 0 and not force):
            pending.append(ym)

    print(
        f"[{dataset_key}] Total months={len(months)} | cached={len(months) - len(pending)} | "
        f"to_fetch={len(pending)} (workers={workers})"
    )

    if pending:
        completed = 0

        def _worker(ym_ts: pd.Timestamp) -> str:
            df_m = extractor(ym_ts, grid_fc, equal_area_crs)
            if set(df_m["grid_id"]) != expected_grid_ids:
                raise RuntimeError(
                    f"[{dataset_key}] grid_id mismatch on {ym_ts.strftime('%Y-%m-%d')}: "
                    f"got {len(df_m)} vs expected {len(expected_grid_ids)}"
                )
            chunk_path = ds_chunk_dir / f"{dataset_key}_{ym_ts.strftime('%Y_%m')}.csv"
            tmp_path = chunk_path.with_suffix(".csv.part")
            df_m.to_csv(tmp_path, index=False)
            tmp_path.replace(chunk_path)
            return ym_ts.strftime("%Y-%m")

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_worker, ym): ym for ym in pending}
            for fut in as_completed(futures):
                ym_label = fut.result()
                completed += 1
                if completed % 12 == 0 or completed == len(pending):
                    print(f"      [{dataset_key}] {completed}/{len(pending)} fetched (last={ym_label})")

    frames = []
    for ym in months:
        chunk_file = ds_chunk_dir / f"{dataset_key}_{ym.strftime('%Y_%m')}.csv"
        if not chunk_file.is_file():
            raise RuntimeError(f"Missing expected chunk file: {chunk_file}")
        frames.append(pd.read_csv(chunk_file))

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["grid_id", "year_month"]).reset_index(drop=True)
    if combined.duplicated(subset=["grid_id", "year_month"]).any():
        raise RuntimeError(f"[{dataset_key}] Duplicate (grid_id, year_month) rows detected.")
    if set(combined["grid_id"]) != expected_grid_ids:
        raise RuntimeError(f"[{dataset_key}] Final grid_id set does not match Master Grid.")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_csv, index=False)
    print(
        f"      Saved {out_csv.name} | rows={len(combined):,} | "
        f"range={combined['year_month'].min()}..{combined['year_month'].max()}"
    )
    return combined


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract monthly GEE datasets onto Master Grid.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["smap_l4", "chirps", "era5land"],
        default=["smap_l4", "chirps", "era5land"],
    )
    parser.add_argument("--end-month", default="2026-11-01")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_project_config()
    equal_area_crs_wkt = crs_to_gee_wkt(cfg["spatial"]["equal_area_crs"])
    master_gpkg = PROCESSED_DATA_DIR / "master_grid.gpkg"
    if not master_gpkg.is_file():
        raise RuntimeError(
            f"Master Grid not found: {master_gpkg}. Run `python -m src.01_build_master_grid` first."
        )

    project_id = get_gee_project_id()
    if not project_id:
        raise RuntimeError("GEE_PROJECT_ID is not set in .env or environment.")
    ee.Initialize(project=project_id)

    master_grid = gpd.read_file(master_gpkg)
    expected_ids = set(master_grid["grid_id"].astype(str))
    grid_fc = _build_ee_grid_fc(master_grid)
    chunk_dir = INTERIM_DATA_DIR / "gee_chunks"

    schedule = {
        "smap_l4": ("2015-04-01", args.end_month, RAW_DATA_DIR / "gee_smap_l4.csv"),
        "chirps": ("2015-01-01", args.end_month, RAW_DATA_DIR / "gee_chirps.csv"),
        "era5land": ("2015-01-01", args.end_month, RAW_DATA_DIR / "gee_era5land.csv"),
    }

    for ds in args.datasets:
        start_m, end_m, out_csv = schedule[ds]
        months = _month_list(start_m, end_m)
        _run_dataset_extraction(
            dataset_key=ds,
            months=months,
            grid_fc=grid_fc,
            expected_grid_ids=expected_ids,
            equal_area_crs=equal_area_crs_wkt,
            out_csv=out_csv,
            chunk_dir=chunk_dir,
            workers=args.workers,
            force=args.force,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
