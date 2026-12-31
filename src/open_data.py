"""External open-data acquisition and parsing utilities (NOAA, GADM, NASA FIRMS)."""

from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path
from typing import Iterable

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

NOAA_ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
NOAA_DMI_URL = "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data"
GADM_IDN_L1_ZIP_URL = "https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_IDN_1.json.zip"
GADM_IDN_L2_ZIP_URL = "https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_IDN_2.json.zip"
FIRMS_VIIRS_SNPP_URL_TEMPLATE = (
    "https://firms.modaps.eosdis.nasa.gov/data/country/viirs-snpp/{year}/"
    "viirs-snpp_{year}_Indonesia.csv"
)

# Strict end-of-window alignment for 3-month rolling ONI seasons (ZERO future leakage).
# Example: SON 2025 averages Sep-Oct-Nov 2025 -> becomes fully observed at 2025-11-01.
# Example: NDJ 2025 averages Nov-Dec 2025 + Jan 2026 -> becomes fully observed at 2026-01-01.
ONI_SEASON_END_MONTH: dict[str, tuple[int, int]] = {
    "DJF": (2, 0),
    "JFM": (3, 0),
    "FMA": (4, 0),
    "MAM": (5, 0),
    "AMJ": (6, 0),
    "MJJ": (7, 0),
    "JJA": (8, 0),
    "JAS": (9, 0),
    "ASO": (10, 0),
    "SON": (11, 0),
    "OND": (12, 0),
    "NDJ": (1, 1),
}


def download_file(
    url: str,
    dest: Path,
    *,
    timeout: int = 120,
    max_retries: int = 3,
    force: bool = False,
) -> Path:
    """Download a remote file atomically with retries. Raises RuntimeError on failure."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0 and not force:
        return dest

    last_error: Exception | None = None
    tmp_path = dest.with_suffix(dest.suffix + ".part")

    for attempt in range(1, max_retries + 1):
        try:
            with requests.get(url, timeout=timeout, stream=True) as resp:
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code} downloading {url}")
                with tmp_path.open("wb") as handle:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            handle.write(chunk)
            if tmp_path.stat().st_size == 0:
                raise RuntimeError(f"Downloaded empty file from {url}")
            tmp_path.replace(dest)
            return dest
        except Exception as exc:
            last_error = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < max_retries:
                time.sleep(2**attempt)

    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts: {last_error}")


def parse_noaa_oni_text(text: str) -> pd.DataFrame:
    """Parse NOAA CPC oni.ascii.txt using leak-free end-of-window month alignment."""
    rows: list[dict[str, object]] = []
    for raw_line in text.splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 4 or parts[0].upper() == "SEAS":
            continue
        seas = parts[0].upper()
        if seas not in ONI_SEASON_END_MONTH:
            continue
        year = int(parts[1])
        total_sst = float(parts[2])
        anom = float(parts[3])
        end_month, year_offset = ONI_SEASON_END_MONTH[seas]
        aligned_year = year + year_offset
        rows.append(
            {
                "year_month": pd.Timestamp(year=aligned_year, month=end_month, day=1),
                "oni": anom,
                "oni_total_sst": total_sst,
                "oni_season": f"{seas}_{year}",
            }
        )

    if not rows:
        raise RuntimeError("No valid ONI records parsed from NOAA text.")

    df = pd.DataFrame(rows).sort_values("year_month").reset_index(drop=True)
    if df["year_month"].duplicated().any():
        raise RuntimeError("Duplicate year_month detected after ONI end-of-window alignment.")
    return df


def parse_noaa_dmi_text(text: str) -> pd.DataFrame:
    """Parse NOAA PSL dmi.had.long.data monthly matrix into long format."""
    rows: list[dict[str, object]] = []
    lines = text.splitlines()
    for raw_line in lines[1:]:
        parts = raw_line.strip().split()
        if len(parts) != 13:
            continue
        try:
            year = int(parts[0])
        except ValueError:
            continue
        if year < 1800 or year > 2100:
            continue
        for month_idx in range(1, 13):
            val = float(parts[month_idx])
            if val <= -99.0 or val >= 99.0:
                val = np.nan
            rows.append(
                {
                    "year_month": pd.Timestamp(year=year, month=month_idx, day=1),
                    "dmi": val,
                }
            )

    if not rows:
        raise RuntimeError("No valid DMI records parsed from NOAA PSL text.")

    df = pd.DataFrame(rows).sort_values("year_month").reset_index(drop=True)
    if df["year_month"].duplicated().any():
        raise RuntimeError("Duplicate year_month detected in NOAA DMI table.")
    return df


def merge_noaa_oni_dmi(
    oni_df: pd.DataFrame,
    dmi_df: pd.DataFrame,
    *,
    start_month: str = "2014-10-01",
    end_month: str = "2026-11-01",
) -> pd.DataFrame:
    """Merge ONI and DMI monthly series onto a complete monthly index."""
    months = pd.date_range(start=start_month, end=end_month, freq="MS")
    spine = pd.DataFrame({"year_month": months})
    merged = spine.merge(oni_df, on="year_month", how="left").merge(
        dmi_df, on="year_month", how="left"
    )
    merged["year_month"] = merged["year_month"].dt.strftime("%Y-%m-%d")
    return merged


def extract_kalteng_boundary(gadm_zip_path: Path, out_gpkg: Path) -> gpd.GeoDataFrame:
    """Extract Central Kalimantan (Kalimantan Tengah) polygon from GADM 4.1 Level 1 zip."""
    if not gadm_zip_path.is_file():
        raise FileNotFoundError(f"GADM zip file not found: {gadm_zip_path}")

    with zipfile.ZipFile(gadm_zip_path, "r") as zf:
        json_names = [name for name in zf.namelist() if name.lower().endswith(".json")]
        if not json_names:
            raise RuntimeError(f"No JSON file found inside {gadm_zip_path}")
        raw_bytes = zf.read(json_names[0])

    gdf = gpd.read_file(io.BytesIO(raw_bytes))
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")

    name_col = "NAME_1" if "NAME_1" in gdf.columns else None
    if name_col is None:
        raise RuntimeError(f"Expected NAME_1 column in GADM file; got {list(gdf.columns)}")

    normalized = gdf[name_col].astype(str).str.replace(" ", "", regex=False).str.lower()
    kalteng = gdf.loc[normalized == "kalimantantengah"].copy()
    if len(kalteng) != 1:
        available = sorted(gdf[name_col].astype(str).unique().tolist())
        raise RuntimeError(
            f"Expected exactly 1 Kalimantan Tengah polygon in GADM, found {len(kalteng)}. "
            f"Available: {available[:10]}"
        )

    kalteng["geometry"] = kalteng.geometry.make_valid()
    out_gpkg.parent.mkdir(parents=True, exist_ok=True)
    kalteng.to_file(out_gpkg, driver="GPKG")
    return kalteng


def _pretty_gadm_name(raw_name: str) -> str:
    """Insert readable spaces in GADM CamelCase district names (e.g. PulangPisau -> Pulang Pisau)."""
    import re

    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(raw_name).strip())
    return re.sub(r"\s+", " ", spaced).strip()


def extract_kalimantan_provinces(gadm_l1_zip_path: Path, out_gpkg: Path) -> gpd.GeoDataFrame:
    """Extract all 5 Indonesian Kalimantan provinces from GADM 4.1 Level 1 zip for inset maps."""
    if not gadm_l1_zip_path.is_file():
        raise FileNotFoundError(f"GADM Level 1 zip not found: {gadm_l1_zip_path}")

    with zipfile.ZipFile(gadm_l1_zip_path, "r") as zf:
        json_names = [name for name in zf.namelist() if name.lower().endswith(".json")]
        if not json_names:
            raise RuntimeError(f"No JSON file found inside {gadm_l1_zip_path}")
        raw_bytes = zf.read(json_names[0])

    gdf = gpd.read_file(io.BytesIO(raw_bytes))
    gdf = gdf.set_crs("EPSG:4326") if gdf.crs is None else gdf.to_crs("EPSG:4326")
    kal = gdf.loc[gdf["NAME_1"].astype(str).str.lower().str.contains("kalimantan")].copy()
    if len(kal) < 4:
        raise RuntimeError(f"Expected Indonesian Kalimantan provinces in GADM L1, got {len(kal)}")
    kal["province_name"] = kal["NAME_1"].map(_pretty_gadm_name)
    kal["geometry"] = kal.geometry.make_valid()
    out_gpkg.parent.mkdir(parents=True, exist_ok=True)
    kal[["NAME_1", "province_name", "geometry"]].to_file(out_gpkg, driver="GPKG")
    return kal


def extract_kalteng_districts(gadm_l2_zip_path: Path, out_gpkg: Path) -> gpd.GeoDataFrame:
    """Extract all official Central Kalimantan kabupaten/kota polygons from GADM 4.1 Level 2 zip."""
    if not gadm_l2_zip_path.is_file():
        raise FileNotFoundError(f"GADM Level 2 zip not found: {gadm_l2_zip_path}")

    with zipfile.ZipFile(gadm_l2_zip_path, "r") as zf:
        json_names = [name for name in zf.namelist() if name.lower().endswith(".json")]
        if not json_names:
            raise RuntimeError(f"No JSON file found inside {gadm_l2_zip_path}")
        raw_bytes = zf.read(json_names[0])

    gdf = gpd.read_file(io.BytesIO(raw_bytes))
    gdf = gdf.set_crs("EPSG:4326") if gdf.crs is None else gdf.to_crs("EPSG:4326")

    norm_l1 = gdf["NAME_1"].astype(str).str.replace(" ", "", regex=False).str.lower()
    districts = gdf.loc[norm_l1 == "kalimantantengah"].copy()
    if len(districts) < 10:
        raise RuntimeError(f"Expected ~14 Central Kalimantan districts in GADM L2, got {len(districts)}")

    districts["district_name"] = districts["NAME_2"].map(_pretty_gadm_name)
    districts["geometry"] = districts.geometry.make_valid()
    out_gpkg.parent.mkdir(parents=True, exist_ok=True)
    keep_cols = [c for c in ("NAME_1", "NAME_2", "TYPE_2", "district_name", "geometry") if c in districts.columns]
    districts[keep_cols].to_file(out_gpkg, driver="GPKG")
    return districts


def download_firms_viirs_kalteng(
    years: Iterable[int],
    bbox: tuple[float, float, float, float],
    out_csv: Path,
    *,
    cache_dir: Path,
    buffer_deg: float = 0.25,
    force: bool = False,
) -> pd.DataFrame:
    """Download yearly NASA FIRMS VIIRS S-NPP 375m Indonesia archives and clip to Kalteng bbox."""
    min_lon, min_lat, max_lon, max_lat = bbox
    lon_lo, lon_hi = min_lon - buffer_deg, max_lon + buffer_deg
    lat_lo, lat_hi = min_lat - buffer_deg, max_lat + buffer_deg

    cache_dir.mkdir(parents=True, exist_ok=True)
    required_cols = {"latitude", "longitude", "acq_date", "confidence", "frp", "satellite"}
    yearly_frames: list[pd.DataFrame] = []

    for year in years:
        clipped_path = cache_dir / f"viirs_snpp_kalteng_{year}.csv"
        if clipped_path.is_file() and clipped_path.stat().st_size > 0 and not force:
            df_year = pd.read_csv(clipped_path, low_memory=False)
            yearly_frames.append(df_year)
            continue

        url = FIRMS_VIIRS_SNPP_URL_TEMPLATE.format(year=year)
        raw_path = cache_dir / f"viirs_snpp_idn_{year}.csv"
        download_file(url, raw_path, timeout=180, force=force)

        chunks: list[pd.DataFrame] = []
        for chunk in pd.read_csv(raw_path, chunksize=100_000, low_memory=False):
            missing = required_cols - set(chunk.columns)
            if missing:
                raise RuntimeError(f"FIRMS {year} missing columns: {sorted(missing)}")
            mask = (
                (chunk["longitude"] >= lon_lo)
                & (chunk["longitude"] <= lon_hi)
                & (chunk["latitude"] >= lat_lo)
                & (chunk["latitude"] <= lat_hi)
            )
            sub = chunk.loc[mask]
            if not sub.empty:
                chunks.append(sub)

        df_year = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
        if df_year.empty:
            raise RuntimeError(
                f"Zero VIIRS hotspots found inside Central Kalimantan bbox for {year}; "
                "check bbox coordinates or source file integrity."
            )
        df_year.to_csv(clipped_path, index=False)
        # Remove full-country raw cache after saving clipped provincial archive to save disk space.
        raw_path.unlink(missing_ok=True)
        yearly_frames.append(df_year)

    combined = pd.concat(yearly_frames, ignore_index=True)
    combined = combined.sort_values(["acq_date", "acq_time", "latitude", "longitude"]).reset_index(
        drop=True
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_csv, index=False)
    return combined
