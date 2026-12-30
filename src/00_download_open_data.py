"""Phase 1 Step 1: Download real external open datasets (GADM, NOAA ONI/DMI, NASA FIRMS)."""

from __future__ import annotations

import argparse
from pathlib import Path

import requests

from src.config import INTERIM_DATA_DIR, RAW_DATA_DIR
from src.open_data import (
    GADM_IDN_L1_ZIP_URL,
    NOAA_DMI_URL,
    NOAA_ONI_URL,
    download_file,
    download_firms_viirs_kalteng,
    extract_kalteng_boundary,
    merge_noaa_oni_dmi,
    parse_noaa_dmi_text,
    parse_noaa_oni_text,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download real open datasets for Phase 1.")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    parser.add_argument("--firms-start-year", type=int, default=2015)
    parser.add_argument("--firms-end-year", type=int, default=2025)
    args = parser.parse_args(argv)

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. GADM 4.1 Indonesia Level 1 -> Central Kalimantan boundary
    gadm_zip = RAW_DATA_DIR / "gadm41_IDN_1.json.zip"
    boundary_gpkg = RAW_DATA_DIR / "kalteng_boundary.gpkg"
    print(f"[1/3] Downloading GADM 4.1 Indonesia Level 1 -> {gadm_zip.name}")
    download_file(GADM_IDN_L1_ZIP_URL, gadm_zip, force=args.force)
    kalteng = extract_kalteng_boundary(gadm_zip, boundary_gpkg)
    bbox = tuple(float(v) for v in kalteng.total_bounds)
    print(f"      Saved {boundary_gpkg.name} | bbox={tuple(round(v, 4) for v in bbox)}")

    # 2. NOAA ONI & DMI monthly climate indices
    oni_raw = RAW_DATA_DIR / "noaa_oni_raw.txt"
    dmi_raw = RAW_DATA_DIR / "noaa_dmi_raw.txt"
    noaa_csv = RAW_DATA_DIR / "noaa_oni_dmi.csv"
    print(f"[2/3] Downloading NOAA ONI & DMI -> {noaa_csv.name}")
    download_file(NOAA_ONI_URL, oni_raw, force=args.force)
    download_file(NOAA_DMI_URL, dmi_raw, force=args.force)
    oni_df = parse_noaa_oni_text(oni_raw.read_text(encoding="utf-8"))
    dmi_df = parse_noaa_dmi_text(dmi_raw.read_text(encoding="utf-8"))
    noaa_df = merge_noaa_oni_dmi(oni_df, dmi_df, start_month="2014-10-01", end_month="2026-11-01")
    noaa_df.to_csv(noaa_csv, index=False)
    print(
        f"      Saved {noaa_csv.name} | rows={len(noaa_df)} | "
        f"range={noaa_df['year_month'].min()}..{noaa_df['year_month'].max()} | "
        f"oni_nonnull={int(noaa_df['oni'].notna().sum())} | "
        f"dmi_nonnull={int(noaa_df['dmi'].notna().sum())}"
    )

    # 3. NASA FIRMS VIIRS S-NPP 375m (2015-2025) clipped to Central Kalimantan bbox
    firms_csv = RAW_DATA_DIR / "firms_viirs_kalteng.csv"
    years = list(range(args.firms_start_year, args.firms_end_year + 1))
    print(f"[3/3] Downloading NASA FIRMS VIIRS S-NPP 375m ({years[0]}..{years[-1]}) -> {firms_csv.name}")
    firms_df = download_firms_viirs_kalteng(
        years=years,
        bbox=bbox,
        out_csv=firms_csv,
        cache_dir=INTERIM_DATA_DIR / "firms_yearly",
        force=args.force,
    )
    conf_counts = firms_df["confidence"].astype(str).value_counts().to_dict()
    print(
        f"      Saved {firms_csv.name} | rows={len(firms_df):,} | "
        f"dates={firms_df['acq_date'].min()}..{firms_df['acq_date'].max()} | "
        f"confidence={conf_counts}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
