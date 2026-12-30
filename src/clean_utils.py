"""Pure physical cleaning, Tetens VPD, VIIRS spatial aggregation, and EDA helpers."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd


def compute_vpd_kpa(t2m_c: pd.Series | np.ndarray, d2m_c: pd.Series | np.ndarray) -> np.ndarray:
    """Compute Vapor Pressure Deficit (kPa) via the Tetens saturation vapor pressure formula."""
    t_arr = np.asarray(t2m_c, dtype=np.float64)
    td_arr = np.asarray(d2m_c, dtype=np.float64)
    es = 0.6108 * np.exp((17.27 * t_arr) / (t_arr + 237.3))
    ea = 0.6108 * np.exp((17.27 * td_arr) / (td_arr + 237.3))
    vpd = np.maximum(0.0, es - ea)
    vpd = np.where(np.isnan(t_arr) | np.isnan(td_arr), np.nan, vpd)
    return vpd.astype(np.float32)


def apply_physical_cleaning(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean physically impossible sensor/export values without removing El Nino extremes."""
    out = df.copy()
    counts: dict[str, int] = {}

    for col in ("sm_rootzone", "sm_surface"):
        if col in out.columns:
            invalid = (out[col] <= 0.0) | (out[col] >= 1.0)
            counts[f"invalid_{col}"] = int(invalid.sum())
            out.loc[invalid, col] = np.nan

    if "rain_30d" in out.columns:
        invalid_rain = out["rain_30d"] < 0.0
        counts["invalid_rain_30d"] = int(invalid_rain.sum())
        out.loc[invalid_rain, "rain_30d"] = np.nan

    if "dry_days_30d" in out.columns:
        invalid_dry = (out["dry_days_30d"] < 0.0) | (out["dry_days_30d"] > 31.0)
        counts["invalid_dry_days_30d"] = int(invalid_dry.sum())
        out.loc[invalid_dry, "dry_days_30d"] = np.nan

    if "t2m_c" in out.columns and "d2m_c" in out.columns:
        out["vpd_kpa"] = compute_vpd_kpa(out["t2m_c"], out["d2m_c"])
        counts["clipped_negative_vpd"] = int((out["d2m_c"] > out["t2m_c"]).sum())

    return out, counts


def aggregate_viirs_to_grid(
    firms_df: pd.DataFrame,
    master_grid_6933: gpd.GeoDataFrame,
    *,
    allowed_confidence: tuple[str, ...] = ("n", "h"),
    equal_area_crs: str = "EPSG:6933",
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Spatially join nominal+high confidence VIIRS 375m hotspots to equal-area Master Grid."""
    if master_grid_6933.crs is None or master_grid_6933.crs.to_epsg() != 6933:
        grid = master_grid_6933.to_crs(equal_area_crs)
    else:
        grid = master_grid_6933

    total_raw = int(len(firms_df))
    conf_series = firms_df["confidence"].astype(str).str.lower().str.strip()
    filtered = firms_df.loc[conf_series.isin(allowed_confidence)].copy()
    kept_conf = int(len(filtered))

    pts = gpd.GeoDataFrame(
        filtered[["acq_date", "frp", "confidence"]].copy(),
        geometry=gpd.points_from_xy(filtered["longitude"], filtered["latitude"]),
        crs="EPSG:4326",
    ).to_crs(equal_area_crs)

    joined = gpd.sjoin(
        pts,
        grid[["grid_id", "geometry"]],
        how="inner",
        predicate="within",
    )
    in_peat_grid = int(len(joined))

    joined["year_month"] = pd.to_datetime(joined["acq_date"]).dt.to_period("M").dt.to_timestamp()
    agg = (
        joined.groupby(["grid_id", "year_month"], as_index=False)
        .agg(
            viirs_hotspot_count=("acq_date", "size"),
            viirs_frp_sum=("frp", "sum"),
        )
        .sort_values(["grid_id", "year_month"])
        .reset_index(drop=True)
    )
    agg["viirs_hotspot_count"] = agg["viirs_hotspot_count"].astype(np.int32)
    agg["viirs_frp_sum"] = agg["viirs_frp_sum"].astype(np.float32)

    stats = {
        "raw_bbox_detections": total_raw,
        "nominal_high_detections": kept_conf,
        "matched_peat_grid_detections": in_peat_grid,
        "matched_grid_months": int(len(agg)),
    }
    return agg, stats


def compute_descriptive_stats(
    df: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    """Compute Mean, Median, Q1, Q2, Q3, Min, Max, Range, Variance, Std by season regime."""
    dry_months = {6, 7, 8, 9, 10}
    regimes = [
        ("all_months", df),
        ("dry_season_jun_oct", df.loc[df["month"].isin(dry_months)]),
        ("wet_season_nov_may", df.loc[~df["month"].isin(dry_months)]),
    ]
    rows: list[dict[str, object]] = []
    for regime_name, sub in regimes:
        for col in columns:
            if col not in sub.columns:
                continue
            s = sub[col].dropna().astype(np.float64)
            q1, q2, q3 = np.percentile(s, [25, 50, 75]) if len(s) else (np.nan, np.nan, np.nan)
            min_v = float(s.min()) if len(s) else np.nan
            max_v = float(s.max()) if len(s) else np.nan
            rows.append(
                {
                    "regime": regime_name,
                    "variable": col,
                    "n": int(len(s)),
                    "missing_pct": float(sub[col].isna().mean() * 100.0),
                    "mean": float(s.mean()) if len(s) else np.nan,
                    "median": float(q2),
                    "q1": float(q1),
                    "q2": float(q2),
                    "q3": float(q3),
                    "iqr": float(q3 - q1),
                    "min": min_v,
                    "max": max_v,
                    "range": float(max_v - min_v),
                    "variance": float(s.var(ddof=1)) if len(s) > 1 else np.nan,
                    "std": float(s.std(ddof=1)) if len(s) > 1 else np.nan,
                }
            )
    return pd.DataFrame(rows)
