"""Phase 2 Step 1: Clean, merge open datasets into kalteng_panel.parquet, and run EDA audit."""

from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats

from src.clean_utils import (
    aggregate_viirs_to_grid,
    apply_physical_cleaning,
    compute_descriptive_stats,
)
from src.config import (
    METRICS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    load_project_config,
)


def _compute_observed_anomaly_for_eda(df: pd.DataFrame, col: str) -> pd.Series:
    """Compute grid-calendar-month z-score anomaly strictly for Phase 2 EDA target comparison."""
    grp = df.groupby(["grid_id", "month"])[col]
    mean = grp.transform("mean")
    std = grp.transform("std").replace(0.0, np.nan)
    return ((df[col] - mean) / std).astype(np.float32)


def _compute_deseasonalized_grid_std_anom(df: pd.DataFrame, col: str) -> pd.Series:
    """Compute deseasonalized temporal anomaly scaled by each grid's overall std for EDA."""
    mean_gm = df.groupby(["grid_id", "month"])[col].transform("mean")
    std_g = df.groupby("grid_id")[col].transform("std").clip(lower=1e-4)
    return ((df[col] - mean_gm) / std_g).astype(np.float32)


def _compute_grid_zscore(df: pd.DataFrame, col: str) -> pd.Series:
    """Compute overall grid-level z-score (preserves seasonal dry-vs-wet cycle per grid)."""
    mean_g = df.groupby("grid_id")[col].transform("mean")
    std_g = df.groupby("grid_id")[col].transform("std").clip(lower=1e-4)
    return ((df[col] - mean_g) / std_g).astype(np.float32)


def _compute_within_month_capture_at_20(sub: pd.DataFrame, score_col: str) -> float:
    """Pure spatial ranking: fraction of VIIRS hotspots in driest 20% grids within each month."""
    total_hs = float(sub["viirs_hotspot_count"].sum())
    if total_hs <= 0:
        return 0.0
    captured = 0.0
    for _, grp in sub.groupby("year_month"):
        n_top = max(1, int(np.ceil(0.20 * len(grp))))
        top = grp.nsmallest(n_top, score_col)
        captured += float(top["viirs_hotspot_count"].sum())
    return captured / total_hs


def _compute_pooled_capture_at_20(sub: pd.DataFrame, score_col: str) -> float:
    """Spatio-temporal pooled ranking: fraction of VIIRS hotspots in driest 20% grid-months."""
    total_hs = float(sub["viirs_hotspot_count"].sum())
    if total_hs <= 0:
        return 0.0
    n_top = max(1, int(np.ceil(0.20 * len(sub))))
    top = sub.nsmallest(n_top, score_col)
    return float(top["viirs_hotspot_count"].sum()) / total_hs


def main() -> int:
    cfg = load_project_config()
    equal_area_crs = cfg["spatial"]["equal_area_crs"]

    master_grid = gpd.read_file(PROCESSED_DATA_DIR / "master_grid.gpkg").to_crs(equal_area_crs)
    smap = pd.read_csv(RAW_DATA_DIR / "gee_smap_l4.csv")
    chirps = pd.read_csv(RAW_DATA_DIR / "gee_chirps.csv")
    era5 = pd.read_csv(RAW_DATA_DIR / "gee_era5land.csv")
    noaa = pd.read_csv(RAW_DATA_DIR / "noaa_oni_dmi.csv")
    firms = pd.read_csv(RAW_DATA_DIR / "firms_viirs_kalteng.csv", low_memory=False)

    for df in (smap, chirps, era5, noaa):
        df["year_month"] = pd.to_datetime(df["year_month"])

    # Determine complete overlapping window where all 6 sources (including VIIRS & DMI) exist.
    firms_max_month = (
        pd.to_datetime(firms["acq_date"]).max().to_period("M").to_timestamp()
    )
    dmi_max_month = noaa.loc[noaa["dmi"].notna(), "year_month"].max()
    smap_min_month = smap["year_month"].min()
    smap_max_month = smap["year_month"].max()
    chirps_max_month = chirps["year_month"].max()
    era5_max_month = era5["year_month"].max()

    panel_start = max(pd.Timestamp(cfg["temporal"]["start_month"]), smap_min_month)
    panel_end = min(
        pd.Timestamp(cfg["temporal"]["end_month"]),
        smap_max_month,
        chirps_max_month,
        era5_max_month,
        dmi_max_month,
        firms_max_month,
    )
    print(f"[1/5] Complete multi-source panel window: {panel_start.date()} .. {panel_end.date()}")

    # Pre-compute causal rolling CHIRPS/ERA5/NOAA features on an explicit gap-free monthly grid
    # starting from 2015-01 (no leakage!) so 2015-04 already has complete 60d/90d histories.
    full_pre_months = pd.date_range(start=chirps["year_month"].min(), end=chirps["year_month"].max(), freq="MS")
    grid_spine_pre = pd.DataFrame({"grid_id": master_grid["grid_id"].astype(str)}).merge(
        pd.DataFrame({"year_month": full_pre_months}), how="cross"
    )
    chirps = (
        grid_spine_pre.merge(chirps, on=["grid_id", "year_month"], how="left", validate="one_to_one")
        .sort_values(["grid_id", "year_month"])
        .reset_index(drop=True)
    )
    chirps["rain_30d"] = chirps["rain_30d"].where(chirps["rain_30d"] >= 0.0)
    chirps["rain_60d"] = (
        chirps.groupby("grid_id")["rain_30d"]
        .transform(lambda s: s.rolling(2, min_periods=2).sum())
        .astype(np.float32)
    )
    chirps["rain_90d"] = (
        chirps.groupby("grid_id")["rain_30d"]
        .transform(lambda s: s.rolling(3, min_periods=3).sum())
        .astype(np.float32)
    )

    era5_months = pd.date_range(start=era5["year_month"].min(), end=era5["year_month"].max(), freq="MS")
    era5_spine = pd.DataFrame({"grid_id": master_grid["grid_id"].astype(str)}).merge(
        pd.DataFrame({"year_month": era5_months}), how="cross"
    )
    era5 = (
        era5_spine.merge(era5, on=["grid_id", "year_month"], how="left", validate="one_to_one")
        .sort_values(["grid_id", "year_month"])
        .reset_index(drop=True)
    )
    era5["vpd_kpa"] = apply_physical_cleaning(era5[["t2m_c", "d2m_c"]])[0]["vpd_kpa"]
    era5["vpd_60d"] = (
        era5.groupby("grid_id")["vpd_kpa"]
        .transform(lambda s: s.rolling(2, min_periods=2).mean())
        .astype(np.float32)
    )

    noaa_months = pd.date_range(start=noaa["year_month"].min(), end=noaa["year_month"].max(), freq="MS")
    noaa = (
        pd.DataFrame({"year_month": noaa_months})
        .merge(noaa, on="year_month", how="left", validate="one_to_one")
        .sort_values("year_month")
        .reset_index(drop=True)
    )
    for col in ("oni", "dmi"):
        noaa[f"{col}_lag1"] = noaa[col].shift(1).astype(np.float32)
        noaa[f"{col}_lag2"] = noaa[col].shift(2).astype(np.float32)

    # Build complete balanced (grid_id x year_month) spine
    grid_static_cols = [
        "grid_id",
        "row_idx",
        "col_idx",
        "spatial_block_id",
        "land_fraction",
        "peat_fraction",
        "peat_dom_fraction",
        "peat_thickness_cm",
        "centroid_x_m",
        "centroid_y_m",
        "centroid_lon",
        "centroid_lat",
    ]
    static_df = pd.DataFrame(master_grid[grid_static_cols])
    months = pd.date_range(start=panel_start, end=panel_end, freq="MS")
    spine = static_df.merge(pd.DataFrame({"year_month": months}), how="cross")

    panel = (
        spine.merge(
            smap[["grid_id", "year_month", "sm_rootzone", "sm_surface"]],
            on=["grid_id", "year_month"],
            how="left",
            validate="one_to_one",
        )
        .merge(
            chirps[["grid_id", "year_month", "rain_30d", "rain_60d", "rain_90d", "dry_days_30d"]],
            on=["grid_id", "year_month"],
            how="left",
            validate="one_to_one",
        )
        .merge(
            era5[["grid_id", "year_month", "t2m_c", "d2m_c", "vpd_kpa", "vpd_60d"]],
            on=["grid_id", "year_month"],
            how="left",
            validate="one_to_one",
        )
        .merge(
            noaa[["year_month", "oni", "oni_lag1", "oni_lag2", "dmi", "dmi_lag1", "dmi_lag2"]],
            on="year_month",
            how="left",
            validate="many_to_one",
        )
    )

    print("[2/5] Applying physical cleaning rules (preserving all El Nino extremes)...")
    panel, cleaning_counts = apply_physical_cleaning(panel)

    # Spatial join VIIRS nominal+high hotspots (strictly external validator column)
    print("[3/5] Aggregating NASA FIRMS VIIRS 375m (nominal + high) to equal-area Master Grid...")
    viirs_agg, viirs_stats = aggregate_viirs_to_grid(
        firms, master_grid, allowed_confidence=("n", "h"), equal_area_crs=equal_area_crs
    )
    panel = panel.merge(
        viirs_agg, on=["grid_id", "year_month"], how="left", validate="one_to_one"
    )
    panel["viirs_hotspot_count"] = panel["viirs_hotspot_count"].fillna(0).astype(np.int32)
    panel["viirs_frp_sum"] = panel["viirs_frp_sum"].fillna(0.0).astype(np.float32)

    panel["year"] = panel["year_month"].dt.year.astype(np.int16)
    panel["month"] = panel["year_month"].dt.month.astype(np.int8)
    panel = panel.sort_values(["grid_id", "year_month"]).reset_index(drop=True)

    # Enforce quality gates: unique primary key & grid missingness <= 10%
    if panel.duplicated(subset=["grid_id", "year_month"]).any():
        raise RuntimeError("Duplicate (grid_id, year_month) primary keys found in merged panel.")

    core_cols = ["sm_rootzone", "sm_surface", "rain_30d", "vpd_kpa", "oni", "dmi"]
    dropped_grids: list[str] = []
    for col in core_cols:
        miss_by_grid = panel.groupby("grid_id")[col].apply(lambda s: s.isna().mean())
        bad = miss_by_grid[miss_by_grid > 0.10].index.tolist()
        dropped_grids.extend(bad)
    dropped_grids = sorted(set(dropped_grids))
    if dropped_grids:
        panel = panel.loc[~panel["grid_id"].isin(dropped_grids)].reset_index(drop=True)

    # Downcast floats to float32 for 8 GB RAM efficiency
    float_cols = [
        "land_fraction",
        "peat_fraction",
        "peat_dom_fraction",
        "peat_thickness_cm",
        "sm_rootzone",
        "sm_surface",
        "rain_30d",
        "rain_60d",
        "rain_90d",
        "dry_days_30d",
        "t2m_c",
        "d2m_c",
        "vpd_kpa",
        "vpd_60d",
        "oni",
        "oni_lag1",
        "oni_lag2",
        "dmi",
        "dmi_lag1",
        "dmi_lag2",
    ]
    for col in float_cols:
        panel[col] = panel[col].astype(np.float32)
    panel["spatial_block_id"] = panel["spatial_block_id"].astype(np.int8)

    out_parquet = PROCESSED_DATA_DIR / "kalteng_panel.parquet"
    panel.to_parquet(out_parquet, index=False)
    print(
        f"      Saved {out_parquet.name} | rows={len(panel):,} | "
        f"grids={panel['grid_id'].nunique()} | months={panel['year_month'].nunique()} | "
        f"dropped_grids={len(dropped_grids)}"
    )

    # Mandatory EDA Descriptive Stats
    print("[4/5] Running mandatory EDA descriptive statistics & Hydrological Sanity Check...")
    eda_cols = [
        "sm_rootzone",
        "sm_surface",
        "rain_30d",
        "rain_60d",
        "rain_90d",
        "dry_days_30d",
        "t2m_c",
        "vpd_kpa",
        "vpd_60d",
        "peat_fraction",
        "peat_thickness_cm",
        "oni",
        "dmi",
        "viirs_hotspot_count",
    ]
    desc_df = compute_descriptive_stats(panel, eda_cols)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    desc_df.to_csv(METRICS_DIR / "eda_descriptive_stats.csv", index=False)

    # Hydrological Sanity Checks & Target Selection Audit (sm_rootzone vs sm_surface)
    panel_eda = panel.copy()
    panel_eda["sm_rootzone_anom_eda"] = _compute_observed_anomaly_for_eda(panel_eda, "sm_rootzone")
    panel_eda["sm_surface_anom_eda"] = _compute_observed_anomaly_for_eda(panel_eda, "sm_surface")
    panel_eda["sm_rootzone_zgrid_eda"] = _compute_grid_zscore(panel_eda, "sm_rootzone")
    panel_eda["sm_surface_zgrid_eda"] = _compute_grid_zscore(panel_eda, "sm_surface")
    panel_eda["sm_rootzone_tanom_eda"] = _compute_deseasonalized_grid_std_anom(panel_eda, "sm_rootzone")
    panel_eda["sm_surface_tanom_eda"] = _compute_deseasonalized_grid_std_anom(panel_eda, "sm_surface")
    panel_eda["rain_60d_tanom_eda"] = _compute_deseasonalized_grid_std_anom(panel_eda, "rain_60d")
    panel_eda["vpd_kpa_tanom_eda"] = _compute_deseasonalized_grid_std_anom(panel_eda, "vpd_kpa")
    panel_eda["log1p_viirs"] = np.log1p(panel_eda["viirs_hotspot_count"].astype(np.float64))

    sanity = {
        "pearson_rain60_sm_rootzone": float(panel_eda["rain_60d"].corr(panel_eda["sm_rootzone"])),
        "pearson_rain60_sm_surface": float(panel_eda["rain_60d"].corr(panel_eda["sm_surface"])),
        "pearson_vpd_sm_rootzone": float(panel_eda["vpd_kpa"].corr(panel_eda["sm_rootzone"])),
        "pearson_vpd_sm_surface": float(panel_eda["vpd_kpa"].corr(panel_eda["sm_surface"])),
        "pearson_temporal_anom_rain60_sm_rootzone": float(
            panel_eda["rain_60d_tanom_eda"].corr(panel_eda["sm_rootzone_tanom_eda"])
        ),
        "pearson_temporal_anom_rain60_sm_surface": float(
            panel_eda["rain_60d_tanom_eda"].corr(panel_eda["sm_surface_tanom_eda"])
        ),
        "pearson_temporal_anom_vpd_sm_rootzone": float(
            panel_eda["vpd_kpa_tanom_eda"].corr(panel_eda["sm_rootzone_tanom_eda"])
        ),
        "pearson_temporal_anom_vpd_sm_surface": float(
            panel_eda["vpd_kpa_tanom_eda"].corr(panel_eda["sm_surface_tanom_eda"])
        ),
    }

    def _evaluate_target_subset(sub_df: pd.DataFrame, suffix: str) -> dict[str, dict[str, float]]:
        sub_dry = sub_df.loc[sub_df["month"].isin([6, 7, 8, 9, 10])].copy()
        out_cmp: dict[str, dict[str, float]] = {}
        for tcol in ("sm_rootzone", "sm_surface"):
            anom_col = f"{tcol}_anom_eda"
            zgrid_col = f"{tcol}_zgrid_eda"
            p_all = float(sub_df[anom_col].corr(sub_df["viirs_hotspot_count"]))
            p_log = float(sub_df[anom_col].corr(sub_df["log1p_viirs"]))
            s_all = float(stats.spearmanr(sub_df[anom_col], sub_df["viirs_hotspot_count"]).statistic)
            p_dry_log = float(sub_dry[anom_col].corr(sub_dry["log1p_viirs"]))
            s_dry = float(stats.spearmanr(sub_dry[anom_col], sub_dry["viirs_hotspot_count"]).statistic)
            p_zgrid_log = float(sub_df[zgrid_col].corr(sub_df["log1p_viirs"]))
            s_zgrid_all = float(stats.spearmanr(sub_df[zgrid_col], sub_df["viirs_hotspot_count"]).statistic)
            wm_cap20_all = _compute_within_month_capture_at_20(sub_df, anom_col)
            wm_cap20_dry = _compute_within_month_capture_at_20(sub_dry, anom_col)
            pooled_cap20_anom = _compute_pooled_capture_at_20(sub_df, anom_col)
            pooled_cap20_zgrid = _compute_pooled_capture_at_20(sub_df, zgrid_col)
            pooled_cap20_zgrid_dry = _compute_pooled_capture_at_20(sub_dry, zgrid_col)
            wm_cap20_zgrid_all = _compute_within_month_capture_at_20(sub_df, zgrid_col)
            out_cmp[tcol] = {
                f"pearson_anom_vs_viirs_{suffix}": p_all,
                f"pearson_anom_vs_log1p_viirs_{suffix}": p_log,
                f"spearman_anom_vs_viirs_{suffix}": s_all,
                f"pearson_anom_vs_log1p_viirs_dry_{suffix}": p_dry_log,
                f"spearman_anom_vs_viirs_dry_{suffix}": s_dry,
                f"pearson_zgrid_vs_log1p_viirs_{suffix}": p_zgrid_log,
                f"spearman_zgrid_vs_viirs_{suffix}": s_zgrid_all,
                f"obs_viirs_capture_at_20pct_{suffix}": wm_cap20_all,
                f"obs_viirs_lift_at_20pct_{suffix}": wm_cap20_all / 0.20,
                f"obs_viirs_capture_at_20pct_dry_{suffix}": wm_cap20_dry,
                f"obs_viirs_lift_at_20pct_dry_{suffix}": wm_cap20_dry / 0.20,
                f"obs_viirs_within_month_capture_at_20pct_anom_{suffix}": wm_cap20_all,
                f"obs_viirs_within_month_lift_at_20pct_anom_{suffix}": wm_cap20_all / 0.20,
                f"obs_viirs_within_month_capture_at_20pct_zgrid_{suffix}": wm_cap20_zgrid_all,
                f"obs_viirs_within_month_lift_at_20pct_zgrid_{suffix}": wm_cap20_zgrid_all / 0.20,
                f"obs_viirs_pooled_capture_at_20pct_anom_{suffix}": pooled_cap20_anom,
                f"obs_viirs_pooled_lift_at_20pct_anom_{suffix}": pooled_cap20_anom / 0.20,
                f"obs_viirs_pooled_capture_at_20pct_zgrid_{suffix}": pooled_cap20_zgrid,
                f"obs_viirs_pooled_lift_at_20pct_zgrid_{suffix}": pooled_cap20_zgrid / 0.20,
                f"obs_viirs_pooled_capture_at_20pct_zgrid_dry_{suffix}": pooled_cap20_zgrid_dry,
                f"obs_viirs_pooled_lift_at_20pct_zgrid_dry_{suffix}": pooled_cap20_zgrid_dry / 0.20,
            }
        return out_cmp

    # Strict pre-test target selection audit (2015-2018 only, zero peeking into 2019-2025 test folds!)
    pretest_df = panel.loc[panel["year"].isin([2015, 2016, 2017, 2018])].copy()
    pretest_df["sm_rootzone_anom_eda"] = _compute_observed_anomaly_for_eda(pretest_df, "sm_rootzone")
    pretest_df["sm_surface_anom_eda"] = _compute_observed_anomaly_for_eda(pretest_df, "sm_surface")
    pretest_df["sm_rootzone_zgrid_eda"] = _compute_grid_zscore(pretest_df, "sm_rootzone")
    pretest_df["sm_surface_zgrid_eda"] = _compute_grid_zscore(pretest_df, "sm_surface")
    pretest_df["log1p_viirs"] = np.log1p(pretest_df["viirs_hotspot_count"].astype(np.float64))
    target_comparison_pretest = _evaluate_target_subset(pretest_df, "2015_2018")

    # Secondary diagnostic reference on extreme dry years 2019 & 2023 (NOT used for target selection!)
    extreme_dry = panel_eda.loc[panel_eda["year"].isin([2019, 2023])].copy()
    target_comparison = _evaluate_target_subset(extreme_dry, "2019_2023")

    # Hard hydrological sanity gate (DATA_PIPELINE.md Section 2.C.3)
    if sanity["pearson_rain60_sm_rootzone"] <= 0 or sanity["pearson_rain60_sm_surface"] <= 0:
        raise RuntimeError(f"Hydrological sanity check FAILED (rain vs SM <= 0): {sanity}")
    if sanity["pearson_vpd_sm_rootzone"] >= 0 or sanity["pearson_vpd_sm_surface"] >= 0:
        raise RuntimeError(f"Hydrological sanity check FAILED (VPD vs SM >= 0): {sanity}")
    if (
        target_comparison_pretest["sm_rootzone"]["spearman_anom_vs_viirs_2015_2018"] >= 0
        or target_comparison_pretest["sm_surface"]["spearman_anom_vs_viirs_2015_2018"] >= 0
    ):
        raise RuntimeError(
            f"Hydrological sanity check FAILED (pre-test SM_anom vs VIIRS >= 0): {target_comparison_pretest}"
        )

    # Leak-free empirical target lock: select strictly from pre-test period 2015-2018 (Super El Nino 2015)
    rz_score = abs(
        target_comparison_pretest["sm_rootzone"]["spearman_anom_vs_viirs_dry_2015_2018"]
    ) + abs(
        target_comparison_pretest["sm_rootzone"]["pearson_anom_vs_log1p_viirs_dry_2015_2018"]
    )
    sf_score = abs(
        target_comparison_pretest["sm_surface"]["spearman_anom_vs_viirs_dry_2015_2018"]
    ) + abs(
        target_comparison_pretest["sm_surface"]["pearson_anom_vs_log1p_viirs_dry_2015_2018"]
    )
    recommended_target = "sm_rootzone" if rz_score >= sf_score else "sm_surface"

    # Neighbor graph degree audit (explicitly count isolated degree-0 grids)
    neighbors_path = PROCESSED_DATA_DIR / "grid_neighbors.parquet"
    neighbor_audit: dict[str, object] = {}
    if neighbors_path.is_file():
        nb_df = pd.read_parquet(neighbors_path)
        deg = nb_df.groupby("grid_id").size()
        all_gids = set(panel["grid_id"].astype(str).unique())
        connected_gids = set(deg.index.astype(str))
        isolated = sorted(all_gids - connected_gids)
        neighbor_audit = {
            "total_directed_edges": int(len(nb_df)),
            "connected_grids": int(len(connected_gids)),
            "isolated_zero_neighbor_grids": isolated,
            "n_isolated_grids": int(len(isolated)),
            "mean_degree_all_grids": float(len(nb_df) / len(all_gids)),
            "mean_degree_connected_grids": float(deg.mean()),
        }

    # Annual hotspot summary for transparency
    annual_hs = (
        panel.groupby("year")["viirs_hotspot_count"]
        .sum()
        .astype(int)
        .to_dict()
    )
    annual_hs_str = {str(k): int(v) for k, v in annual_hs.items()}

    audit_payload = {
        "panel_rows": int(len(panel)),
        "n_grids": int(panel["grid_id"].nunique()),
        "n_months": int(panel["year_month"].nunique()),
        "start_month": str(panel_start.date()),
        "end_month": str(panel_end.date()),
        "dropped_grids_gt_10pct_missing": dropped_grids,
        "cleaning_counts": cleaning_counts,
        "viirs_aggregation_stats": viirs_stats,
        "annual_peat_grid_viirs_hotspots": annual_hs_str,
        "hydrological_sanity_checks": sanity,
        "metric_definitions": {
            "anom": "Calendar-month z-score per (grid_id, month); removes seasonal cycle.",
            "zgrid": "Grid-level z-score per grid_id; preserves dry-vs-wet seasonal cycle.",
            "within_month_capture": "Pure spatial ranking: top-20% driest grids selected separately inside each month.",
            "pooled_capture": "Spatio-temporal ranking: top-20% driest grid-months selected pooled across all months in 2019 & 2023.",
        },
        "neighbor_graph_audit": neighbor_audit,
        "target_selection_basis": "pretest_2015_2018_only (zero peeking into 2019-2025 test folds)",
        "target_comparison_pretest_2015_2018": target_comparison_pretest,
        "target_comparison_2019_2023": target_comparison,
        "recommended_primary_target": recommended_target,
    }
    (METRICS_DIR / "target_selection_audit.json").write_text(
        json.dumps(audit_payload, indent=2), encoding="utf-8"
    )

    print("[5/5] Hydrological Sanity Check PASSED:")
    for k, v in sanity.items():
        print(f"      {k}: {v:+.4f}")
    print("      Target comparison on extreme dry years 2019 & 2023:")
    for tcol, vals in target_comparison.items():
        print(
            f"        - {tcol}: pearson(log1p_viirs, dry)={vals['pearson_anom_vs_log1p_viirs_dry_2019_2023']:+.4f} | "
            f"spearman(dry)={vals['spearman_anom_vs_viirs_dry_2019_2023']:+.4f} | "
            f"obs_Capture@20%(dry)={vals['obs_viirs_capture_at_20pct_dry_2019_2023']*100:.1f}% "
            f"(Lift={vals['obs_viirs_lift_at_20pct_dry_2019_2023']:.2f}x)"
        )
    print(f"      Empirical recommended primary target: {recommended_target}")
    print(f"      Annual peat-grid VIIRS hotspots (n+h): {annual_hs_str}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
