"""Extended Horizon (h=1..12) Predictability Wall & Atmospheric Feature Ablation Experiment.

Isolated on branch `exp/horizon-12-atmo-ablation` (leaving `main` and `exp/model-2026-blind-2027`
untouched). Tests three core questions using 100% real open satellite/climate data:
  1. Predictability Wall & SPB Diagnostics: How does Forecast Skill (SS_clim, R2, PR-AUC) decay
     across h=1..12 on Expanding Window OOF (2019, 2021, 2023, 2025) and Blind 2026, how much of
     h >= 5 collapse is Spring Predictability Barrier (origin-month x lead-time heatmap) vs
     small-sample overfitting (`Baseline_27` vs `Baseline_27_StrongReg`)?
  2. Atmospheric & Ocean-Lead Ablation: Do ERA5-Land wind (u10/v10), solar/thermal cloud-radiation
     proxies (ssrd/strd), surface pressure, potential evaporation (strict upward-flux sign
     `-min(pev_m, 0) * 1000`), runoff, plus NOAA CPC SOI and ENSO growth/decay velocity improve
     or destabilize h=1..12 forecasts?
  3. Forced 12-Month Prospective 2027 Trajectory (2026-12 .. 2027-11): Extends through the full
     2027 dry season under uniform train-median DMI imputation with explicit empirical trust-zone
     disclaimers (h >= 5 is strictly experimental, NOT an operational drought warning).

Audit hardening applied:
- Fixed ERA5-Land `pev_mm` physics sign bug (`-np.minimum(pev_m, 0.0) * 1000.0` instead of `np.abs`).
- Tightened `_prepare_h12_fold` climatology & training cutoff to `origin_cutoff = test_start - h`
  months (zero post-origin climatology leakage across all h=1..12) + fallback in atmo anomalies.
- Added uniform train-median DMI imputation, train-calibrated residual probabilities, Moving-Block
  Bootstrap 95% CI, `Baseline_27_StrongReg` overfitting control, and origin x lead SPB heatmap.
"""

from __future__ import annotations

import argparse
import importlib
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import ee
import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import yaml
from xgboost import XGBRegressor

matplotlib.use("Agg")

from src.config import (
    INTERIM_DATA_DIR,
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
    crs_to_gee_wkt,
    get_gee_project_id,
    load_project_config,
)
from src.metrics_utils import (
    compute_extreme_dry_classification_metrics,
    compute_regression_metrics,
    enforce_non_crossing_quantiles,
    gaussian_exceedance_prob,
)

gee_mod = importlib.import_module("src.02_gee_extract")
features_mod = importlib.import_module("src.04_features")
train_mod = importlib.import_module("src.05_train_evaluate")
blind2026_mod = importlib.import_module("src.07_blind_test_2026")

BASELINE_27: list[str] = list(features_mod.FEATURE_COLUMNS)
DMI_COLUMNS: tuple[str, ...] = ("dmi", "dmi_lag1", "dmi_lag2")

ATMO_EXTRA_FEATURES: list[str] = [
    "u10_ms",
    "v10_ms",
    "wind_speed_10m",
    "ssrd_mj",
    "strd_mj",
    "sp_hpa",
    "pev_mm",
    "runoff_mm",
    "u10_anom",
    "ssrd_anom",
]

OCEAN_VELOCITY_EXTRA_FEATURES: list[str] = [
    "soi",
    "soi_lag1",
    "soi_lag2",
    "soi_3m_mean",
    "soi_delta_3m",
    "oni_delta_3m",
    "oni_delta_6m",
]

FEATURE_SETS: dict[str, list[str]] = {
    "Baseline_27": BASELINE_27,
    "Baseline_27_StrongReg": BASELINE_27,
    "Plus_Wind_Cloud_Atmo": BASELINE_27 + ATMO_EXTRA_FEATURES,
    "Plus_Atmo_ENSO_Velocity": BASELINE_27 + ATMO_EXTRA_FEATURES + OCEAN_VELOCITY_EXTRA_FEATURES,
}

ERA5_ATMO_BANDS: list[str] = [
    "u_component_of_wind_10m",
    "v_component_of_wind_10m",
    "surface_solar_radiation_downwards_sum",
    "surface_thermal_radiation_downwards_sum",
    "surface_pressure",
    "potential_evaporation_sum",
    "total_evaporation_sum",
    "runoff_sum",
]

CACHE_DIR = INTERIM_DATA_DIR / "h12_atmo"
OUT_DIR = OUTPUTS_DIR / "h12_ablation"
NOAA_SOI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/soi"


def compute_pev_mm(pev_m: pd.Series | np.ndarray) -> np.ndarray:
    """Convert ERA5-Land potential_evaporation_sum (m) to positive evaporative demand (mm).

    Per ECMWF ERA5-Land sign convention, upward evaporation is negative and downward condensation
    is positive. Clipping positive condensation to zero avoids inverting condensation into demand.
    """
    arr = np.asarray(pev_m, dtype=np.float64)
    return (-np.minimum(arr, 0.0) * 1000.0).astype(np.float32)


def _make_xgb_strong_reg(random_seed: int) -> XGBRegressor:
    """Heavily regularized shallow XGBoost control to separate overfitting from SPB at h >= 5."""
    return XGBRegressor(
        n_estimators=160,
        max_depth=2,
        learning_rate=0.025,
        subsample=0.70,
        colsample_bytree=0.70,
        min_child_weight=80,
        reg_alpha=5.0,
        reg_lambda=30.0,
        objective="reg:squarederror",
        tree_method="hist",
        random_state=random_seed,
        n_jobs=-1,
    )


def _make_model_for_regime(regime: str, random_seed: int) -> XGBRegressor:
    if regime == "Baseline_27_StrongReg":
        return _make_xgb_strong_reg(random_seed)
    return train_mod._make_xgb_mse(random_seed)


def _conformal_qhat(y_true: np.ndarray, q_low: np.ndarray, q_high: np.ndarray, alpha: float = 0.20) -> float:
    scores = np.maximum(q_low - y_true, y_true - q_high)
    n = len(scores)
    if n == 0:
        return 0.0
    level = min(1.0, ((1.0 - alpha) * (n + 1)) / n)
    return float(np.quantile(scores, level, method="higher"))


def _impute_dmi_uniform(
    tr_df: pd.DataFrame, te_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Uniformly impute missing DMI columns using strictly train-set observed medians."""
    tr_out = tr_df.copy()
    te_out = te_df.copy()
    for col in DMI_COLUMNS:
        med = float(tr_out[col].dropna().median())
        tr_out[col] = tr_out[col].fillna(med).astype(np.float32)
        te_out[col] = te_out[col].fillna(med).astype(np.float32)
    return tr_out, te_out


def _estimate_sigma_cal(
    tr_df: pd.DataFrame,
    cols: list[str],
    regime: str,
    random_seed: int,
) -> float:
    """Estimate fair out-of-sample residual std strictly inside tr_df via chronological 80/20 split."""
    months = np.sort(tr_df["target_year_month"].unique())
    if len(months) < 10:
        return float(max(np.std(tr_df["target_sm_anom"].to_numpy(dtype=np.float64)), 0.15))

    split_idx = max(6, int(round(len(months) * 0.80)))
    split_ym = pd.Timestamp(months[split_idx])
    sub_tr = tr_df.loc[tr_df["target_year_month"] < split_ym]
    sub_va = tr_df.loc[tr_df["target_year_month"] >= split_ym]
    if sub_tr.empty or sub_va.empty:
        return float(max(np.std(tr_df["target_sm_anom"].to_numpy(dtype=np.float64)), 0.15))

    if regime == "Persistence":
        resid = (
            sub_va["target_sm_anom"].to_numpy(dtype=np.float64)
            - sub_va["sm_anom_lag0"].to_numpy(dtype=np.float64)
        )
        return float(max(np.sqrt(np.mean(resid**2)), 0.15))

    mdl = _make_model_for_regime(regime, random_seed)
    mdl.fit(
        sub_tr[cols].to_numpy(dtype=np.float32),
        sub_tr["target_sm_anom"].to_numpy(dtype=np.float64),
    )
    resid = (
        sub_va["target_sm_anom"].to_numpy(dtype=np.float64)
        - mdl.predict(sub_va[cols].to_numpy(dtype=np.float32)).astype(np.float64)
    )
    return float(max(np.sqrt(np.mean(resid**2)), 0.15))


def _crosses_spring_barrier(origin_month: int, horizon: int) -> bool:
    """Return True if the lead path (origin_month+1 .. origin_month+horizon) traverses Mar-May."""
    traversed = {((origin_month - 1 + step) % 12) + 1 for step in range(1, horizon + 1)}
    return bool(traversed.intersection({3, 4, 5}))


def _extract_era5_atmo_month(
    ym: pd.Timestamp,
    grid_fc: ee.FeatureCollection,
    crs_wkt: str,
) -> pd.DataFrame:
    start_str = ym.strftime("%Y-%m-%d")
    end_str = (ym + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d")
    ic = (
        ee.ImageCollection(gee_mod.ERA5_ASSET_ID)
        .filterDate(start_str, end_str)
        .select(ERA5_ATMO_BANDS)
    )
    if int(ic.size().getInfo()) == 0:
        raise RuntimeError(f"ERA5-Land atmospheric bands returned 0 images for {start_str}")

    reduced = ic.mean().reduceRegions(
        collection=grid_fc,
        reducer=ee.Reducer.mean(),
        scale=11132,
        crs=crs_wkt,
    )
    info = gee_mod._fetch_fc_with_retry(reduced, label=f"ERA5_ATMO {start_str}")
    rows = []
    for feat in info["features"]:
        props = feat["properties"]
        rows.append(
            {
                "grid_id": str(props["grid_id"]),
                "year_month": start_str,
                "u10_ms": props.get("u_component_of_wind_10m"),
                "v10_ms": props.get("v_component_of_wind_10m"),
                "ssrd_j": props.get("surface_solar_radiation_downwards_sum"),
                "strd_j": props.get("surface_thermal_radiation_downwards_sum"),
                "sp_pa": props.get("surface_pressure"),
                "pev_m": props.get("potential_evaporation_sum"),
                "evap_m": props.get("total_evaporation_sum"),
                "runoff_m": props.get("runoff_sum"),
            }
        )
    return pd.DataFrame(rows)


def load_or_extract_era5_atmo(cfg: dict[str, Any]) -> pd.DataFrame:
    """Load cached ERA5-Land wind/radiation/pressure/evap CSV or extract real data from GEE."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_csv = CACHE_DIR / "gee_era5land_atmo.csv"
    if cache_csv.is_file() and cache_csv.stat().st_size > 100_000:
        df = pd.read_csv(cache_csv)
        df["year_month"] = pd.to_datetime(df["year_month"])
        print(f"[1/5] Loaded cached ERA5-Land atmospheric CSV: {len(df):,} rows ({df['year_month'].min().date()}..{df['year_month'].max().date()})")
        return df

    project_id = get_gee_project_id()
    if not project_id:
        raise RuntimeError("GEE_PROJECT_ID is not configured in .env; cannot extract ERA5-Land atmospheric bands.")
    ee.Initialize(project=project_id)

    equal_area_crs = cfg["spatial"]["equal_area_crs"]
    crs_wkt = crs_to_gee_wkt(equal_area_crs)
    master_grid = gpd.read_file(PROCESSED_DATA_DIR / "master_grid.gpkg").to_crs(equal_area_crs)
    grid_fc = gee_mod._build_ee_grid_fc(master_grid)

    months = list(pd.date_range(start="2015-01-01", end="2026-11-01", freq="MS"))
    print(f"[1/5] Extracting 8 real ERA5-Land wind/cloud-radiation/pressure bands via GEE ({len(months)} months, 6 workers)...")
    parts: list[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(_extract_era5_atmo_month, ym, grid_fc, crs_wkt): ym for ym in months}
        done = 0
        for fut in as_completed(futs):
            ym = futs[fut]
            parts.append(fut.result())
            done += 1
            if done % 24 == 0 or done == len(months):
                print(f"      ERA5-Land atmo progress: {done}/{len(months)} months (latest={ym.strftime('%Y-%m')})")

    df = pd.concat(parts, ignore_index=True)
    df["year_month"] = pd.to_datetime(df["year_month"])
    df = df.sort_values(["grid_id", "year_month"]).reset_index(drop=True)
    df.to_csv(cache_csv, index=False)
    print(f"      Saved {cache_csv} | rows={len(df):,} | missing_u10={df['u10_ms'].isna().mean()*100:.3f}%")
    return df


def load_or_download_noaa_soi() -> pd.DataFrame:
    """Download and parse real NOAA CPC Standardized SOI (fixed-width Fortran 6.1 format)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_csv = CACHE_DIR / "noaa_soi.csv"
    if cache_csv.is_file() and cache_csv.stat().st_size > 500:
        df = pd.read_csv(cache_csv)
        df["year_month"] = pd.to_datetime(df["year_month"])
        print(f"[2/5] Loaded cached NOAA CPC Standardized SOI: {len(df)} months ({df['year_month'].min().date()}..{df['year_month'].max().date()})")
        return df

    resp = requests.get(NOAA_SOI_URL, timeout=30)
    resp.raise_for_status()
    lines = resp.text.splitlines()

    start_idx = None
    for i, line in enumerate(lines):
        if "STANDARDIZED" in line.upper() and "DATA" in line.upper():
            start_idx = i
            break
    if start_idx is None:
        raise RuntimeError("Could not locate STANDARDIZED DATA section in NOAA CPC SOI file.")

    rows: list[dict[str, object]] = []
    for line in lines[start_idx + 1 :]:
        if len(line) < 10:
            continue
        yr_str = line[:4].strip()
        if not (yr_str.isdigit() and len(yr_str) == 4):
            continue
        yr = int(yr_str)
        if yr < 2013 or yr > 2027:
            continue
        for m in range(1, 13):
            chunk = line[4 + (m - 1) * 6 : 4 + m * 6].strip()
            if not chunk:
                continue
            val = float(chunk)
            if val <= -900.0:
                continue
            rows.append({"year_month": pd.Timestamp(year=yr, month=m, day=1), "soi": val})

    df = pd.DataFrame(rows).sort_values("year_month").reset_index(drop=True)
    if df.empty or df["year_month"].max() < pd.Timestamp("2026-11-01"):
        raise RuntimeError(f"NOAA SOI parsed incomplete range: max={df['year_month'].max() if not df.empty else None}")
    df.to_csv(cache_csv, index=False)
    print(f"[2/5] Downloaded real NOAA CPC Standardized SOI: {len(df)} months ({df['year_month'].min().date()}..{df['year_month'].max().date()})")
    return df


def build_augmented_panel(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge base 2015-04..2026-11 Kalteng panel with real ERA5-Land atmo & NOAA SOI features."""
    target_col = cfg["target"]["column"]
    panel_ext = blind2026_mod.build_extended_panel_through_2026(cfg)
    neighbors = pd.read_parquet(PROCESSED_DATA_DIR / "grid_neighbors.parquet")
    base_panel = features_mod.add_causal_base_features(panel_ext, neighbors, target_col=target_col)

    atmo = load_or_extract_era5_atmo(cfg)
    atmo["wind_speed_10m"] = np.sqrt(atmo["u10_ms"] ** 2 + atmo["v10_ms"] ** 2).astype(np.float32)
    atmo["ssrd_mj"] = (atmo["ssrd_j"] / 1e6).astype(np.float32)
    atmo["strd_mj"] = (atmo["strd_j"] / 1e6).astype(np.float32)
    atmo["sp_hpa"] = (atmo["sp_pa"] / 100.0).astype(np.float32)
    atmo["pev_mm"] = compute_pev_mm(atmo["pev_m"])
    atmo["runoff_mm"] = (np.maximum(atmo["runoff_m"], 0.0) * 1000.0).astype(np.float32)

    # Gap-free monthly calendar reindexing before causal lags/rolling windows
    soi = load_or_download_noaa_soi().sort_values("year_month").drop_duplicates("year_month")
    full_soi_idx = pd.date_range(soi["year_month"].min(), soi["year_month"].max(), freq="MS")
    soi = soi.set_index("year_month").reindex(full_soi_idx).rename_axis("year_month").reset_index()
    soi["soi_lag1"] = soi["soi"].shift(1).astype(np.float32)
    soi["soi_lag2"] = soi["soi"].shift(2).astype(np.float32)
    soi["soi_3m_mean"] = soi["soi"].rolling(3, min_periods=3).mean().astype(np.float32)
    soi["soi_delta_3m"] = (soi["soi"] - soi["soi"].shift(3)).astype(np.float32)

    # Causal ONI 3m & 6m velocity computed strictly on gap-free monthly ONI series (<= t)
    oni_series = (
        base_panel[["year_month", "oni"]]
        .drop_duplicates("year_month")
        .sort_values("year_month")
    )
    full_oni_idx = pd.date_range(oni_series["year_month"].min(), oni_series["year_month"].max(), freq="MS")
    oni_series = oni_series.set_index("year_month").reindex(full_oni_idx).rename_axis("year_month").reset_index()
    oni_series["oni_delta_3m"] = (oni_series["oni"] - oni_series["oni"].shift(3)).astype(np.float32)
    oni_series["oni_delta_6m"] = (oni_series["oni"] - oni_series["oni"].shift(6)).astype(np.float32)

    panel = (
        base_panel.merge(
            atmo[
                [
                    "grid_id",
                    "year_month",
                    "u10_ms",
                    "v10_ms",
                    "wind_speed_10m",
                    "ssrd_mj",
                    "strd_mj",
                    "sp_hpa",
                    "pev_mm",
                    "runoff_mm",
                ]
            ],
            on=["grid_id", "year_month"],
            how="left",
            validate="one_to_one",
        )
        .merge(
            soi[["year_month", "soi", "soi_lag1", "soi_lag2", "soi_3m_mean", "soi_delta_3m"]],
            on="year_month",
            how="left",
            validate="many_to_one",
        )
        .merge(
            oni_series[["year_month", "oni_delta_3m", "oni_delta_6m"]],
            on="year_month",
            how="left",
            validate="many_to_one",
        )
    )

    for col in ("u10_ms", "v10_ms", "wind_speed_10m", "ssrd_mj", "strd_mj", "sp_hpa", "pev_mm", "runoff_mm", "soi"):
        miss = float(panel[col].isna().mean())
        if miss > 0.01:
            raise RuntimeError(f"Unexpected missingness ({miss*100:.2f}%) in augmented feature {col}")
    return panel.sort_values(["grid_id", "year_month"]).reset_index(drop=True), neighbors


def _attach_fold_safe_atmo_anomalies(
    train_panel: pd.DataFrame,
    scope_panel: pd.DataFrame,
) -> pd.DataFrame:
    """Compute fold-safe deseasonalized anomalies for u10_ms and ssrd_mj fitted strictly on train.

    Includes calendar-month fallback means and global fallback stds so unseen (grid_id, month)
    pairs never silently turn into NaN.
    """
    out = scope_panel.copy()
    for col, out_col, min_sd in (("u10_ms", "u10_anom", 0.25), ("ssrd_mj", "ssrd_anom", 10.0)):
        mu_gm = train_panel.groupby(["grid_id", "month"], as_index=False)[col].agg(_mu="mean")
        mu_m_fb = train_panel.groupby("month", as_index=False)[col].agg(_mu_fb="mean")
        mu_glob = float(train_panel[col].mean())
        sd_g = train_panel.groupby("grid_id", as_index=False)[col].agg(_sd="std")
        sd_glob = float(max(train_panel[col].std(), min_sd))

        lk = (
            out[["grid_id", "month", col]]
            .merge(mu_gm, on=["grid_id", "month"], how="left")
            .merge(mu_m_fb, on="month", how="left")
            .merge(sd_g, on="grid_id", how="left")
        )
        mu = lk["_mu"].fillna(lk["_mu_fb"]).fillna(mu_glob)
        sd = lk["_sd"].fillna(sd_glob).clip(lower=min_sd)
        out[out_col] = ((lk[col] - mu) / sd).astype(np.float32).to_numpy()
    return out


def _prepare_h12_fold(
    panel: pd.DataFrame,
    neighbors: pd.DataFrame,
    *,
    test_year: int,
    horizon: int,
    target_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame, Any]:
    """Origin-causal leak-free Expanding Window split supporting arbitrary horizon h=1..12.

    Enforces `origin_cutoff = test_start - h months` for BOTH FoldSafeClimatology/atmo anomaly
    fitting and training target rows so zero post-origin observations leak into features at h >= 2.
    """
    test_start = pd.Timestamp(year=test_year, month=1, day=1)
    test_end = pd.Timestamp(year=test_year, month=12, day=1)
    origin_cutoff = test_start - pd.DateOffset(months=horizon)

    clim_fit_df = panel.loc[panel["year_month"] <= origin_cutoff].copy()
    if clim_fit_df.empty:
        raise ValueError(f"Empty clim_fit_df at test_year={test_year}, h={horizon}")
    clim = features_mod.FoldSafeClimatology.fit(clim_fit_df, target_col=target_col)

    scope_panel = panel.loc[panel["year_month"] <= test_end].copy()
    scope_panel = _attach_fold_safe_atmo_anomalies(clim_fit_df, scope_panel)
    transformed = clim.transform_panel(scope_panel, neighbors)
    supervised = features_mod.build_direct_horizon_table(transformed, horizon=horizon, target_col=target_col)

    train_df = supervised.loc[
        (supervised["year_month"] <= origin_cutoff) & (supervised["target_year_month"] <= origin_cutoff)
    ].reset_index(drop=True)
    test_df = supervised.loc[
        (supervised["target_year_month"] >= test_start) & (supervised["target_year_month"] <= test_end)
    ].reset_index(drop=True)

    if train_df.empty or train_df["target_year_month"].max() > origin_cutoff:
        raise AssertionError(f"Origin-causal embargo violation at test_year={test_year}, h={horizon}")
    return train_df, test_df, clim


def _reconstruct_future_raw(
    pred_anom: np.ndarray,
    grid_ids: pd.Series,
    target_month: int,
    clim: Any,
) -> np.ndarray:
    lookup = (
        pd.DataFrame({"grid_id": grid_ids.to_numpy(), "month": int(target_month)})
        .merge(clim.sm_grid_month, on=["grid_id", "month"], how="left")
        .merge(clim.sm_grid_std, on="grid_id", how="left")
        .merge(clim.sm_month_fallback, on="month", how="left")
    )
    mu = lookup["sm_clim_mean"].fillna(lookup["sm_fb_mean"]).to_numpy(dtype=np.float64)
    sd = lookup["sm_clim_std"].fillna(clim.sm_global_std_fallback).clip(lower=0.02).to_numpy(dtype=np.float64)
    return np.clip(pred_anom * sd + mu, 0.0, 1.0)


def _plot_h12_ablation(
    oof_df: pd.DataFrame,
    blind26_df: pd.DataFrame,
    obs_2026_df: pd.DataFrame,
    fc12_summary: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render 300 DPI 3-panel Predictability Wall (h=1..12), Ablation Delta, & 2027 Forced Forecast."""
    fig = plt.figure(figsize=(14.6, 9.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.12])

    palette = {
        "Baseline_27": ("#d7191c", "o", "-"),
        "Baseline_27_StrongReg": ("#6a3d9a", "D", "-"),
        "Plus_Wind_Cloud_Atmo": ("#fdae61", "^", "--"),
        "Plus_Atmo_ENSO_Velocity": ("#1b9e77", "s", "-."),
        "Persistence": ("#2b83ba", "x", ":"),
    }
    labels = {
        "Baseline_27": "Baseline 27 (depth=4)",
        "Baseline_27_StrongReg": "Baseline 27 Strong-Reg Control (depth=2)",
        "Plus_Wind_Cloud_Atmo": "+ Wind, Cloud Radiation, Pressure, PEV (37)",
        "Plus_Atmo_ENSO_Velocity": "+ Atmo + SOI & ENSO Velocity (44)",
        "Persistence": "Persistence Baseline",
    }

    # Panel (a): Predictability Wall SS_clim across h=1..12 (OOF 2019, 2021, 2023, 2025)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axvspan(4.5, 12.4, color="#fde0dd", alpha=0.38, label="Experimental Zone (h >= 5, Beyond SPB)")
    ax1.axhline(0.0, color="#222222", lw=1.2, ls="--")
    for regime in (
        "Baseline_27",
        "Baseline_27_StrongReg",
        "Plus_Wind_Cloud_Atmo",
        "Plus_Atmo_ENSO_Velocity",
        "Persistence",
    ):
        sub = oof_df.loc[oof_df["feature_set"] == regime].sort_values("horizon")
        if sub.empty:
            continue
        c, mk, ls = palette[regime]
        ax1.plot(sub["horizon"], sub["ss_climatology"], color=c, marker=mk, ls=ls, lw=1.9, label=labels[regime])
    ax1.set_xticks(range(1, 13))
    ax1.set_xlim(0.7, 12.4)
    ymin = min(-1.15, float(oof_df["ss_climatology"].min()) - 0.12)
    ax1.set_ylim(ymin, 0.85)
    ax1.set_xlabel("Forecast Lead Time h (Months Ahead)")
    ax1.set_ylabel("Forecast Skill Score vs Climatology (SS_clim)")
    ax1.set_title("(a) 12-Month Predictability Wall & Overfitting Control (Origin-Causal OOF)")
    ax1.grid(alpha=0.25, ls=":")
    ax1.legend(loc="upper right", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.95)

    # Panel (b): Feature Ablation Delta SS_clim vs Baseline_27 across h=1..12
    ax2 = fig.add_subplot(gs[0, 1])
    base_oof = oof_df.loc[oof_df["feature_set"] == "Baseline_27"].set_index("horizon")["ss_climatology"]
    base_26 = blind26_df.loc[blind26_df["feature_set"] == "Baseline_27"].set_index("horizon")["ss_climatology"]
    hs = np.arange(1, 13)
    w = 0.27
    d_atmo = oof_df.loc[oof_df["feature_set"] == "Plus_Wind_Cloud_Atmo"].set_index("horizon")["ss_climatology"] - base_oof
    d_vel = oof_df.loc[oof_df["feature_set"] == "Plus_Atmo_ENSO_Velocity"].set_index("horizon")["ss_climatology"] - base_oof
    d_vel26 = blind26_df.loc[blind26_df["feature_set"] == "Plus_Atmo_ENSO_Velocity"].set_index("horizon")["ss_climatology"] - base_26

    ax2.axhline(0.0, color="#222222", lw=1.1, ls="--")
    ax2.bar(hs - w, d_atmo.reindex(hs), width=w, color="#fdae61", edgecolor="#8c510a", label="OOF Delta: + Wind/Cloud/Atmo vs Baseline")
    ax2.bar(hs, d_vel.reindex(hs), width=w, color="#1b9e77", edgecolor="#0d5c45", label="OOF Delta: + Atmo + SOI/ENSO Vel vs Baseline")
    ax2.bar(hs + w, d_vel26.reindex(hs), width=w, color="#7570b3", alpha=0.80, label="Blind 2026 Delta: + Atmo + SOI/ENSO Vel")
    ax2.set_xticks(hs)
    ax2.set_xlabel("Forecast Lead Time h (Months Ahead)")
    ax2.set_ylabel("Skill Change (Delta SS_clim; >0 Helps, <0 Adds Noise)")
    ax2.set_title("(b) Feature Ablation: Does Wind/Cloud/SOI Help or Add Noise?")
    ax2.grid(axis="y", alpha=0.25, ls=":")
    ax2.legend(loc="lower left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.94)

    # Panel (c): Forced 12-Month Prospective 2027 Trajectory (2026-12 .. 2027-11) with Disclaimer
    ax3 = fig.add_subplot(gs[1, :])
    obs_dates = pd.to_datetime(obs_2026_df["year_month"])
    fc_dates = pd.to_datetime(fc12_summary["forecast_target_month"])
    all_dates = list(obs_dates) + list(fc_dates)
    x_obs = np.arange(len(obs_dates))
    x_fc = np.arange(len(obs_dates), len(all_dates))
    x_bridge = np.concatenate(([x_obs[-1]], x_fc))

    ax3.axvspan(x_fc[0] - 0.5, x_fc[3] + 0.5, color="#e0f3db", alpha=0.35, label="Tested Operational/Watch Zone (h=1..4)")
    ax3.axvspan(x_fc[4] - 0.5, x_fc[-1] + 0.5, color="#fde0dd", alpha=0.42, label="DISCLAIMER: Experimental Zone (h=5..12, Beyond SPB)")
    ax3.axvline(x_obs[-1] + 0.5, color="#333333", ls=":", lw=1.3)

    ax3.fill_between(
        x_fc,
        fc12_summary["Baseline_27_cqr_q10_raw"],
        fc12_summary["Baseline_27_cqr_q90_raw"],
        color="#d7191c",
        alpha=0.14,
        label="Baseline 27 CQR 80% Uncertainty Band",
    )

    last_obs = float(obs_2026_df["sm_rootzone_mean"].iloc[-1])
    ax3.plot(x_obs, obs_2026_df["sm_rootzone_mean"], marker="o", lw=2.5, color="#111111", label="Observed SMAP L4 2026 (Super El Nino)")
    for regime, col, mk, ls in (
        ("Baseline_27", "#d7191c", "o", "-"),
        ("Plus_Wind_Cloud_Atmo", "#e66101", "^", "--"),
        ("Plus_Atmo_ENSO_Velocity", "#1b9e77", "s", "-."),
    ):
        y_br = np.concatenate(([last_obs], fc12_summary[f"{regime}_pred_raw"].to_numpy()))
        ax3.plot(x_bridge, y_br, marker=mk, lw=2.0, ls=ls, color=col, label=f"v2026 Forced 12m: {labels[regime]}")

    ax3.text(
        x_fc[7],
        0.795,
        "SCIENTIFIC DISCLAIMER (h=5..12): Crosses Spring Predictability Barrier & dry season 2027.\n"
        "High uncertainty & feature divergence; exploratory only (NOT an operational early warning).",
        ha="center",
        va="top",
        fontsize=8.0,
        fontweight="bold",
        color="#8b0000",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fff5f5", "edgecolor": "#d7191c", "alpha": 0.94},
    )

    ax3.set_xticks(np.arange(len(all_dates)))
    ax3.set_xticklabels([d.strftime("%b\n%y") for d in all_dates], fontsize=7.6)
    ax3.set_ylim(0.34, 0.82)
    ax3.set_ylabel("Provincial Mean Root-Zone SM (m3/m3)")
    ax3.set_title("(c) Forced 12-Month Trajectory Through End of 2027 Dry Season (Uniform DMI Imputation)")
    ax3.grid(alpha=0.25, ls=":")
    ax3.legend(loc="upper left", ncol=2, fontsize=7.1, frameon=True, facecolor="white", framealpha=0.95)

    fig.suptitle("Extended Horizon (h=1..12) Predictability Wall & Atmospheric Feature Ablation (Audited Origin-Causal)")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_spb_origin_target_heatmap(
    spb_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render 300 DPI 2-panel SPB diagnostic: Origin x Lead heatmap & Strong-Reg overfitting comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.8), constrained_layout=True, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel (a): Origin Month (1..12) x Forecast Lead Time (1..12) SS_clim heatmap for Baseline_27
    ax = axes[0]
    piv = (
        spb_df.loc[spb_df["feature_set"] == "Baseline_27"]
        .pivot(index="origin_month", columns="horizon", values="ss_climatology")
        .reindex(index=range(1, 13), columns=range(1, 13))
    )
    mat = piv.to_numpy(dtype=np.float64)
    im = ax.imshow(mat, cmap="RdBu", vmin=-1.0, vmax=1.0, aspect="auto")

    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    for i, om in enumerate(range(1, 13)):
        for j, h in enumerate(range(1, 13)):
            val = mat[i, j]
            if np.isfinite(val):
                txt_col = "white" if abs(val) > 0.52 else "#111111"
                ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=6.5, color=txt_col)
            # Mark cells whose lead trajectory crosses March-May (MAM) Spring Barrier with subtle border
            if _crosses_spring_barrier(om, h):
                rect = plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#222222", lw=0.75, ls=":")
                ax.add_patch(rect)

    cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label("Forecast Skill Score vs Climatology (SS_clim)")
    ax.set_xticks(range(12))
    ax.set_xticklabels([f"h={h}" for h in range(1, 13)], fontsize=8.0)
    ax.set_yticks(range(12))
    ax.set_yticklabels(month_names, fontsize=8.5)
    ax.set_xlabel("Forecast Lead Time h (Months Ahead)")
    ax.set_ylabel("Forecast Origin Month")
    ax.set_title("(a) Origin Month x Lead Time Skill Heatmap (Dotted Border = Crosses Mar-May SPB)")

    # Panel (b): Separating Small-Sample Overfitting from SPB (Standard depth=4 vs Strong-Reg depth=2)
    ax2 = axes[1]
    b_std = oof_df.loc[oof_df["feature_set"] == "Baseline_27"].sort_values("horizon")
    b_reg = oof_df.loc[oof_df["feature_set"] == "Baseline_27_StrongReg"].sort_values("horizon")
    pers = oof_df.loc[oof_df["feature_set"] == "Persistence"].sort_values("horizon")

    ax2.axhline(0.0, color="#222222", lw=1.2, ls="--", label="Climatology Zero-Skill (SS = 0)")
    ax2.axvspan(4.5, 12.4, color="#fde0dd", alpha=0.35)
    ax2.plot(b_std["horizon"], b_std["ss_climatology"], marker="o", lw=2.2, color="#d7191c", label="Baseline 27 (depth=4, standard)")
    ax2.plot(b_reg["horizon"], b_reg["ss_climatology"], marker="D", lw=2.2, color="#6a3d9a", label="Baseline 27 Strong-Reg (depth=2, lambda=30)")
    ax2.plot(pers["horizon"], pers["ss_climatology"], marker="x", lw=1.5, ls=":", color="#2b83ba", label="Persistence Baseline")

    ax2.set_xticks(range(1, 13))
    ax2.set_xlim(0.7, 12.4)
    ax2.set_ylim(min(-1.15, float(b_std["ss_climatology"].min()) - 0.12), 0.85)
    ax2.set_xlabel("Forecast Lead Time h (Months Ahead)")
    ax2.set_ylabel("Forecast Skill Score vs Climatology (SS_clim)")
    ax2.set_title("(b) Small-Sample Overfitting vs True Predictability Barrier")
    ax2.grid(alpha=0.25, ls=":")
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95)

    fig.suptitle("Spring Predictability Barrier (SPB) & Small-Sample Overfitting Diagnostic (Expanding Window OOF)")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _write_summary_yaml(
    oof_df: pd.DataFrame,
    blind26_df: pd.DataFrame,
    spb_df: pd.DataFrame,
) -> None:
    first_neg = oof_df.loc[
        (oof_df["feature_set"] == "Baseline_27") & (oof_df["ss_climatology"] <= 0.0), "horizon"
    ].tolist()
    spb_base = spb_df.loc[spb_df["feature_set"] == "Baseline_27"]
    spb_h2_to_h5 = spb_base.loc[spb_base["horizon"].between(2, 5)]
    cross_mean = float(spb_h2_to_h5.loc[spb_h2_to_h5["crosses_spring_mam"], "ss_climatology"].mean())
    nocross_mean = float(spb_h2_to_h5.loc[~spb_h2_to_h5["crosses_spring_mam"], "ss_climatology"].mean())

    summary_yaml = {
        "experiment_branch": "exp/horizon-12-atmo-ablation",
        "audit_controls": {
            "pev_mm_formula": "-np.minimum(pev_m, 0.0) * 1000.0 (ECMWF upward flux convention)",
            "climatology_cutoff": "origin_cutoff = test_start - h months (zero post-origin leakage)",
            "dmi_imputation_regime": "uniform_train_median_dmi",
        },
        "data_sources_added": {
            "gee_era5_land_atmo": ERA5_ATMO_BANDS,
            "noaa_cpc_soi": NOAA_SOI_URL,
            "causal_enso_velocity": ["oni_delta_3m", "oni_delta_6m", "soi_delta_3m", "soi_3m_mean"],
        },
        "baseline_27_first_nonpositive_ss_clim_horizon": int(first_neg[0]) if first_neg else None,
        "spb_diagnostic_h2_to_h5_baseline27": {
            "mean_ss_clim_crossing_mam_spring": round(cross_mean, 4),
            "mean_ss_clim_not_crossing_mam_spring": round(nocross_mean, 4),
            "delta_cross_minus_nocross": round(cross_mean - nocross_mean, 4),
        },
        "mean_oof_ss_clim_h1_to_h4": {
            fs: round(
                float(oof_df.loc[(oof_df["feature_set"] == fs) & (oof_df["horizon"] <= 4), "ss_climatology"].mean()),
                4,
            )
            for fs in FEATURE_SETS
        },
        "mean_oof_ss_clim_h5_to_h12": {
            fs: round(
                float(oof_df.loc[(oof_df["feature_set"] == fs) & (oof_df["horizon"] >= 5), "ss_climatology"].mean()),
                4,
            )
            for fs in FEATURE_SETS
        },
        "mean_blind2026_ss_clim_h1_to_h4": {
            fs: round(
                float(
                    blind26_df.loc[(blind26_df["feature_set"] == fs) & (blind26_df["horizon"] <= 4), "ss_climatology"].mean()
                ),
                4,
            )
            for fs in FEATURE_SETS
        },
        "mean_blind2026_ss_clim_h5_to_h12": {
            fs: round(
                float(
                    blind26_df.loc[(blind26_df["feature_set"] == fs) & (blind26_df["horizon"] >= 5), "ss_climatology"].mean()
                ),
                4,
            )
            for fs in FEATURE_SETS
        },
        "disclaimer": (
            "DISCLAIMER: Horizons h=5..12 (April-November 2027) cross the Spring Predictability "
            "Barrier and face small-sample overfitting across 3 ENSO cycles; strictly exploratory, "
            "NOT operational drought warnings."
        ),
    }
    (OUT_DIR / "h12_ablation_summary.yaml").write_text(
        yaml.safe_dump(summary_yaml, sort_keys=False), encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run h=1..12 predictability wall & atmospheric ablation.")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Re-render figures and summary YAML from existing CSV outputs without retraining.",
    )
    args = parser.parse_args()

    t0 = time.time()
    cfg = load_project_config()
    target_col = cfg["target"]["column"]
    random_seed = int(cfg["project"]["random_seed"])
    horizons = list(range(1, 13))

    if args.plot_only:
        oof_df = pd.read_csv(OUT_DIR / "h12_ablation_oof_metrics.csv")
        blind26_df = pd.read_csv(OUT_DIR / "h12_ablation_blind2026_metrics.csv")
        spb_df = pd.read_csv(OUT_DIR / "h12_spb_origin_target_skill.csv")
        fc12_summary = pd.read_csv(OUT_DIR / "forced_12m_2027_forecast_summary.csv")
        panel_ext = blind2026_mod.build_extended_panel_through_2026(cfg)
        obs_2026_df = (
            panel_ext.loc[panel_ext["year"] == 2026]
            .groupby("year_month", as_index=False)[target_col]
            .mean()
            .rename(columns={target_col: "sm_rootzone_mean"})
            .sort_values("year_month")
        )
        _plot_h12_ablation(
            oof_df,
            blind26_df,
            obs_2026_df,
            fc12_summary,
            OUT_DIR / "fig_h12_predictability_wall_and_2027.png",
        )
        _plot_spb_origin_target_heatmap(
            spb_df,
            oof_df,
            OUT_DIR / "fig_h12_spb_origin_target_heatmap.png",
        )
        _write_summary_yaml(oof_df, blind26_df, spb_df)
        print(f"[Plot-only refresh COMPLETE] Elapsed={time.time() - t0:.1f}s")
        return 0

    for fs_name, cols in FEATURE_SETS.items():
        features_mod.assert_no_forbidden_features(cols, cfg)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel, neighbors = build_augmented_panel(cfg)
    cutoff_v2026 = pd.Timestamp(panel["year_month"].max())

    print("[3/5] Running h=1..12 Origin-Causal Expanding Window OOF (2019, 2021, 2023, 2025) & Blind 2026 ablation...")
    oof_years = [2019, 2021, 2023, 2025]
    oof_metric_rows: list[dict[str, object]] = []
    blind26_metric_rows: list[dict[str, object]] = []
    spb_rows: list[dict[str, object]] = []
    cqr_qhat_h12: dict[int, float] = {}

    for h in horizons:
        oof_store: dict[str, list[np.ndarray]] = {
            k: [] for k in ("y_true", "y_raw", "clim_mu", "clim_sd", "anom_p15", "Persistence", *FEATURE_SETS.keys())
        }
        oof_probs: dict[str, list[np.ndarray]] = {k: [] for k in ("Persistence", *FEATURE_SETS.keys())}
        oof_gids: list[np.ndarray] = []
        oof_target_yms: list[np.ndarray] = []
        oof_origin_months: list[np.ndarray] = []
        oof_target_months: list[np.ndarray] = []

        # Collect baseline quantile OOF across 2019..2026 for honest CQR margins up to h=12
        q_y_all: list[np.ndarray] = []
        q10_all: list[np.ndarray] = []
        q90_all: list[np.ndarray] = []

        for ty in (*oof_years, 2026):
            tr_raw, te_raw, _ = _prepare_h12_fold(panel, neighbors, test_year=ty, horizon=h, target_col=target_col)
            tr_df, te_df = _impute_dmi_uniform(tr_raw, te_raw)

            yt = te_df["target_sm_anom"].to_numpy(dtype=np.float64)
            yt_raw = te_df["target_sm_raw"].to_numpy(dtype=np.float64)
            pers = te_df["sm_anom_lag0"].to_numpy(dtype=np.float64)
            mse_pers = float(np.mean((yt - pers) ** 2))
            mse_clim = float(np.mean(yt**2))
            thresh_p15 = te_df["anom_p15"].to_numpy(dtype=np.float64)
            yt_bin = (yt <= thresh_p15).astype(int)

            # Fit baseline Q10/Q90 for CQR calibration across all 5 out-of-sample years
            X_tr_b = tr_df[BASELINE_27].to_numpy(dtype=np.float32)
            X_te_b = te_df[BASELINE_27].to_numpy(dtype=np.float32)
            y_tr = tr_df["target_sm_anom"].to_numpy(dtype=np.float64)
            q10_m = train_mod._make_xgb_quantile(0.10, random_seed).fit(X_tr_b, y_tr)
            q50_m = train_mod._make_xgb_quantile(0.50, random_seed).fit(X_tr_b, y_tr)
            q90_m = train_mod._make_xgb_quantile(0.90, random_seed).fit(X_tr_b, y_tr)
            pq10, _, pq90 = enforce_non_crossing_quantiles(
                q10_m.predict(X_te_b), q50_m.predict(X_te_b), q90_m.predict(X_te_b)
            )
            q_y_all.append(yt)
            q10_all.append(pq10)
            q90_all.append(pq90)

            sig_pers = _estimate_sigma_cal(tr_df, BASELINE_27, "Persistence", random_seed)
            preds_fold: dict[str, np.ndarray] = {"Persistence": pers}
            probs_fold: dict[str, np.ndarray] = {
                "Persistence": gaussian_exceedance_prob(thresh_p15, pers, sig_pers)
            }
            for fs_name, cols in FEATURE_SETS.items():
                sig_fs = _estimate_sigma_cal(tr_df, cols, fs_name, random_seed)
                mdl = _make_model_for_regime(fs_name, random_seed)
                mdl.fit(tr_df[cols].to_numpy(dtype=np.float32), y_tr)
                yp_fs = mdl.predict(te_df[cols].to_numpy(dtype=np.float32)).astype(np.float64)
                preds_fold[fs_name] = yp_fs
                probs_fold[fs_name] = gaussian_exceedance_prob(thresh_p15, yp_fs, sig_fs)

            if ty in oof_years:
                oof_store["y_true"].append(yt)
                oof_store["y_raw"].append(yt_raw)
                oof_store["clim_mu"].append(te_df["target_sm_clim_mean"].to_numpy(dtype=np.float64))
                oof_store["clim_sd"].append(te_df["target_sm_clim_std"].to_numpy(dtype=np.float64))
                oof_store["anom_p15"].append(thresh_p15)
                oof_gids.append(te_df["grid_id"].to_numpy())
                oof_target_yms.append(te_df["target_year_month"].to_numpy())
                oof_origin_months.append(pd.to_datetime(te_df["year_month"]).dt.month.to_numpy(dtype=np.int16))
                oof_target_months.append(pd.to_datetime(te_df["target_year_month"]).dt.month.to_numpy(dtype=np.int16))
                for k, arr in preds_fold.items():
                    oof_store[k].append(arr)
                    oof_probs[k].append(probs_fold[k])
            else:
                te_yms = te_df["target_year_month"].to_numpy()
                for fs_name, yp in preds_fold.items():
                    yp_raw = np.clip(
                        yp * te_df["target_sm_clim_std"].to_numpy() + te_df["target_sm_clim_mean"].to_numpy(),
                        0.0,
                        1.0,
                    )
                    reg = compute_regression_metrics(
                        yt,
                        yp,
                        y_true_raw=yt_raw,
                        y_pred_raw=yp_raw,
                        mse_persistence=mse_pers,
                        mse_climatology=mse_clim,
                        grid_ids=te_df["grid_id"].to_numpy(),
                        time_index=te_yms,
                    )
                    cls = compute_extreme_dry_classification_metrics(
                        yt_bin, probs_fold[fs_name], (yp <= thresh_p15).astype(int)
                    )
                    blind26_metric_rows.append({"horizon": h, "feature_set": fs_name, "n_test": int(len(yt)), **reg, **cls})

        cqr_qhat_h12[h] = _conformal_qhat(np.concatenate(q_y_all), np.concatenate(q10_all), np.concatenate(q90_all), alpha=0.20)

        yt_all = np.concatenate(oof_store["y_true"])
        yt_raw_all = np.concatenate(oof_store["y_raw"])
        mu_all = np.concatenate(oof_store["clim_mu"])
        sd_all = np.concatenate(oof_store["clim_sd"])
        p15_all = np.concatenate(oof_store["anom_p15"])
        gids_all = np.concatenate(oof_gids)
        yms_all = np.concatenate(oof_target_yms)
        orig_m_all = np.concatenate(oof_origin_months)
        targ_m_all = np.concatenate(oof_target_months)
        pers_all = np.concatenate(oof_store["Persistence"])
        mse_pers_all = float(np.mean((yt_all - pers_all) ** 2))
        mse_clim_all = float(np.mean(yt_all**2))
        yt_bin_all = (yt_all <= p15_all).astype(int)

        for fs_name in ("Persistence", *FEATURE_SETS.keys()):
            yp_all = np.concatenate(oof_store[fs_name])
            pr_all = np.concatenate(oof_probs[fs_name])
            yp_raw_all = np.clip(yp_all * sd_all + mu_all, 0.0, 1.0)
            reg = compute_regression_metrics(
                yt_all,
                yp_all,
                y_true_raw=yt_raw_all,
                y_pred_raw=yp_raw_all,
                mse_persistence=mse_pers_all,
                mse_climatology=mse_clim_all,
                grid_ids=gids_all,
                time_index=yms_all,
            )
            cls = compute_extreme_dry_classification_metrics(yt_bin_all, pr_all, (yp_all <= p15_all).astype(int))
            oof_metric_rows.append({"horizon": h, "feature_set": fs_name, "n_test": int(len(yt_all)), **reg, **cls})

            # Origin-month x Target-month SPB diagnostic for Baseline_27 & Baseline_27_StrongReg
            if fs_name in ("Baseline_27", "Baseline_27_StrongReg"):
                for om in range(1, 13):
                    mask = orig_m_all == om
                    if not np.any(mask):
                        continue
                    tm = int(targ_m_all[mask][0])
                    yt_sub = yt_all[mask]
                    yp_sub = yp_all[mask]
                    mse_m = float(np.mean((yt_sub - yp_sub) ** 2))
                    mse_c = float(np.mean(yt_sub**2))
                    var_y = float(np.var(yt_sub))
                    spb_rows.append(
                        {
                            "feature_set": fs_name,
                            "horizon": h,
                            "origin_month": om,
                            "target_month": tm,
                            "crosses_spring_mam": _crosses_spring_barrier(om, h),
                            "n_rows": int(np.sum(mask)),
                            "rmse_anom": float(np.sqrt(mse_m)),
                            "r2_anom": float(1.0 - mse_m / var_y) if var_y > 1e-12 else float("nan"),
                            "ss_climatology": float(1.0 - mse_m / mse_c) if mse_c > 1e-12 else float("nan"),
                        }
                    )

        row_b = [r for r in oof_metric_rows if r["horizon"] == h and r["feature_set"] == "Baseline_27"][0]
        row_r = [r for r in oof_metric_rows if r["horizon"] == h and r["feature_set"] == "Baseline_27_StrongReg"][0]
        row_a = [r for r in oof_metric_rows if r["horizon"] == h and r["feature_set"] == "Plus_Wind_Cloud_Atmo"][0]
        row_v = [r for r in oof_metric_rows if r["horizon"] == h and r["feature_set"] == "Plus_Atmo_ENSO_Velocity"][0]
        print(
            f"  h={h:2d} | OOF SS_clim: Base27={row_b['ss_climatology']:+.3f} | "
            f"StrongReg={row_r['ss_climatology']:+.3f} | +WindCloud={row_a['ss_climatology']:+.3f} | "
            f"+SOI/Vel={row_v['ss_climatology']:+.3f} | CQR_qhat={cqr_qhat_h12[h]:.3f}"
        )

    oof_df = pd.DataFrame(oof_metric_rows)
    blind26_df = pd.DataFrame(blind26_metric_rows)
    spb_df = pd.DataFrame(spb_rows)
    oof_df.to_csv(OUT_DIR / "h12_ablation_oof_metrics.csv", index=False)
    blind26_df.to_csv(OUT_DIR / "h12_ablation_blind2026_metrics.csv", index=False)
    spb_df.to_csv(OUT_DIR / "h12_spb_origin_target_skill.csv", index=False)

    print("[4/5] Generating forced 12-month prospective 2027 forecast (Dec 2026 .. Nov 2027, uniform DMI)...")
    clim_full = features_mod.FoldSafeClimatology.fit(panel, target_col=target_col)
    panel_atmo_full = _attach_fold_safe_atmo_anomalies(panel, panel)
    trans_full = clim_full.transform_panel(panel_atmo_full, neighbors)
    origin_nov26_raw = (
        trans_full.loc[trans_full["year_month"] == cutoff_v2026]
        .sort_values("grid_id")
        .reset_index(drop=True)
    )

    fc12_summary_rows: list[dict[str, object]] = []
    fc12_grid_parts: list[pd.DataFrame] = []

    for h in horizons:
        sup_raw = features_mod.build_direct_horizon_table(trans_full, horizon=h, target_col=target_col)
        sup_h, origin_nov26 = _impute_dmi_uniform(sup_raw, origin_nov26_raw)
        y_tr = sup_h["target_sm_anom"].to_numpy(dtype=np.float64)
        target_ym = cutoff_v2026 + pd.DateOffset(months=h)
        t_month = int(target_ym.month)

        base_oof_ss = float(oof_df.loc[(oof_df["horizon"] == h) & (oof_df["feature_set"] == "Baseline_27"), "ss_climatology"].iloc[0])
        if h <= 2:
            trust_zone = "HIGH_SKILL_OPERATIONAL"
            disclaimer = "Validated high skill horizon (h=1..2)."
        elif h <= 4:
            trust_zone = "MODERATE_SKILL_WATCH"
            disclaimer = "Validated moderate/marginal skill horizon (h=3..4); monitor closely."
        else:
            trust_zone = "EXPERIMENTAL_BEYOND_SPB_DISCLAIMER"
            disclaimer = (
                f"DISCLAIMER: h={h} crosses Spring Predictability Barrier (OOF SS_clim={base_oof_ss:+.3f}); "
                "exploratory trajectory only, NOT an operational drought warning."
            )

        preds_anom: dict[str, np.ndarray] = {}
        preds_raw: dict[str, np.ndarray] = {}
        for fs_name, cols in FEATURE_SETS.items():
            mdl = _make_model_for_regime(fs_name, random_seed)
            mdl.fit(sup_h[cols].to_numpy(dtype=np.float32), y_tr)
            pa = mdl.predict(origin_nov26[cols].to_numpy(dtype=np.float32)).astype(np.float64)
            preds_anom[fs_name] = pa
            preds_raw[fs_name] = _reconstruct_future_raw(pa, origin_nov26["grid_id"], t_month, clim_full)

        # CQR-calibrated 80% uncertainty band on Baseline_27
        X_tr_b = sup_h[BASELINE_27].to_numpy(dtype=np.float32)
        X_or_b = origin_nov26[BASELINE_27].to_numpy(dtype=np.float32)
        q10_p = train_mod._make_xgb_quantile(0.10, random_seed).fit(X_tr_b, y_tr).predict(X_or_b)
        q50_p = train_mod._make_xgb_quantile(0.50, random_seed).fit(X_tr_b, y_tr).predict(X_or_b)
        q90_p = train_mod._make_xgb_quantile(0.90, random_seed).fit(X_tr_b, y_tr).predict(X_or_b)
        q10_p, q50_p, q90_p = enforce_non_crossing_quantiles(q10_p, q50_p, q90_p)
        cqr_q10 = q10_p - cqr_qhat_h12[h]
        cqr_q90 = q90_p + cqr_qhat_h12[h]
        cqr_q10_raw = _reconstruct_future_raw(cqr_q10, origin_nov26["grid_id"], t_month, clim_full)
        cqr_q90_raw = _reconstruct_future_raw(cqr_q90, origin_nov26["grid_id"], t_month, clim_full)

        spread_across_sets_raw = np.std(
            np.vstack([preds_raw["Baseline_27"], preds_raw["Plus_Wind_Cloud_Atmo"], preds_raw["Plus_Atmo_ENSO_Velocity"]]),
            axis=0,
        )

        fc12_summary_rows.append(
            {
                "origin_month": cutoff_v2026.strftime("%Y-%m-%d"),
                "horizon": h,
                "forecast_target_month": target_ym.strftime("%Y-%m-%d"),
                "trust_zone": trust_zone,
                "oof_ss_clim_baseline27": base_oof_ss,
                "Baseline_27_pred_anom": float(np.mean(preds_anom["Baseline_27"])),
                "Baseline_27_pred_raw": float(np.mean(preds_raw["Baseline_27"])),
                "Baseline_27_StrongReg_pred_anom": float(np.mean(preds_anom["Baseline_27_StrongReg"])),
                "Baseline_27_StrongReg_pred_raw": float(np.mean(preds_raw["Baseline_27_StrongReg"])),
                "Plus_Wind_Cloud_Atmo_pred_anom": float(np.mean(preds_anom["Plus_Wind_Cloud_Atmo"])),
                "Plus_Wind_Cloud_Atmo_pred_raw": float(np.mean(preds_raw["Plus_Wind_Cloud_Atmo"])),
                "Plus_Atmo_ENSO_Velocity_pred_anom": float(np.mean(preds_anom["Plus_Atmo_ENSO_Velocity"])),
                "Plus_Atmo_ENSO_Velocity_pred_raw": float(np.mean(preds_raw["Plus_Atmo_ENSO_Velocity"])),
                "inter_model_std_raw": float(np.mean(spread_across_sets_raw)),
                "Baseline_27_cqr_q10_raw": float(np.mean(cqr_q10_raw)),
                "Baseline_27_cqr_q90_raw": float(np.mean(cqr_q90_raw)),
                "cqr_width_anom": float(np.mean(cqr_q90 - cqr_q10)),
                "disclaimer": disclaimer,
            }
        )

        fc12_grid_parts.append(
            pd.DataFrame(
                {
                    "horizon": h,
                    "forecast_target_month": target_ym.strftime("%Y-%m-%d"),
                    "trust_zone": trust_zone,
                    "grid_id": origin_nov26["grid_id"].to_numpy(),
                    "Baseline_27_pred_anom": preds_anom["Baseline_27"].astype(np.float32),
                    "Baseline_27_pred_raw": preds_raw["Baseline_27"].astype(np.float32),
                    "Baseline_27_StrongReg_pred_anom": preds_anom["Baseline_27_StrongReg"].astype(np.float32),
                    "Plus_Wind_Cloud_Atmo_pred_anom": preds_anom["Plus_Wind_Cloud_Atmo"].astype(np.float32),
                    "Plus_Atmo_ENSO_Velocity_pred_anom": preds_anom["Plus_Atmo_ENSO_Velocity"].astype(np.float32),
                }
            )
        )

    fc12_summary = pd.DataFrame(fc12_summary_rows)
    fc12_summary.to_csv(OUT_DIR / "forced_12m_2027_forecast_summary.csv", index=False)
    pd.concat(fc12_grid_parts, ignore_index=True).to_csv(OUT_DIR / "forced_12m_2027_grid_forecasts.csv", index=False)

    print("[5/5] Rendering 300 DPI Predictability Wall, 12-Month Trajectory, & SPB Heatmap figures...")
    obs_2026_df = (
        panel.loc[panel["year"] == 2026]
        .groupby("year_month", as_index=False)[target_col]
        .mean()
        .rename(columns={target_col: "sm_rootzone_mean"})
        .sort_values("year_month")
    )
    _plot_h12_ablation(
        oof_df,
        blind26_df,
        obs_2026_df,
        fc12_summary,
        OUT_DIR / "fig_h12_predictability_wall_and_2027.png",
    )
    _plot_spb_origin_target_heatmap(
        spb_df,
        oof_df,
        OUT_DIR / "fig_h12_spb_origin_target_heatmap.png",
    )
    _write_summary_yaml(oof_df, blind26_df, spb_df)

    print("\n=== H=1..12 FORCED 2027 TRAJECTORY SUMMARY (UNIFORM DMI + TRUST ZONES) ===")
    print(
        fc12_summary[
            [
                "horizon",
                "forecast_target_month",
                "trust_zone",
                "oof_ss_clim_baseline27",
                "Baseline_27_pred_raw",
                "Baseline_27_StrongReg_pred_raw",
                "Plus_Wind_Cloud_Atmo_pred_raw",
                "Plus_Atmo_ENSO_Velocity_pred_raw",
                "cqr_width_anom",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(f"\n[H=1..12 ABLATION EXPERIMENT COMPLETE] Elapsed={time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
