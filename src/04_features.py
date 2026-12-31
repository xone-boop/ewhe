"""Phase 2 Step 3: Fold-safe feature engineering and zero-leakage CV splitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

FEATURE_COLUMNS: tuple[str, ...] = (
    # Group 1: Local hydrological memory (<= t)
    "sm_lag0",
    "sm_lag1",
    "sm_lag2",
    "sm_anom_lag0",
    "sm_delta_1m",
    # Group 2: Spatial neighbor context (Queen contiguity, == t)
    "nb_sm_anom_lag0",
    "nb_rain_30d",
    # Group 3: Water supply (CHIRPS, <= t)
    "rain_30d",
    "rain_60d",
    "rain_90d",
    "dry_days_30d",
    "rain_anom_60d",
    # Group 4: Atmospheric evaporative demand (ERA5-Land, <= t)
    "t2m_c",
    "vpd_kpa",
    "vpd_60d",
    # Group 5: Static peatland physical characteristics
    "peat_fraction",
    "peat_thickness_cm",
    # Group 6: Macro-climate, seasonal cycle, and physical interactions (<= t)
    "oni",
    "oni_lag1",
    "oni_lag2",
    "dmi",
    "dmi_lag1",
    "dmi_lag2",
    "month_sin",
    "month_cos",
    "inter_rain_anom_peat",
    "inter_vpd_rain_ratio",
)


def assert_no_forbidden_features(
    feature_cols: list[str] | tuple[str, ...],
    config: dict[str, Any] | None = None,
) -> None:
    """Raise AssertionError if any forbidden/target/validator/coordinate column is in X."""
    col_set = set(feature_cols)
    hard_forbidden = {
        "viirs_hotspot_count",
        "viirs_frp_sum",
        "hotspot_count",
        "target_sm_anom",
        "target_sm_raw",
        "target_viirs_hotspot_count",
        "target_year_month",
        "year_month",
        "grid_id",
        "spatial_block_id",
        "centroid_lat",
        "centroid_lon",
        "centroid_x_m",
        "centroid_y_m",
        "row_idx",
        "col_idx",
    }
    if config is not None:
        hard_forbidden.update(config["guardrails"].get("forbidden_feature_columns", []))

    leaked = sorted(col_set & hard_forbidden)
    if leaked:
        raise AssertionError(f"Forbidden columns detected in feature matrix X: {leaked}")
    for col in col_set:
        if "viirs" in col.lower() or "hotspot" in col.lower() or col.startswith("target_"):
            raise AssertionError(f"Suspicious validator/target column in X: {col}")


def compute_spatial_neighbor_mean(
    df: pd.DataFrame,
    neighbors_df: pd.DataFrame,
    value_col: str,
    out_col: str,
) -> pd.Series:
    """Compute contemporaneous (month t) Queen-neighbor mean for a column."""
    nb_vals = neighbors_df.merge(
        df[["grid_id", "year_month", value_col]].rename(columns={"grid_id": "neighbor_id"}),
        on="neighbor_id",
        how="inner",
    )
    nb_mean = (
        nb_vals.groupby(["grid_id", "year_month"], as_index=False)[value_col]
        .mean()
        .rename(columns={value_col: out_col})
    )
    merged = df[["grid_id", "year_month"]].merge(
        nb_mean, on=["grid_id", "year_month"], how="left"
    )
    return pd.Series(merged[out_col].to_numpy(dtype=np.float32), index=df.index, name=out_col)


def add_causal_base_features(
    panel_df: pd.DataFrame,
    neighbors_df: pd.DataFrame,
    target_col: str,
) -> pd.DataFrame:
    """Add strictly causal (<= t) base features that do not depend on train/test statistics."""
    df = panel_df.sort_values(["grid_id", "year_month"]).reset_index(drop=True).copy()
    df["year_month"] = pd.to_datetime(df["year_month"])
    if "month" not in df.columns:
        df["month"] = df["year_month"].dt.month.astype(np.int8)

    grp = df.groupby("grid_id")[target_col]
    df["sm_lag0"] = df[target_col].astype(np.float32)
    df["sm_lag1"] = grp.shift(1).astype(np.float32)
    df["sm_lag2"] = grp.shift(2).astype(np.float32)
    df["sm_delta_1m"] = (df["sm_lag0"] - df["sm_lag1"]).astype(np.float32)

    angle = 2.0 * np.pi * df["month"].astype(np.float64) / 12.0
    df["month_sin"] = np.sin(angle).astype(np.float32)
    df["month_cos"] = np.cos(angle).astype(np.float32)

    df["inter_vpd_rain_ratio"] = (df["vpd_60d"] / (df["rain_30d"] + 1.0)).astype(np.float32)
    # Note: nb_rain_30d is intentionally computed inside FoldSafeClimatology.transform_panel()
    # using fold-isolated neighbor graphs to guarantee zero cross-block boundary leakage.
    return df


@dataclass
class FoldSafeClimatology:
    """Climatology, historical percentiles, and imputation stats fitted strictly on train.

    Uses deseasonalized anomaly scaled by each grid's overall train-set temporal std:
        sm_anom(g, t) = (sm(g, t) - mu_train(g, month(t))) / max(sd_train(g), 0.02)
    This prevents wet-season saturated-porosity variance collapse (where per-month std
    approaches 0.0005 m3/m3) while remaining 100% deseasonalized and fold-safe.
    """

    target_col: str
    sm_grid_month: pd.DataFrame
    sm_grid_std: pd.DataFrame
    sm_month_fallback: pd.DataFrame
    sm_global_std_fallback: float
    rain60_grid_month: pd.DataFrame
    rain60_grid_std: pd.DataFrame
    rain60_month_fallback: pd.DataFrame
    rain60_global_std_fallback: float
    sm_anom_percentiles_grid: pd.DataFrame
    sm_anom_percentiles_global: dict[str, float]
    sm_raw_percentiles_grid: pd.DataFrame
    sm_raw_percentiles_global: dict[str, float]
    feature_medians: dict[str, float]

    @classmethod
    def fit(cls, train_df: pd.DataFrame, target_col: str) -> "FoldSafeClimatology":
        """Fit all monthly anomaly statistics and historical drought thresholds on train only."""
        if train_df.empty:
            raise ValueError("Cannot fit FoldSafeClimatology on empty train_df.")

        tdf = train_df.reset_index(drop=True).copy()
        if "month" not in tdf.columns:
            tdf["month"] = pd.to_datetime(tdf["year_month"]).dt.month.astype(np.int8)

        # Monthly mean + grid-level temporal std for target soil moisture
        sm_gm = (
            tdf.groupby(["grid_id", "month"], as_index=False)[target_col]
            .agg(sm_clim_mean="mean")
        )
        sm_gs = (
            tdf.groupby("grid_id", as_index=False)[target_col]
            .agg(sm_clim_std="std")
        )
        sm_gs["sm_clim_std"] = sm_gs["sm_clim_std"].clip(lower=0.02)
        sm_m = (
            tdf.groupby("month", as_index=False)[target_col]
            .agg(sm_fb_mean="mean")
        )
        sm_global_sd = float(max(0.02, float(sm_gs["sm_clim_std"].median())))

        # Monthly mean + grid-level temporal std for 60-day rainfall
        r60_gm = (
            tdf.groupby(["grid_id", "month"], as_index=False)["rain_60d"]
            .agg(rain60_clim_mean="mean")
        )
        r60_gs = (
            tdf.groupby("grid_id", as_index=False)["rain_60d"]
            .agg(rain60_clim_std="std")
        )
        r60_gs["rain60_clim_std"] = r60_gs["rain60_clim_std"].clip(lower=10.0)
        r60_m = (
            tdf.groupby("month", as_index=False)["rain_60d"]
            .agg(rain60_fb_mean="mean")
        )
        r60_global_sd = float(max(10.0, float(r60_gs["rain60_clim_std"].median())))

        # Compute train anomalies to fit historical anomaly percentiles per grid
        sm_merged = (
            tdf[["grid_id", "month", target_col]]
            .merge(sm_gm, on=["grid_id", "month"], how="left")
            .merge(sm_gs, on="grid_id", how="left")
            .merge(sm_m, on="month", how="left")
        )
        mu = sm_merged["sm_clim_mean"].fillna(sm_merged["sm_fb_mean"])
        sd = sm_merged["sm_clim_std"].fillna(sm_global_sd).clip(lower=0.02)
        tdf["_train_sm_anom"] = ((sm_merged[target_col] - mu) / sd).astype(np.float32)

        qs = [0.10, 0.15, 0.20, 0.40]
        q_names = ["p10", "p15", "p20", "p40"]

        anom_pct_rows = []
        raw_pct_rows = []
        for gid, grp in tdf.groupby("grid_id"):
            a_vals = np.nanpercentile(grp["_train_sm_anom"].to_numpy(dtype=np.float64), [q * 100 for q in qs])
            r_vals = np.nanpercentile(grp[target_col].to_numpy(dtype=np.float64), [q * 100 for q in qs])
            anom_pct_rows.append({"grid_id": gid, **{f"anom_{k}": float(v) for k, v in zip(q_names, a_vals)}})
            raw_pct_rows.append({"grid_id": gid, **{f"raw_{k}": float(v) for k, v in zip(q_names, r_vals)}})

        sm_anom_pct_grid = pd.DataFrame(anom_pct_rows)
        sm_raw_pct_grid = pd.DataFrame(raw_pct_rows)

        a_glob = np.nanpercentile(tdf["_train_sm_anom"].to_numpy(dtype=np.float64), [q * 100 for q in qs])
        r_glob = np.nanpercentile(tdf[target_col].to_numpy(dtype=np.float64), [q * 100 for q in qs])
        sm_anom_pct_global = {f"anom_{k}": float(v) for k, v in zip(q_names, a_glob)}
        sm_raw_pct_global = {f"raw_{k}": float(v) for k, v in zip(q_names, r_glob)}

        return cls(
            target_col=target_col,
            sm_grid_month=sm_gm,
            sm_grid_std=sm_gs,
            sm_month_fallback=sm_m,
            sm_global_std_fallback=sm_global_sd,
            rain60_grid_month=r60_gm,
            rain60_grid_std=r60_gs,
            rain60_month_fallback=r60_m,
            rain60_global_std_fallback=r60_global_sd,
            sm_anom_percentiles_grid=sm_anom_pct_grid,
            sm_anom_percentiles_global=sm_anom_pct_global,
            sm_raw_percentiles_grid=sm_raw_pct_grid,
            sm_raw_percentiles_global=sm_raw_pct_global,
            feature_medians={},
        )

    def transform_panel(
        self,
        panel_df: pd.DataFrame,
        neighbors_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Transform soil moisture and rainfall into fold-safe anomalies and spatial lags."""
        df = panel_df.reset_index(drop=True).copy()
        if "month" not in df.columns:
            df["month"] = pd.to_datetime(df["year_month"]).dt.month.astype(np.int8)

        # Soil moisture anomaly using train-fitted climatology
        sm_lookup = (
            df[["grid_id", "month", self.target_col]]
            .merge(self.sm_grid_month, on=["grid_id", "month"], how="left")
            .merge(self.sm_grid_std, on="grid_id", how="left")
            .merge(self.sm_month_fallback, on="month", how="left")
        )
        sm_mu = sm_lookup["sm_clim_mean"].fillna(sm_lookup["sm_fb_mean"]).to_numpy(dtype=np.float64)
        sm_sd = (
            sm_lookup["sm_clim_std"]
            .fillna(self.sm_global_std_fallback)
            .clip(lower=0.02)
            .to_numpy(dtype=np.float64)
        )
        df["sm_clim_mean"] = sm_mu.astype(np.float32)
        df["sm_clim_std"] = sm_sd.astype(np.float32)
        df["sm_anom"] = ((df[self.target_col].to_numpy(dtype=np.float64) - sm_mu) / sm_sd).astype(
            np.float32
        )
        df["sm_anom_lag0"] = df["sm_anom"]

        # 60-day rainfall anomaly using train-fitted climatology
        r_lookup = (
            df[["grid_id", "month", "rain_60d"]]
            .merge(self.rain60_grid_month, on=["grid_id", "month"], how="left")
            .merge(self.rain60_grid_std, on="grid_id", how="left")
            .merge(self.rain60_month_fallback, on="month", how="left")
        )
        r_mu = r_lookup["rain60_clim_mean"].fillna(r_lookup["rain60_fb_mean"]).to_numpy(dtype=np.float64)
        r_sd = (
            r_lookup["rain60_clim_std"]
            .fillna(self.rain60_global_std_fallback)
            .clip(lower=10.0)
            .to_numpy(dtype=np.float64)
        )
        df["rain_anom_60d"] = (
            (df["rain_60d"].to_numpy(dtype=np.float64) - r_mu) / r_sd
        ).astype(np.float32)

        # Interaction feature using fold-safe rain anomaly
        df["inter_rain_anom_peat"] = (df["rain_anom_60d"] * df["peat_fraction"]).astype(np.float32)

        # Contemporaneous spatial neighbor context (strictly using fold-filtered neighbors_df)
        df["nb_rain_30d"] = compute_spatial_neighbor_mean(
            df, neighbors_df, "rain_30d", "nb_rain_30d"
        )
        df["nb_sm_anom_lag0"] = compute_spatial_neighbor_mean(
            df, neighbors_df, "sm_anom_lag0", "nb_sm_anom_lag0"
        )

        # Attach historical percentile thresholds (fitted strictly on train)
        df = df.merge(self.sm_anom_percentiles_grid, on="grid_id", how="left").merge(
            self.sm_raw_percentiles_grid, on="grid_id", how="left"
        )
        for col, fallback_val in self.sm_anom_percentiles_global.items():
            df[col] = df[col].fillna(fallback_val).astype(np.float32)
        for col, fallback_val in self.sm_raw_percentiles_global.items():
            df[col] = df[col].fillna(fallback_val).astype(np.float32)

        return df

    def fit_feature_medians(self, train_samples: pd.DataFrame) -> dict[str, float]:
        """Compute train-only medians for linear model imputation."""
        medians: dict[str, float] = {}
        for col in FEATURE_COLUMNS:
            val = float(train_samples[col].median())
            medians[col] = 0.0 if np.isnan(val) else val
        self.feature_medians = medians
        return medians


def build_direct_horizon_table(
    transformed_panel: pd.DataFrame,
    horizon: int,
    target_col: str,
) -> pd.DataFrame:
    """Create direct multi-step supervised rows pairing origin t features with target at t + h."""
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    df = transformed_panel.sort_values(["grid_id", "year_month"]).reset_index(drop=True)
    target_df = df[
        [
            "grid_id",
            "year_month",
            "sm_anom",
            target_col,
            "sm_clim_mean",
            "sm_clim_std",
            "viirs_hotspot_count",
            "viirs_frp_sum",
            "rain_60d",
        ]
    ].rename(
        columns={
            "year_month": "target_year_month",
            "sm_anom": "target_sm_anom",
            target_col: "target_sm_raw",
            "sm_clim_mean": "target_sm_clim_mean",
            "sm_clim_std": "target_sm_clim_std",
            "viirs_hotspot_count": "target_viirs_hotspot_count",
            "viirs_frp_sum": "target_viirs_frp_sum",
            "rain_60d": "target_rain_60d",
        }
    )

    origin_df = df.copy()
    origin_df["target_year_month"] = origin_df["year_month"] + pd.DateOffset(months=horizon)

    supervised = origin_df.merge(
        target_df,
        on=["grid_id", "target_year_month"],
        how="inner",
        validate="one_to_one",
    )
    supervised["horizon"] = np.int8(horizon)
    supervised["target_year"] = supervised["target_year_month"].dt.year.astype(np.int16)
    supervised["target_month"] = supervised["target_year_month"].dt.month.astype(np.int8)

    # Drop earliest two origin months where sm_lag2 is unavailable so all models share exact rows.
    supervised = supervised.loc[
        supervised["sm_lag2"].notna() & supervised["target_sm_anom"].notna()
    ].reset_index(drop=True)
    return supervised


def prepare_expanding_window_fold(
    base_panel: pd.DataFrame,
    neighbors_df: pd.DataFrame,
    *,
    test_year: int,
    horizon: int,
    target_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame, FoldSafeClimatology]:
    """Build strictly leak-free Expanding Window train/test tables with origin-causal embargo.

    Climatology and training targets are both cut off strictly at
        origin_cutoff = test_start - horizon months
    so that when issuing the earliest forecast of test_year (at origin test_start - h),
    zero observations after that origin ever enter climatology, percentiles, or model weights.
    """
    test_start = pd.Timestamp(year=test_year, month=1, day=1)
    test_end = pd.Timestamp(year=test_year, month=12, day=1)
    origin_cutoff = test_start - pd.DateOffset(months=horizon)

    # Fit climatology strictly on historical observations <= earliest test origin (origin_cutoff).
    clim_fit_df = base_panel.loc[base_panel["year_month"] <= origin_cutoff].copy()
    clim = FoldSafeClimatology.fit(clim_fit_df, target_col=target_col)

    # Transform only up through test_end so future years after test_year never enter.
    scope_panel = base_panel.loc[base_panel["year_month"] <= test_end].copy()
    transformed = clim.transform_panel(scope_panel, neighbors_df)
    supervised = build_direct_horizon_table(transformed, horizon=horizon, target_col=target_col)

    # Hard origin-causal embargo: no train target or origin exceeds origin_cutoff.
    train_df = supervised.loc[
        (supervised["year_month"] <= origin_cutoff)
        & (supervised["target_year_month"] <= origin_cutoff)
    ].reset_index(drop=True)
    test_df = supervised.loc[
        (supervised["target_year_month"] >= test_start)
        & (supervised["target_year_month"] <= test_end)
    ].reset_index(drop=True)

    if train_df.empty or test_df.empty:
        raise RuntimeError(
            f"Empty train/test split for test_year={test_year}, h={horizon}: "
            f"train={len(train_df)}, test={len(test_df)}"
        )

    # Assert strict origin-causal embargo integrity
    if train_df["target_year_month"].max() > origin_cutoff:
        raise AssertionError("Embargo gap violation: train target exceeds origin_cutoff!")

    clim.fit_feature_medians(train_df)
    return train_df, test_df, clim


def prepare_spatio_temporal_block_fold(
    base_panel: pd.DataFrame,
    neighbors_df: pd.DataFrame,
    *,
    test_block_id: int,
    test_year: int,
    horizon: int,
    target_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame, FoldSafeClimatology]:
    """Build strictly leak-free Spatio-Temporal Block CV fold (unseen block AND unseen future year).

    Eliminates both cross-block neighbor leakage (nb_rain_30d & nb_sm_anom_lag0 restricted to
    within-split edges) and temporal global-climate synchronicity leakage (train ends at
    origin_cutoff = test_start - h, while test evaluates only on test_block_id in test_year).
    Test-block baseline climatology is fitted strictly on historical observations <= origin_cutoff.
    """
    test_start = pd.Timestamp(year=test_year, month=1, day=1)
    test_end = pd.Timestamp(year=test_year, month=12, day=1)
    origin_cutoff = test_start - pd.DateOffset(months=horizon)

    train_grids = set(
        base_panel.loc[base_panel["spatial_block_id"] != test_block_id, "grid_id"].astype(str)
    )
    test_grids = set(
        base_panel.loc[base_panel["spatial_block_id"] == test_block_id, "grid_id"].astype(str)
    )
    if not train_grids or not test_grids:
        raise RuntimeError(f"Invalid spatio-temporal split for block {test_block_id}, year {test_year}.")

    train_panel_raw = base_panel.loc[
        base_panel["grid_id"].isin(train_grids) & (base_panel["year_month"] <= origin_cutoff)
    ].copy()
    test_panel_scope = base_panel.loc[
        base_panel["grid_id"].isin(test_grids) & (base_panel["year_month"] <= test_end)
    ].copy()
    test_panel_hist = test_panel_scope.loc[test_panel_scope["year_month"] <= origin_cutoff].copy()

    clim_train = FoldSafeClimatology.fit(train_panel_raw, target_col=target_col)
    clim_test_hist = FoldSafeClimatology.fit(test_panel_hist, target_col=target_col)

    nb_train = neighbors_df.loc[
        neighbors_df["grid_id"].isin(train_grids) & neighbors_df["neighbor_id"].isin(train_grids)
    ]
    nb_test = neighbors_df.loc[
        neighbors_df["grid_id"].isin(test_grids) & neighbors_df["neighbor_id"].isin(test_grids)
    ]

    train_trans = clim_train.transform_panel(train_panel_raw, nb_train)
    test_trans = clim_test_hist.transform_panel(test_panel_scope, nb_test)

    train_sup = build_direct_horizon_table(train_trans, horizon=horizon, target_col=target_col)
    test_sup = build_direct_horizon_table(test_trans, horizon=horizon, target_col=target_col)

    train_df = train_sup.loc[train_sup["target_year_month"] <= origin_cutoff].reset_index(drop=True)
    test_df = test_sup.loc[
        (test_sup["target_year_month"] >= test_start) & (test_sup["target_year_month"] <= test_end)
    ].reset_index(drop=True)

    if train_df.empty or test_df.empty:
        raise RuntimeError(
            f"Empty spatio-temporal fold (block={test_block_id}, year={test_year}, h={horizon})."
        )
    if train_df["target_year_month"].max() > origin_cutoff:
        raise AssertionError("Spatio-temporal embargo violation!")

    clim_train.fit_feature_medians(train_df)
    return train_df, test_df, clim_train


def prepare_spatial_block_fold(
    base_panel: pd.DataFrame,
    neighbors_df: pd.DataFrame,
    *,
    test_block_id: int,
    horizon: int,
    target_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame, FoldSafeClimatology]:
    """Build strictly leak-free Spatial Block CV train/test tables (no spatial leakage)."""
    train_grids = set(
        base_panel.loc[base_panel["spatial_block_id"] != test_block_id, "grid_id"].astype(str)
    )
    test_grids = set(
        base_panel.loc[base_panel["spatial_block_id"] == test_block_id, "grid_id"].astype(str)
    )
    if not train_grids or not test_grids:
        raise RuntimeError(f"Invalid spatial block split for block {test_block_id}.")

    train_panel_raw = base_panel.loc[base_panel["grid_id"].isin(train_grids)].copy()
    test_panel_raw = base_panel.loc[base_panel["grid_id"].isin(test_grids)].copy()

    # Fit climatology strictly on train blocks (zero peeking into test block for training).
    # For the held-out spatial block, compute each test pixel's own temporal anomaly
    # independently so spatial porosity offsets do not distort temporal anomaly evaluation.
    clim_train = FoldSafeClimatology.fit(train_panel_raw, target_col=target_col)
    clim_test_self = FoldSafeClimatology.fit(test_panel_raw, target_col=target_col)

    # Restrict neighbor edges strictly within train blocks vs within test block (zero cross-boundary leak).
    nb_train = neighbors_df.loc[
        neighbors_df["grid_id"].isin(train_grids) & neighbors_df["neighbor_id"].isin(train_grids)
    ]
    nb_test = neighbors_df.loc[
        neighbors_df["grid_id"].isin(test_grids) & neighbors_df["neighbor_id"].isin(test_grids)
    ]

    train_trans = clim_train.transform_panel(train_panel_raw, nb_train)
    test_trans = clim_test_self.transform_panel(test_panel_raw, nb_test)

    train_df = build_direct_horizon_table(train_trans, horizon=horizon, target_col=target_col)
    test_df = build_direct_horizon_table(test_trans, horizon=horizon, target_col=target_col)

    clim_train.fit_feature_medians(train_df)
    return train_df, test_df, clim_train
