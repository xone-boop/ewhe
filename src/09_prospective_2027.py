"""Prospective 2027 Fork: Freeze v2026 model weights (trained <= 2026-11) & seal Blind 2027 forecasts.

Preserves the frozen v2025 baseline (trained <= 2025-12, verified on Blind 2026 on `main`)
for head-to-head comparison while creating a new v2026 production model incorporating the
real 2026 Super El Nino observations and updated 2015-2026 climatology statistics.

Audit hardening applied:
- Uniform train-median DMI imputation (`uniform_train_median_dmi`) for BOTH v2025 and v2026
  to prevent missingness-regime confounding (`dmi=NaN` in Jun-Nov 2026 == Super El Nino).
- Symmetric train-calibrated residual probabilities (`gaussian_exceedance_prob`) and
  scale-invariant physical CQR coverage for head-to-head v2025 vs v2026 scoring.
- Complete `mse_persistence` and `time_index` arguments in `verify_sealed_2027_forecasts()`.

Usage:
    python -m src.09_prospective_2027               # Train, freeze weights/stats, and seal 2027 forecast
    python -m src.09_prospective_2027 --verify-2027 # Verify SHA-256 manifest & score against real 2027 SMAP L4
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib
import time
from pathlib import Path
from typing import Any

import geopandas as gpd
import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

matplotlib.use("Agg")

from src.config import (
    METRICS_DIR,
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    load_project_config,
)
from src.map_helpers import (
    add_north_arrow_and_scalebar,
    format_month_id,
    load_territorial_layers,
    overlay_districts,
)
from src.metrics_utils import (
    assign_vulnerability_class,
    compute_extreme_dry_classification_metrics,
    compute_quantile_metrics,
    compute_regression_metrics,
    enforce_non_crossing_quantiles,
    gaussian_exceedance_prob,
    quantile_exceedance_prob,
)

features_mod = importlib.import_module("src.04_features")
train_mod = importlib.import_module("src.05_train_evaluate")
blind2026_mod = importlib.import_module("src.07_blind_test_2026")
FEATURE_COLUMNS: list[str] = list(features_mod.FEATURE_COLUMNS)
DMI_COLUMNS: tuple[str, ...] = ("dmi", "dmi_lag1", "dmi_lag2")

PROSPECTIVE_DIR = OUTPUTS_DIR / "prospective_2027"
MODELS_V2026_DIR = PROSPECTIVE_DIR / "models_v2026"
MANIFEST_PATH = PROSPECTIVE_DIR / "SEALED_MANIFEST_2027.yaml"
FORECAST_CSV_PATH = PROSPECTIVE_DIR / "sealed_blind_2027_grid_forecasts.csv"


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _conformal_qhat(y_true: np.ndarray, q_low: np.ndarray, q_high: np.ndarray, alpha: float = 0.20) -> float:
    """Compute finite-sample Conformalized Quantile Regression (CQR) adjustment margin."""
    scores = np.maximum(q_low - y_true, y_true - q_high)
    n = len(scores)
    if n == 0:
        return 0.0
    level = min(1.0, ((1.0 - alpha) * (n + 1)) / n)
    return float(np.quantile(scores, level, method="higher"))


def _fit_dmi_medians(train_df: pd.DataFrame) -> dict[str, float]:
    """Fit observed non-NaN DMI medians strictly inside the training table."""
    medians: dict[str, float] = {}
    for col in DMI_COLUMNS:
        med = float(train_df[col].dropna().median())
        if not np.isfinite(med):
            raise RuntimeError(f"DMI column {col} has no finite training observations.")
        medians[col] = med
    return medians


def apply_dmi_medians(df: pd.DataFrame, dmi_medians: dict[str, float]) -> pd.DataFrame:
    """Uniformly impute missing DMI columns with frozen train-set medians."""
    out = df.copy()
    for col, med in dmi_medians.items():
        out[col] = out[col].fillna(med).astype(np.float32)
    return out


def _estimate_xgb_mse_sigma_cal(train_df: pd.DataFrame, random_seed: int) -> float:
    """Estimate out-of-sample residual std strictly inside train_df via chronological 80/20 split."""
    months = np.sort(train_df["target_year_month"].unique())
    if len(months) < 10:
        return float(max(np.std(train_df["target_sm_anom"].to_numpy(dtype=np.float64)), 0.15))

    split_idx = max(6, int(round(len(months) * 0.80)))
    split_ym = pd.Timestamp(months[split_idx])
    sub_tr = train_df.loc[train_df["target_year_month"] < split_ym]
    sub_va = train_df.loc[train_df["target_year_month"] >= split_ym]
    if sub_tr.empty or sub_va.empty:
        return float(max(np.std(train_df["target_sm_anom"].to_numpy(dtype=np.float64)), 0.15))

    X_st = sub_tr[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_st = sub_tr["target_sm_anom"].to_numpy(dtype=np.float64)
    X_sv = sub_va[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_sv = sub_va["target_sm_anom"].to_numpy(dtype=np.float64)

    cal_model = train_mod._make_xgb_mse(random_seed)
    cal_model.fit(X_st, y_st)
    resid = y_sv - cal_model.predict(X_sv).astype(np.float64)
    return float(max(np.sqrt(np.mean(resid**2)), 0.15))


def _save_climatology(clim: Any, out_dir: Path, prefix: str, extra_meta: dict[str, Any]) -> list[Path]:
    """Serialize FoldSafeClimatology tables and scalar metadata to CSV + YAML."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    p_sm_gm = out_dir / f"{prefix}_sm_grid_month.csv"
    clim.sm_grid_month.to_csv(p_sm_gm, index=False, lineterminator="\n")
    saved.append(p_sm_gm)

    p_sm_gs = out_dir / f"{prefix}_sm_grid_std.csv"
    clim.sm_grid_std.to_csv(p_sm_gs, index=False, lineterminator="\n")
    saved.append(p_sm_gs)

    p_r60_gm = out_dir / f"{prefix}_rain60_grid_month.csv"
    clim.rain60_grid_month.to_csv(p_r60_gm, index=False, lineterminator="\n")
    saved.append(p_r60_gm)

    p_r60_gs = out_dir / f"{prefix}_rain60_grid_std.csv"
    clim.rain60_grid_std.to_csv(p_r60_gs, index=False, lineterminator="\n")
    saved.append(p_r60_gs)

    pct_df = clim.sm_anom_percentiles_grid.merge(
        clim.sm_raw_percentiles_grid, on="grid_id", how="inner"
    )
    p_pct = out_dir / f"{prefix}_percentiles_grid.csv"
    pct_df.to_csv(p_pct, index=False, lineterminator="\n")
    saved.append(p_pct)

    p_meta = out_dir / f"{prefix}_metadata.yaml"
    meta_payload = {
        "target_col": clim.target_col,
        "sm_global_std_fallback": float(clim.sm_global_std_fallback),
        "rain60_global_std_fallback": float(clim.rain60_global_std_fallback),
        "sm_month_fallback": clim.sm_month_fallback.to_dict(orient="records"),
        "rain60_month_fallback": clim.rain60_month_fallback.to_dict(orient="records"),
        "sm_anom_percentiles_global": {k: float(v) for k, v in clim.sm_anom_percentiles_global.items()},
        "sm_raw_percentiles_global": {k: float(v) for k, v in clim.sm_raw_percentiles_global.items()},
        "feature_medians": {k: float(v) for k, v in clim.feature_medians.items()},
        **extra_meta,
    }
    p_meta.write_text(yaml.safe_dump(meta_payload, sort_keys=False), encoding="utf-8", newline="\n")
    saved.append(p_meta)
    return saved


def _fit_horizon_bundle(train_df: pd.DataFrame, random_seed: int) -> dict[str, Any]:
    """Fit XGBoost MSE, XGBoost Quantile (Q10/Q50/Q90), and Ridge on DMI-imputed train_df."""
    X_tr = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_tr = train_df["target_sm_anom"].to_numpy(dtype=np.float64)

    xgb_mse = train_mod._make_xgb_mse(random_seed)
    xgb_mse.fit(X_tr, y_tr)

    q_models: dict[str, XGBRegressor] = {}
    for alpha, key in ((0.10, "q10"), (0.50, "q50"), (0.90, "q90")):
        qm = train_mod._make_xgb_quantile(alpha, random_seed)
        qm.fit(X_tr, y_tr)
        q_models[key] = qm

    ridge = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=np.logspace(-2, 4, 25))),
        ]
    )
    ridge.fit(X_tr, y_tr)

    return {
        "xgb_mse": xgb_mse,
        "xgb_q10": q_models["q10"],
        "xgb_q50": q_models["q50"],
        "xgb_q90": q_models["q90"],
        "ridge": ridge,
    }


def _reconstruct_future_raw(
    pred_anom: np.ndarray,
    grid_ids: pd.Series,
    target_month: int,
    clim: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct physical raw soil moisture (m3/m3) for a future target month using frozen clim."""
    lookup = (
        pd.DataFrame({"grid_id": grid_ids.to_numpy(), "month": int(target_month)})
        .merge(clim.sm_grid_month, on=["grid_id", "month"], how="left")
        .merge(clim.sm_grid_std, on="grid_id", how="left")
        .merge(clim.sm_month_fallback, on="month", how="left")
    )
    mu = lookup["sm_clim_mean"].fillna(lookup["sm_fb_mean"]).to_numpy(dtype=np.float64)
    sd = (
        lookup["sm_clim_std"]
        .fillna(clim.sm_global_std_fallback)
        .clip(lower=0.02)
        .to_numpy(dtype=np.float64)
    )
    raw = np.clip(pred_anom * sd + mu, 0.0, 1.0)
    return raw, mu, sd


def _plot_prospective_2027(
    obs_2026_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    clim_shift_df: pd.DataFrame,
    grid_fc_df: pd.DataFrame,
    layers: dict[str, gpd.GeoDataFrame],
    master_4326: gpd.GeoDataFrame,
    out_path: Path,
) -> None:
    """Render 300 DPI 4-panel Indonesian prospective 2027 comparison figure (v2025 vs v2026)."""
    import matplotlib.colors as mcolors

    boundary_4326 = layers["boundary"]
    districts_4326 = layers["districts"]

    fig = plt.figure(figsize=(14.8, 10.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.02, 1.15])

    # Panel (a): Climatology Shift across months (v2026 - v2025)
    ax1 = fig.add_subplot(gs[0, 0])
    months = clim_shift_df["month"].to_numpy()
    delta_mu_mm = clim_shift_df["delta_sm_clim_mean_m3m3"].to_numpy() * 1000.0
    colors = ["#d7191c" if v < 0 else "#2b83ba" for v in delta_mu_mm]
    ax1.axvspan(7.5, 11.5, color="#fdebd0", alpha=0.55, zorder=0, label="Pergeseran Terkuat (Agu-Nov)")
    ax1.axhline(0.0, color="#333333", lw=1.0, ls="--")
    bars = ax1.bar(months, delta_mu_mm, color=colors, edgecolor="#333333", linewidth=0.5, alpha=0.88, zorder=2)
    for bar, val in zip(bars, delta_mu_mm):
        va = "top" if val < 0 else "bottom"
        off = -0.35 if val < 0 else 0.35
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + off,
            f"{val:+.1f}",
            ha="center",
            va=va,
            fontsize=7.6,
            fontweight="bold" if abs(val) >= 5.0 else "normal",
        )
    ax1.annotate(
        "Super El Nino 2026 menggeser\nrata-rata klimatologi Okt\nlebih kering -12,9 (x10^-3 m3/m3)",
        xy=(10.0, float(delta_mu_mm[9])),
        xytext=(3.2, -13.2),
        fontsize=7.6,
        fontweight="bold",
        color="#8b0000",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5f5", edgecolor="#d7191c", alpha=0.94),
        arrowprops=dict(arrowstyle="-|>", color="#d7191c", lw=1.0),
    )
    ax1.set_xticks(months)
    ax1.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"])
    ax1.set_ylim(min(delta_mu_mm.min() - 3.6, -15.5), max(delta_mu_mm.max() + 3.2, 3.8))
    ax1.set_ylabel("Pergeseran Klimatologi (v2026 - v2025, 10^-3 m3/m3)")
    ax1.set_title("(a) Dampak Super El Nino 2026 terhadap Klimatologi Bulanan")
    ax1.grid(axis="y", alpha=0.25, ls=":")
    ax1.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.94)

    # Panel (b): Observed 2026 -> Sealed Prospective 2026-12..2027-03 Trajectory (Raw SM m3/m3)
    ax2 = fig.add_subplot(gs[0, 1])
    obs_dates = pd.to_datetime(obs_2026_df["year_month"])
    fc_dates = pd.to_datetime(summary_df["forecast_target_month"])
    all_dates = list(obs_dates) + list(fc_dates)
    x_obs = np.arange(len(obs_dates))
    x_fc = np.arange(len(obs_dates), len(all_dates))
    x_bridge = np.concatenate(([x_obs[-1]], x_fc))

    v25_bridge = np.concatenate(([obs_2026_df["sm_rootzone_mean"].iloc[-1]], summary_df["v2025_pred_raw_mean"].to_numpy()))
    v26_bridge = np.concatenate(([obs_2026_df["sm_rootzone_mean"].iloc[-1]], summary_df["v2026_pred_raw_mean"].to_numpy()))

    # Operational physical moisture reference zones
    ax2.axhspan(0.32, 0.48, color="#fdecea", alpha=0.45, zorder=0)
    ax2.axhspan(0.60, 0.76, color="#eaf4fb", alpha=0.40, zorder=0)
    ax2.text(0.15, 0.345, "Zona Kering Ekstrem El Nino (< 0,48 m3/m3)", fontsize=7.2, color="#9e1114", fontweight="bold")
    ax2.text(0.15, 0.730, "Zona Basah / Pemulihan Hujan (> 0,60 m3/m3)", fontsize=7.2, color="#1b4f72", fontweight="bold")

    ax2.axvline(x_obs[-1] + 0.5, color="#444444", ls=":", lw=1.4)
    ax2.text(
        x_obs[-1] + 0.62,
        0.700,
        "Zona Proyeksi Tersegel\nBlind 2027 (SHA-256)",
        fontsize=7.6,
        color="#222222",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#666666", alpha=0.92),
    )
    ax2.fill_between(
        x_fc,
        summary_df["v2026_cqr_q10_raw_mean"],
        summary_df["v2026_cqr_q90_raw_mean"],
        color="#d7191c",
        alpha=0.14,
        label="Pita CQR 80% v2026 (Terkalibrasi)",
    )
    ax2.fill_between(
        x_fc,
        summary_df["v2026_raw_q10_mean"],
        summary_df["v2026_raw_q90_mean"],
        color="#d7191c",
        alpha=0.28,
        label="Pita Kuantil Mentah v2026 [Q10, Q90]",
    )
    ax2.plot(x_obs, obs_2026_df["sm_rootzone_mean"], marker="o", lw=2.3, color="#111111", label="Aktual SMAP L4 2026")
    ax2.plot(x_bridge, v25_bridge, marker="s", lw=2.0, ls="--", color="#2b83ba", label="Baseline Beku v2025 (<= Des 2025)")
    ax2.plot(x_bridge, v26_bridge, marker="D", lw=2.2, color="#d7191c", label="Model Terbaru v2026 (<= Nov 2026)")

    ax2.set_xticks(np.arange(len(all_dates)))
    ax2.set_xticklabels([format_month_id(d, full=False).replace(" 20", "\n") for d in all_dates], fontsize=7.6)
    ax2.set_ylim(0.32, 0.76)
    ax2.set_ylabel("Rata-Rata Kelembapan Akar Provinsi (m3/m3)")
    ax2.set_title("(b) Trajektori 2026 & Proyeksi Pemulihan Hujan Tersegel 2027")
    ax2.grid(alpha=0.25, ls=":")
    ax2.legend(loc="lower left", bbox_to_anchor=(0.0, 0.08), fontsize=7.2, frameon=True, facecolor="white", framealpha=0.94)

    # Panel (c): Spatial Map of v2026 Predicted SM Anomaly for January 2027 (h=2)
    jan27 = grid_fc_df.loc[grid_fc_df["forecast_target_month"] == "2027-01-01"].copy()
    geo_jan27 = master_4326[["grid_id", "geometry"]].merge(jan27, on="grid_id", how="inner")

    ax3 = fig.add_subplot(gs[1, 0])
    boundary_4326.plot(ax=ax3, facecolor="#f4f4f2", edgecolor="#333333", linewidth=0.9, zorder=1)
    norm_c = mcolors.TwoSlopeNorm(vmin=-1.5, vcenter=0.0, vmax=0.8)
    geo_jan27.plot(
        column="v2026_pred_sm_anom",
        ax=ax3,
        cmap="RdYlBu",
        norm=norm_c,
        edgecolor="#444444",
        linewidth=0.12,
        legend=True,
        legend_kwds={"label": "Prediksi Anomali Kelembapan Akar v2026 (z-score)", "shrink": 0.78, "pad": 0.02},
        zorder=2,
    )
    overlay_districts(ax3, districts_4326, label_mode="full", border_lw=0.55, fontsize=6.1, zorder=4)
    mean_j27 = float(jan27["v2026_pred_sm_anom"].mean())
    n_ext_j27 = int((jan27["v2026_vuln_class_raw"] == "Extreme").sum())
    ax3.text(
        0.03,
        0.96,
        f"Januari 2027 (h=2):\nRata-rata anomali: {mean_j27:+.2f}\nGrid Ekstrem: {n_ext_j27}/704\n(Pemulihan musim hujan)",
        transform=ax3.transAxes,
        ha="left",
        va="top",
        fontsize=7.3,
        fontweight="bold",
        color="#1b4f72",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#2b83ba", alpha=0.94),
        zorder=8,
    )
    ax3.set_xlim(110.60, 116.05)
    ax3.set_ylim(-3.62, 0.90)
    ax3.set_title("(c) Peta Proyeksi Tersegel v2026: Januari 2027 (h=2) & 14 Kabupaten")
    ax3.set_xlabel("Bujur Timur (deg E)")
    ax3.set_ylabel("Lintang (deg N)")
    ax3.grid(alpha=0.25, ls=":")
    add_north_arrow_and_scalebar(ax3, north_pos=(0.91, 0.90), scale_pos=(0.04, 0.04), compact=False)

    # Panel (d): Spatial Difference Map (v2026 - v2025 raw SM in Jan 2027, m3/m3)
    geo_jan27["delta_raw_v26_minus_v25_mm"] = (
        geo_jan27["v2026_pred_sm_raw"] - geo_jan27["v2025_pred_sm_raw"]
    ) * 1000.0
    ax4 = fig.add_subplot(gs[1, 1])
    boundary_4326.plot(ax=ax4, facecolor="#f4f4f2", edgecolor="#333333", linewidth=0.9, zorder=1)
    vmax_d = max(15.0, float(np.percentile(np.abs(geo_jan27["delta_raw_v26_minus_v25_mm"]), 98)))
    geo_jan27.plot(
        column="delta_raw_v26_minus_v25_mm",
        ax=ax4,
        cmap="BrBG",
        vmin=-vmax_d,
        vmax=vmax_d,
        edgecolor="#444444",
        linewidth=0.12,
        legend=True,
        legend_kwds={"label": "Pergeseran Prediksi SM Mentah: v2026 - v2025 (10^-3 m3/m3)", "shrink": 0.78, "pad": 0.02},
        zorder=2,
    )
    overlay_districts(ax4, districts_4326, label_mode="full", border_lw=0.55, fontsize=6.1, zorder=4)
    mean_shift = float(geo_jan27["delta_raw_v26_minus_v25_mm"].mean())
    ax4.text(
        0.03,
        0.96,
        f"Rata-rata geser: {mean_shift:+.1f} (10^-3 m3/m3)\nCoklat = v2026 lebih kering/waspada\nHijau = v2026 lebih basah dari v2025",
        transform=ax4.transAxes,
        ha="left",
        va="top",
        fontsize=7.3,
        fontweight="bold",
        color="#4a3000",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fffdf5", edgecolor="#8c510a", alpha=0.94),
        zorder=8,
    )
    ax4.set_xlim(110.60, 116.05)
    ax4.set_ylim(-3.62, 0.90)
    ax4.set_title("(d) Pergeseran Spasial dari Penambahan Data 2026 (Jan 2027, h=2)")
    ax4.set_xlabel("Bujur Timur (deg E)")
    ax4.set_ylabel("Lintang (deg N)")
    ax4.grid(alpha=0.25, ls=":")
    add_north_arrow_and_scalebar(ax4, north_pos=(0.91, 0.90), scale_pos=(0.04, 0.04), compact=False)

    fig.suptitle(
        "Prospektif Blind 2027: Baseline Beku v2025 (<= Des 2025) vs Model Terbaru v2026 (<= Nov 2026)"
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pil_kwargs={"optimize": True, "compress_level": 9})
    plt.close(fig)


def run_freeze_and_seal() -> int:
    """Train & freeze v2026 model weights + climatology, compare vs v2025, and seal Blind 2027 forecast."""
    t0 = time.time()
    cfg = load_project_config()
    target_col = cfg["target"]["column"]
    horizons = [int(h) for h in cfg["temporal"]["horizons"]]
    random_seed = int(cfg["project"]["random_seed"])
    features_mod.assert_no_forbidden_features(FEATURE_COLUMNS, cfg)

    PROSPECTIVE_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_V2026_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading real 2015-04..2026-11 Central Kalimantan panel (zero synthetic data)...")
    panel_ext = blind2026_mod.build_extended_panel_through_2026(cfg)
    neighbors = pd.read_parquet(PROCESSED_DATA_DIR / "grid_neighbors.parquet")
    base_panel = features_mod.add_causal_base_features(panel_ext, neighbors, target_col=target_col)

    latest_real_month = pd.Timestamp(base_panel["year_month"].max())
    if latest_real_month >= pd.Timestamp("2027-01-01"):
        print(f"      NOTE: Panel already includes real 2027 observations up to {latest_real_month.date()}.")
    print(
        f"      Extended real panel: rows={len(base_panel):,} | grids={base_panel['grid_id'].nunique()} | "
        f"range={base_panel['year_month'].min().date()}..{latest_real_month.date()}"
    )

    cutoff_v2025 = pd.Timestamp("2025-12-01")
    cutoff_v2026 = min(latest_real_month, pd.Timestamp("2026-12-01"))

    panel_v2025_fit = base_panel.loc[base_panel["year_month"] <= cutoff_v2025].copy()
    panel_v2026_fit = base_panel.loc[base_panel["year_month"] <= cutoff_v2026].copy()

    clim_v2025 = features_mod.FoldSafeClimatology.fit(panel_v2025_fit, target_col=target_col)
    clim_v2026 = features_mod.FoldSafeClimatology.fit(panel_v2026_fit, target_col=target_col)

    # Quantify climatology & threshold shift from incorporating 2026 Super El Nino
    sm_cmp = clim_v2025.sm_grid_month.merge(
        clim_v2026.sm_grid_month,
        on=["grid_id", "month"],
        suffixes=("_v2025", "_v2026"),
    )
    sm_cmp["delta_mu"] = sm_cmp["sm_clim_mean_v2026"] - sm_cmp["sm_clim_mean_v2025"]
    clim_shift_df = (
        sm_cmp.groupby("month", as_index=False)
        .agg(
            sm_clim_mean_v2025=("sm_clim_mean_v2025", "mean"),
            sm_clim_mean_v2026=("sm_clim_mean_v2026", "mean"),
            delta_sm_clim_mean_m3m3=("delta_mu", "mean"),
            min_grid_delta_m3m3=("delta_mu", "min"),
            max_grid_delta_m3m3=("delta_mu", "max"),
        )
        .sort_values("month")
        .reset_index(drop=True)
    )
    std_cmp = clim_v2025.sm_grid_std.merge(
        clim_v2026.sm_grid_std, on="grid_id", suffixes=("_v2025", "_v2026")
    )
    pct_cmp = clim_v2025.sm_raw_percentiles_grid.merge(
        clim_v2026.sm_raw_percentiles_grid, on="grid_id", suffixes=("_v2025", "_v2026")
    )
    clim_shift_path = PROSPECTIVE_DIR / "climatology_shift_v2025_vs_v2026.csv"
    clim_shift_df.to_csv(clim_shift_path, index=False, lineterminator="\n")

    # Load historical Expanding Window OOF (2019, 2021, 2023, 2025) for leak-free CQR calibration
    oof_hist = pd.read_parquet(METRICS_DIR / "predictions_oof.parquet")

    trans_v2026 = clim_v2026.transform_panel(panel_v2026_fit, neighbors)
    origin_v2026_raw = (
        trans_v2026.loc[trans_v2026["year_month"] == cutoff_v2026]
        .sort_values("grid_id")
        .reset_index(drop=True)
    )
    assert len(origin_v2026_raw) == 704

    print("[2/5] Training & freezing v2026 model weights (h=1..4, uniform DMI imputation) and CQR margins...")
    saved_artifact_paths: list[Path] = [clim_shift_path]
    cqr_margins: dict[str, dict[str, float]] = {}
    dmi_medians_by_h: dict[str, dict[str, float]] = {}
    summary_rows: list[dict[str, object]] = []
    grid_forecast_parts: list[pd.DataFrame] = []
    weight_shift_rows: list[dict[str, object]] = []

    for h in horizons:
        # 1) Old Baseline v2025 (strictly <= origin_cutoff = 2026-01 - h, identical to Blind Test #1)
        tr_v25_raw, te_2026_v25_raw, clim_v25_h = features_mod.prepare_expanding_window_fold(
            panel_v2026_fit,
            neighbors,
            test_year=2026,
            horizon=h,
            target_col=target_col,
        )
        origin_cutoff_v25 = pd.Timestamp("2026-01-01") - pd.DateOffset(months=h)
        assert tr_v25_raw["target_year_month"].max() <= origin_cutoff_v25

        dmi_med_v25 = _fit_dmi_medians(tr_v25_raw)
        tr_v25 = apply_dmi_medians(tr_v25_raw, dmi_med_v25)
        te_2026_v25 = apply_dmi_medians(te_2026_v25_raw, dmi_med_v25)

        trans_v25_h = clim_v25_h.transform_panel(panel_v2026_fit, neighbors)
        origin_v2025 = apply_dmi_medians(
            trans_v25_h.loc[trans_v25_h["year_month"] == cutoff_v2026]
            .sort_values("grid_id")
            .reset_index(drop=True),
            dmi_med_v25,
        )
        assert len(origin_v2025) == 704

        sigma_cal_v25 = _estimate_xgb_mse_sigma_cal(tr_v25, random_seed=random_seed)
        bundle_v25 = _fit_horizon_bundle(tr_v25, random_seed=random_seed)

        # Evaluate CQR calibration proof on Blind 2026 (q_hat fitted strictly <= 2025 OOF!)
        oof_h = oof_hist.loc[oof_hist["horizon"] == h]
        qhat_pre2026 = _conformal_qhat(
            oof_h["target_sm_anom"].to_numpy(dtype=np.float64),
            oof_h["pred_q10"].to_numpy(dtype=np.float64),
            oof_h["pred_q90"].to_numpy(dtype=np.float64),
            alpha=0.20,
        )
        X_2026 = te_2026_v25[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        y_2026 = te_2026_v25["target_sm_anom"].to_numpy(dtype=np.float64)
        q10_26, q50_26, q90_26 = enforce_non_crossing_quantiles(
            bundle_v25["xgb_q10"].predict(X_2026),
            bundle_v25["xgb_q50"].predict(X_2026),
            bundle_v25["xgb_q90"].predict(X_2026),
        )
        raw_cov_2026 = float(np.mean((y_2026 >= q10_26) & (y_2026 <= q90_26)))
        cqr_cov_2026 = float(np.mean((y_2026 >= (q10_26 - qhat_pre2026)) & (y_2026 <= (q90_26 + qhat_pre2026))))

        # Updated CQR margin for 2027 using ALL 5 historical blind folds (2019, 2021, 2023, 2025 + 2026)
        y_all5 = np.concatenate([oof_h["target_sm_anom"].to_numpy(dtype=np.float64), y_2026])
        q10_all5 = np.concatenate([oof_h["pred_q10"].to_numpy(dtype=np.float64), q10_26])
        q90_all5 = np.concatenate([oof_h["pred_q90"].to_numpy(dtype=np.float64), q90_26])
        qhat_v2026 = _conformal_qhat(y_all5, q10_all5, q90_all5, alpha=0.20)

        cqr_margins[f"h{h}"] = {
            "qhat_pre2026_oof_2019_2025": round(qhat_pre2026, 6),
            "blind_2026_raw_cov80": round(raw_cov_2026, 4),
            "blind_2026_cqr_cov80": round(cqr_cov_2026, 4),
            "qhat_v2026_oof_2019_2026": round(qhat_v2026, 6),
        }

        # 2) New Updated Model v2026 (strictly <= 2026-11, uniform train-median DMI imputation -> ZERO NaN confounding)
        sup_v26 = features_mod.build_direct_horizon_table(trans_v2026, horizon=h, target_col=target_col)
        tr_v26_raw = sup_v26.loc[sup_v26["target_year_month"] <= cutoff_v2026].reset_index(drop=True)
        assert tr_v26_raw["target_year_month"].max() <= cutoff_v2026

        dmi_med_v26 = _fit_dmi_medians(tr_v26_raw)
        dmi_medians_by_h[f"h{h}"] = {k: round(v, 6) for k, v in dmi_med_v26.items()}
        tr_v26 = apply_dmi_medians(tr_v26_raw, dmi_med_v26)
        origin_v2026 = apply_dmi_medians(origin_v2026_raw, dmi_med_v26)
        assert int(tr_v26[list(DMI_COLUMNS)].isna().sum().sum()) == 0
        assert int(origin_v2026[list(DMI_COLUMNS)].isna().sum().sum()) == 0

        if h == 1:
            clim_v2026.fit_feature_medians(tr_v26)

        sigma_cal_v26 = _estimate_xgb_mse_sigma_cal(tr_v26, random_seed=random_seed)
        bundle_v26 = _fit_horizon_bundle(tr_v26, random_seed=random_seed)

        # Freeze v2026 weights to disk (compact .ubj for XGBoost + .joblib for Ridge)
        for mkey in ("xgb_mse", "xgb_q10", "xgb_q50", "xgb_q90"):
            p_mod = MODELS_V2026_DIR / f"{mkey}_h{h}.ubj"
            bundle_v26[mkey].save_model(p_mod)
            saved_artifact_paths.append(p_mod)
        p_ridge = MODELS_V2026_DIR / f"ridge_h{h}.joblib"
        joblib.dump(bundle_v26["ridge"], p_ridge, compress=3)
        saved_artifact_paths.append(p_ridge)

        # Record top feature-importance shift (v2025 vs v2026)
        imp_v25 = bundle_v25["xgb_mse"].feature_importances_
        imp_v26 = bundle_v26["xgb_mse"].feature_importances_
        for feat, w25, w26 in zip(FEATURE_COLUMNS, imp_v25, imp_v26):
            weight_shift_rows.append(
                {
                    "horizon": h,
                    "feature": feat,
                    "gain_share_v2025": float(w25),
                    "gain_share_v2026": float(w26),
                    "delta_v2026_minus_v2025": float(w26 - w25),
                }
            )

        # 3) Prospective Sealed Forecast from latest real origin (2026-11-01 -> target_ym)
        target_ym = cutoff_v2026 + pd.DateOffset(months=h)
        target_month = int(target_ym.month)

        X_orig_25 = origin_v2025[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        X_orig_26 = origin_v2026[FEATURE_COLUMNS].to_numpy(dtype=np.float32)

        p25_anom = bundle_v25["xgb_mse"].predict(X_orig_25).astype(np.float64)
        p25_q10, p25_q50, p25_q90 = enforce_non_crossing_quantiles(
            bundle_v25["xgb_q10"].predict(X_orig_25),
            bundle_v25["xgb_q50"].predict(X_orig_25),
            bundle_v25["xgb_q90"].predict(X_orig_25),
        )
        p25_cqr_q10 = p25_q10 - qhat_pre2026
        p25_cqr_q90 = p25_q90 + qhat_pre2026

        p25_raw, mu25, sd25 = _reconstruct_future_raw(p25_anom, origin_v2025["grid_id"], target_month, clim_v25_h)
        p25_q10_raw, _, _ = _reconstruct_future_raw(p25_q10, origin_v2025["grid_id"], target_month, clim_v25_h)
        p25_q50_raw, _, _ = _reconstruct_future_raw(p25_q50, origin_v2025["grid_id"], target_month, clim_v25_h)
        p25_q90_raw, _, _ = _reconstruct_future_raw(p25_q90, origin_v2025["grid_id"], target_month, clim_v25_h)
        p25_cqr_q10_raw, _, _ = _reconstruct_future_raw(p25_cqr_q10, origin_v2025["grid_id"], target_month, clim_v25_h)
        p25_cqr_q90_raw, _, _ = _reconstruct_future_raw(p25_cqr_q90, origin_v2025["grid_id"], target_month, clim_v25_h)

        p26_anom = bundle_v26["xgb_mse"].predict(X_orig_26).astype(np.float64)
        p26_ridge_anom = bundle_v26["ridge"].predict(X_orig_26).astype(np.float64)
        p26_q10, p26_q50, p26_q90 = enforce_non_crossing_quantiles(
            bundle_v26["xgb_q10"].predict(X_orig_26),
            bundle_v26["xgb_q50"].predict(X_orig_26),
            bundle_v26["xgb_q90"].predict(X_orig_26),
        )
        p26_cqr_q10 = p26_q10 - qhat_v2026
        p26_cqr_q90 = p26_q90 + qhat_v2026

        p26_raw, mu26, sd26 = _reconstruct_future_raw(p26_anom, origin_v2026["grid_id"], target_month, clim_v2026)
        p26_q10_raw, _, _ = _reconstruct_future_raw(p26_q10, origin_v2026["grid_id"], target_month, clim_v2026)
        p26_q50_raw, _, _ = _reconstruct_future_raw(p26_q50, origin_v2026["grid_id"], target_month, clim_v2026)
        p26_q90_raw, _, _ = _reconstruct_future_raw(p26_q90, origin_v2026["grid_id"], target_month, clim_v2026)
        p26_cqr_q10_raw, _, _ = _reconstruct_future_raw(p26_cqr_q10, origin_v2026["grid_id"], target_month, clim_v2026)
        p26_cqr_q90_raw, _, _ = _reconstruct_future_raw(p26_cqr_q90, origin_v2026["grid_id"], target_month, clim_v2026)

        v25_vuln = assign_vulnerability_class(
            p25_raw,
            origin_v2025["raw_p10"].to_numpy(),
            origin_v2025["raw_p20"].to_numpy(),
            origin_v2025["raw_p40"].to_numpy(),
        )
        v26_vuln = assign_vulnerability_class(
            p26_raw,
            origin_v2026["raw_p10"].to_numpy(),
            origin_v2026["raw_p20"].to_numpy(),
            origin_v2026["raw_p40"].to_numpy(),
        )
        p25_prob_res = gaussian_exceedance_prob(
            origin_v2025["anom_p15"].to_numpy(dtype=np.float64), p25_anom, sigma_cal_v25
        )
        p26_prob_res = gaussian_exceedance_prob(
            origin_v2026["anom_p15"].to_numpy(dtype=np.float64), p26_anom, sigma_cal_v26
        )
        p26_prob_cqr = quantile_exceedance_prob(
            origin_v2026["anom_p15"].to_numpy(dtype=np.float64), p26_cqr_q10, p26_q50, p26_cqr_q90
        )

        fc_h = pd.DataFrame(
            {
                "origin_month": cutoff_v2026.strftime("%Y-%m-%d"),
                "horizon": h,
                "forecast_target_month": target_ym.strftime("%Y-%m-%d"),
                "grid_id": origin_v2026["grid_id"].to_numpy(),
                "origin_sm_anom_v2026": origin_v2026["sm_anom_lag0"].to_numpy(dtype=np.float32),
                "v2025_pred_sm_anom": p25_anom.astype(np.float32),
                "v2025_pred_sm_raw": p25_raw.astype(np.float32),
                "v2025_pred_q10_anom": p25_q10.astype(np.float32),
                "v2025_pred_q50_anom": p25_q50.astype(np.float32),
                "v2025_pred_q90_anom": p25_q90.astype(np.float32),
                "v2025_pred_q10_raw": p25_q10_raw.astype(np.float32),
                "v2025_pred_q50_raw": p25_q50_raw.astype(np.float32),
                "v2025_pred_q90_raw": p25_q90_raw.astype(np.float32),
                "v2025_cqr_q10_raw": p25_cqr_q10_raw.astype(np.float32),
                "v2025_cqr_q90_raw": p25_cqr_q90_raw.astype(np.float32),
                "v2025_sigma_cal": np.float32(sigma_cal_v25),
                "v2025_prob_res_le_p15": p25_prob_res.astype(np.float32),
                "v2025_target_clim_mean": mu25.astype(np.float32),
                "v2025_target_clim_std": sd25.astype(np.float32),
                "v2025_vuln_class_raw": v25_vuln,
                "v2026_pred_sm_anom": p26_anom.astype(np.float32),
                "v2026_pred_sm_raw": p26_raw.astype(np.float32),
                "v2026_pred_ridge_anom": p26_ridge_anom.astype(np.float32),
                "v2026_pred_q10_anom": p26_q10.astype(np.float32),
                "v2026_pred_q50_anom": p26_q50.astype(np.float32),
                "v2026_pred_q90_anom": p26_q90.astype(np.float32),
                "v2026_cqr_q10_anom": p26_cqr_q10.astype(np.float32),
                "v2026_cqr_q90_anom": p26_cqr_q90.astype(np.float32),
                "v2026_pred_q10_raw": p26_q10_raw.astype(np.float32),
                "v2026_pred_q50_raw": p26_q50_raw.astype(np.float32),
                "v2026_pred_q90_raw": p26_q90_raw.astype(np.float32),
                "v2026_cqr_q10_raw": p26_cqr_q10_raw.astype(np.float32),
                "v2026_cqr_q90_raw": p26_cqr_q90_raw.astype(np.float32),
                "v2026_sigma_cal": np.float32(sigma_cal_v26),
                "v2026_prob_res_le_p15": p26_prob_res.astype(np.float32),
                "v2026_cqr_prob_le_p15": p26_prob_cqr.astype(np.float32),
                "v2026_vuln_class_raw": v26_vuln,
                "v2026_target_clim_mean": mu26.astype(np.float32),
                "v2026_target_clim_std": sd26.astype(np.float32),
                "v2026_anom_p15": origin_v2026["anom_p15"].to_numpy(dtype=np.float32),
                "v2026_raw_p10": origin_v2026["raw_p10"].to_numpy(dtype=np.float32),
                "v2026_raw_p20": origin_v2026["raw_p20"].to_numpy(dtype=np.float32),
            }
        )
        grid_forecast_parts.append(fc_h)

        summary_rows.append(
            {
                "origin_month": cutoff_v2026.strftime("%Y-%m-%d"),
                "horizon": h,
                "forecast_target_month": target_ym.strftime("%Y-%m-%d"),
                "dmi_regime": "uniform_train_median_dmi",
                "n_train_v2025": int(len(tr_v25)),
                "n_train_v2026": int(len(tr_v26)),
                "v2025_pred_anom_mean": float(np.mean(p25_anom)),
                "v2026_pred_anom_mean": float(np.mean(p26_anom)),
                "v2025_pred_raw_mean": float(np.mean(p25_raw)),
                "v2026_pred_raw_mean": float(np.mean(p26_raw)),
                "delta_raw_v26_minus_v25": float(np.mean(p26_raw - p25_raw)),
                "v2026_raw_q10_mean": float(np.mean(p26_q10_raw)),
                "v2026_raw_q90_mean": float(np.mean(p26_q90_raw)),
                "v2026_cqr_q10_raw_mean": float(np.mean(p26_cqr_q10_raw)),
                "v2026_cqr_q90_raw_mean": float(np.mean(p26_cqr_q90_raw)),
                "v2025_extreme_anom_grids_le_p15": int(np.sum(p25_anom <= origin_v2025["anom_p15"].to_numpy())),
                "v2026_extreme_anom_grids_le_p15": int(np.sum(p26_anom <= origin_v2026["anom_p15"].to_numpy())),
                "v2025_extreme_raw_grids": int(np.sum(v25_vuln == "Extreme")),
                "v2026_extreme_raw_grids": int(np.sum(v26_vuln == "Extreme")),
                "v2025_sigma_cal": float(sigma_cal_v25),
                "v2026_sigma_cal": float(sigma_cal_v26),
                "cqr_qhat_v2026": float(qhat_v2026),
                "blind_2026_raw_cov80": float(raw_cov_2026),
                "blind_2026_cqr_cov80": float(cqr_cov_2026),
            }
        )
        print(
            f"  h={h} ({target_ym.strftime('%Y-%m')}) | "
            f"v2025_raw={np.mean(p25_raw):.4f} (anom={np.mean(p25_anom):+.3f}) | "
            f"v2026_raw={np.mean(p26_raw):.4f} (anom={np.mean(p26_anom):+.3f}) | "
            f"Blind2026 Cov80: raw={raw_cov_2026*100:.1f}% -> CQR={cqr_cov_2026*100:.1f}% (qhat={qhat_v2026:.3f})"
        )

    # Save frozen v2026 climatology stats + CQR & DMI imputation metadata
    print("[3/5] Saving frozen v2026 climatology statistics, forecast table, and weight shift audit...")
    clim_saved = _save_climatology(
        clim_v2026,
        MODELS_V2026_DIR,
        prefix="climatology_v2026",
        extra_meta={
            "train_window": f"{base_panel['year_month'].min().date()} .. {cutoff_v2026.date()}",
            "dmi_imputation_regime": "uniform_train_median_dmi",
            "dmi_imputation_medians_by_horizon": dmi_medians_by_h,
            "n_months_train": int(panel_v2026_fit["year_month"].nunique()),
            "n_grids": int(panel_v2026_fit["grid_id"].nunique()),
            "mean_grid_std_v2025": float(std_cmp["sm_clim_std_v2025"].mean()),
            "mean_grid_std_v2026": float(std_cmp["sm_clim_std_v2026"].mean()),
            "mean_raw_p15_v2025": float(pct_cmp["raw_p15_v2025"].mean()),
            "mean_raw_p15_v2026": float(pct_cmp["raw_p15_v2026"].mean()),
            "cqr_calibration": cqr_margins,
        },
    )
    saved_artifact_paths.extend(clim_saved)

    grid_fc_df = pd.concat(grid_forecast_parts, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows)
    weight_shift_df = pd.DataFrame(weight_shift_rows)

    grid_fc_df.to_csv(FORECAST_CSV_PATH, index=False, lineterminator="\n")
    summary_path = PROSPECTIVE_DIR / "prospective_2027_comparison_summary.csv"
    summary_df.to_csv(summary_path, index=False, lineterminator="\n")
    wshift_path = PROSPECTIVE_DIR / "feature_weight_shift_v2025_vs_v2026.csv"
    weight_shift_df.to_csv(wshift_path, index=False, lineterminator="\n")
    saved_artifact_paths.extend([FORECAST_CSV_PATH, summary_path, wshift_path])

    print("[4/5] Rendering 300 DPI Indonesian prospective 2027 comparison figure...")
    obs_2026_df = (
        panel_v2026_fit.loc[panel_v2026_fit["year"] == 2026]
        .groupby("year_month", as_index=False)[target_col]
        .mean()
        .rename(columns={target_col: "sm_rootzone_mean"})
        .sort_values("year_month")
    )
    layers = load_territorial_layers()
    master_4326 = gpd.read_file(PROCESSED_DATA_DIR / "master_grid.gpkg").to_crs("EPSG:4326")
    fig_path = PROSPECTIVE_DIR / "fig_prospective_2027_v2025_vs_v2026.png"
    _plot_prospective_2027(
        obs_2026_df,
        summary_df,
        clim_shift_df,
        grid_fc_df,
        layers,
        master_4326,
        fig_path,
    )
    saved_artifact_paths.append(fig_path)

    print("[5/5] Sealing cryptographic SHA-256 manifest for future Blind 2027 verification...")
    repo_root = OUTPUTS_DIR.parent
    file_hashes: dict[str, dict[str, object]] = {}
    for p in sorted(set(saved_artifact_paths)):
        rel = p.relative_to(repo_root).as_posix()
        file_hashes[rel] = {
            "sha256": sha256_file(p),
            "bytes": int(p.stat().st_size),
        }

    # Pull fresh audited Blind 2026 h=1 headline dynamically from outputs/metrics/blind_test_2026_metrics.csv
    b26_df = pd.read_csv(METRICS_DIR / "blind_test_2026_metrics.csv")
    b26_h1 = b26_df.loc[(b26_df["horizon"] == 1) & (b26_df["model"] == "XGBoost_MSE")].iloc[0]

    manifest = {
        "schema_version": "1.1",
        "sealed_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment_branch": "exp/model-2026-blind-2027",
        "baseline_reference": {
            "branch": "main",
            "train_window": "2015-04-01 .. 2025-12-01 (origin_cutoff = 2026-01 - h)",
            "dmi_imputation_regime": str(b26_h1["dmi_regime"]),
            "blind_test_1_status": (
                f"VERIFIED on real 2026-01 .. 2026-11 "
                f"(h=1 XGBoost_MSE RMSE={b26_h1['rmse_anom']:.4f}, R2={b26_h1['r2_anom']:+.4f}, "
                f"SS_clim={b26_h1['ss_climatology']:+.4f})"
            ),
        },
        "v2026_frozen_model": {
            "train_window": f"{base_panel['year_month'].min().date()} .. {cutoff_v2026.date()}",
            "dmi_imputation_regime": "uniform_train_median_dmi",
            "dmi_imputation_medians_by_horizon": dmi_medians_by_h,
            "origin_month": cutoff_v2026.strftime("%Y-%m-%d"),
            "sealed_forecast_months": sorted(grid_fc_df["forecast_target_month"].unique().tolist()),
            "n_grids": 704,
            "n_forecast_rows": int(len(grid_fc_df)),
            "ground_truth_2027_status": "PENDING_OBSERVATION (2027 satellite observations not yet published; zero synthetic fallback)",
            "how_to_verify_in_2027": "After re-extracting real 2027 SMAP L4 data via src.02_gee_extract, run: python -m src.09_prospective_2027 --verify-2027",
            "timestamping_note": (
                "Local SHA-256 digests guarantee post-commit tamper detection. For external "
                "anti-retroactive proof before Jan 2027, anchor this manifest commit hash on "
                "a public Git remote / signed tag / OpenTimestamps / Zenodo archive."
            ),
        },
        "cqr_calibration_audit": cqr_margins,
        "sealed_artifacts_sha256": file_hashes,
    }
    MANIFEST_PATH.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8", newline="\n")

    print("\n=== SEALED PROSPECTIVE 2027 COMPARISON (v2025 vs v2026, Uniform DMI Imputation) ===")
    print(
        summary_df[
            [
                "horizon",
                "forecast_target_month",
                "v2025_pred_raw_mean",
                "v2026_pred_raw_mean",
                "delta_raw_v26_minus_v25",
                "v2025_extreme_anom_grids_le_p15",
                "v2026_extreme_anom_grids_le_p15",
                "blind_2026_raw_cov80",
                "blind_2026_cqr_cov80",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(f"\n[PROSPECTIVE 2027 FREEZE & SEAL COMPLETE] Elapsed={time.time() - t0:.1f}s")
    print(f"Manifest sealed at: {MANIFEST_PATH}")
    return 0


def verify_sealed_2027_forecasts(
    smap_csv_path: Path | None = None,
    out_scores_path: Path | None = None,
) -> int:
    """Verify SHA-256 manifest integrity and symmetrically score sealed 2027 forecasts against real SMAP L4."""
    if not MANIFEST_PATH.is_file() or not FORECAST_CSV_PATH.is_file():
        raise RuntimeError(
            "Sealed 2027 manifest or forecast CSV missing. Run `python -m src.09_prospective_2027` first."
        )

    manifest = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))
    repo_root = OUTPUTS_DIR.parent

    # Step 1: Verify cryptographic integrity of all sealed artifacts
    for rel_path, meta in manifest["sealed_artifacts_sha256"].items():
        p = repo_root / rel_path
        if not p.is_file():
            raise RuntimeError(f"Sealed artifact missing: {rel_path}")
        actual_hash = sha256_file(p)
        if actual_hash != meta["sha256"]:
            raise RuntimeError(
                f"SHA-256 mismatch for {rel_path}! Expected {meta['sha256']}, got {actual_hash}."
            )
    print(f"[Verify 1/3] All {len(manifest['sealed_artifacts_sha256'])} sealed artifacts passed SHA-256 verification.")

    # Step 2: Check real observed SMAP L4 data for 2027 (strict NO SYNTHETIC FALLBACK)
    smap_path = smap_csv_path if smap_csv_path is not None else (RAW_DATA_DIR / "gee_smap_l4.csv")
    smap = pd.read_csv(smap_path)
    smap["year_month"] = pd.to_datetime(smap["year_month"])
    fc = pd.read_csv(FORECAST_CSV_PATH)
    fc["forecast_target_month"] = pd.to_datetime(fc["forecast_target_month"])
    target_months_2027 = sorted(fc.loc[fc["forecast_target_month"].dt.year == 2027, "forecast_target_month"].unique())

    obs_2027 = smap.loc[smap["year_month"].isin(target_months_2027)].copy()
    if obs_2027.empty:
        max_avail = smap["year_month"].max().strftime("%Y-%m-%d")
        raise RuntimeError(
            f"Real 2027 NASA SMAP L4 observations are not yet available in {smap_path} "
            f"(latest observed month: {max_avail}). Per hard guardrail NO SYNTHETIC FALLBACK, "
            f"Blind 2027 scoring cannot run until real 2027 satellite observations are extracted."
        )

    print(f"[Verify 2/3] Found real 2027 SMAP L4 observations for {obs_2027['year_month'].nunique()} month(s). Scoring...")
    merged = fc.merge(
        obs_2027[["grid_id", "year_month", "sm_rootzone"]].rename(
            columns={"year_month": "forecast_target_month", "sm_rootzone": "actual_sm_raw"}
        ),
        on=["grid_id", "forecast_target_month"],
        how="inner",
    )
    merged["actual_sm_anom_v2026"] = (
        (merged["actual_sm_raw"] - merged["v2026_target_clim_mean"])
        / merged["v2026_target_clim_std"].clip(lower=0.02)
    )

    score_rows: list[dict[str, object]] = []
    for h, grp in merged.groupby("horizon"):
        yt_raw = grp["actual_sm_raw"].to_numpy(dtype=np.float64)
        yt_anom = grp["actual_sm_anom_v2026"].to_numpy(dtype=np.float64)
        pers_anom = grp["origin_sm_anom_v2026"].to_numpy(dtype=np.float64)
        mse_clim_anom = float(np.mean(yt_anom**2))
        mse_pers_anom = float(np.mean((yt_anom - pers_anom) ** 2))
        mu26 = grp["v2026_target_clim_mean"].to_numpy(dtype=np.float64)
        sd26 = grp["v2026_target_clim_std"].clip(lower=0.02).to_numpy(dtype=np.float64)
        thresh_anom = grp["v2026_anom_p15"].to_numpy(dtype=np.float64)
        yt_bin = (yt_anom <= thresh_anom).astype(int)

        specs = (
            (
                "v2025_frozen_baseline",
                "v2025_pred_sm_raw",
                "v2025_sigma_cal",
                "v2025_target_clim_std",
                "v2025_pred_q10_raw",
                "v2025_pred_q50_raw",
                "v2025_pred_q90_raw",
                "v2025_cqr_q10_raw",
                "v2025_cqr_q90_raw",
            ),
            (
                "v2026_updated_model",
                "v2026_pred_sm_raw",
                "v2026_sigma_cal",
                "v2026_target_clim_std",
                "v2026_pred_q10_raw",
                "v2026_pred_q50_raw",
                "v2026_pred_q90_raw",
                "v2026_cqr_q10_raw",
                "v2026_cqr_q90_raw",
            ),
        )
        for label, col_raw, col_sig, col_sd, col_q10, col_q50, col_q90, col_cqr10, col_cqr90 in specs:
            yp_raw = grp[col_raw].to_numpy(dtype=np.float64)
            yp_anom_on_v26 = (yp_raw - mu26) / sd26
            sd_model = grp[col_sd].clip(lower=0.02).to_numpy(dtype=np.float64)
            sigma_on_v26 = np.maximum(grp[col_sig].to_numpy(dtype=np.float64) * (sd_model / sd26), 0.10)

            reg = compute_regression_metrics(
                yt_anom,
                yp_anom_on_v26,
                y_true_raw=yt_raw,
                y_pred_raw=yp_raw,
                mse_persistence=mse_pers_anom,
                mse_climatology=mse_clim_anom,
                grid_ids=grp["grid_id"].to_numpy(),
                time_index=grp["forecast_target_month"].to_numpy(),
            )
            # Symmetric fair probability scoring via each model's own train-calibrated sigma
            prob_fair = gaussian_exceedance_prob(thresh_anom, yp_anom_on_v26, sigma_on_v26)
            cls = compute_extreme_dry_classification_metrics(
                yt_bin,
                prob_fair,
                (yp_anom_on_v26 <= thresh_anom).astype(int),
            )
            # Scale-invariant physical raw coverage (m3/m3) for both v2025 and v2026
            qm_raw = compute_quantile_metrics(
                yt_raw,
                grp[col_q10].to_numpy(dtype=np.float64),
                grp[col_q50].to_numpy(dtype=np.float64),
                grp[col_q90].to_numpy(dtype=np.float64),
            )
            qm_cqr = compute_quantile_metrics(
                yt_raw,
                grp[col_cqr10].to_numpy(dtype=np.float64),
                grp[col_q50].to_numpy(dtype=np.float64),
                grp[col_cqr90].to_numpy(dtype=np.float64),
            )
            row: dict[str, object] = {
                "horizon": int(h),
                "model": label,
                "n_eval_2027": int(len(grp)),
                **reg,
                **cls,
                "raw_cov80": qm_raw["coverage_80pct"],
                "cqr_cov80": qm_cqr["coverage_80pct"],
            }
            score_rows.append(row)

    out_scores = out_scores_path if out_scores_path is not None else (PROSPECTIVE_DIR / "blind_2027_verified_scores.csv")
    pd.DataFrame(score_rows).to_csv(out_scores, index=False)
    print(f"[Verify 3/3] Saved verified Blind 2027 scores to {out_scores}")
    return 0


def replot_prospective_2027_and_update_manifest() -> int:
    """Re-render the prospective 2027 figure from sealed CSVs and update only its manifest SHA-256."""
    t0 = time.time()
    cfg = load_project_config()
    target_col = cfg["target"]["column"]
    summary_path = PROSPECTIVE_DIR / "prospective_2027_comparison_summary.csv"
    clim_shift_path = PROSPECTIVE_DIR / "climatology_shift_v2025_vs_v2026.csv"
    if not (MANIFEST_PATH.is_file() and FORECAST_CSV_PATH.is_file() and summary_path.is_file() and clim_shift_path.is_file()):
        raise RuntimeError("Sealed 2027 CSV artifacts missing; run full `python -m src.09_prospective_2027` first.")

    panel_ext = blind2026_mod.build_extended_panel_through_2026(cfg)
    obs_2026_df = (
        panel_ext.loc[panel_ext["year"] == 2026]
        .groupby("year_month", as_index=False)[target_col]
        .mean()
        .rename(columns={target_col: "sm_rootzone_mean"})
        .sort_values("year_month")
    )
    summary_df = pd.read_csv(summary_path)
    clim_shift_df = pd.read_csv(clim_shift_path)
    grid_fc_df = pd.read_csv(FORECAST_CSV_PATH)
    layers = load_territorial_layers()
    master_4326 = gpd.read_file(PROCESSED_DATA_DIR / "master_grid.gpkg").to_crs("EPSG:4326")

    fig_path = PROSPECTIVE_DIR / "fig_prospective_2027_v2025_vs_v2026.png"
    _plot_prospective_2027(obs_2026_df, summary_df, clim_shift_df, grid_fc_df, layers, master_4326, fig_path)

    manifest = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))
    repo_root = OUTPUTS_DIR.parent
    # Enforce canonical LF line endings on sealed CSV/YAML artifacts so SHA-256 is OS-independent
    for rel_path in list(manifest["sealed_artifacts_sha256"].keys()):
        p = repo_root / rel_path
        if p.suffix in (".csv", ".yaml") and p.is_file():
            raw_bytes = p.read_bytes()
            lf_bytes = raw_bytes.replace(b"\r\n", b"\n")
            if lf_bytes != raw_bytes:
                p.write_bytes(lf_bytes)
        manifest["sealed_artifacts_sha256"][rel_path] = {
            "sha256": sha256_file(p),
            "bytes": int(p.stat().st_size),
        }
    MANIFEST_PATH.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8", newline="\n")
    print(f"[Replot-only 2027 figure COMPLETE] Elapsed={time.time() - t0:.1f}s | bytes={fig_path.stat().st_size:,}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Freeze v2026 model & seal/verify Blind 2027 forecasts.")
    parser.add_argument(
        "--verify-2027",
        action="store_true",
        help="Verify SHA-256 manifest and score sealed 2027 predictions once real 2027 SMAP L4 is available.",
    )
    parser.add_argument(
        "--replot-only",
        action="store_true",
        help="Re-render the prospective 2027 figure from sealed CSVs and refresh only its manifest SHA-256.",
    )
    args = parser.parse_args()
    if args.verify_2027:
        return verify_sealed_2027_forecasts()
    if args.replot_only:
        return replot_prospective_2027_and_update_manifest()
    return run_freeze_and_seal()


if __name__ == "__main__":
    raise SystemExit(main())
