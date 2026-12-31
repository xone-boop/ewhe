"""Phase 3: Multi-horizon training & evaluation (Expanding Window CV + Spatial Block CV)."""

from __future__ import annotations

import importlib
import json
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBRegressor

from src.config import METRICS_DIR, PROCESSED_DATA_DIR, load_project_config
from src.metrics_utils import (
    assign_vulnerability_class,
    compute_extreme_dry_classification_metrics,
    compute_quantile_metrics,
    compute_regression_metrics,
    enforce_non_crossing_quantiles,
    extract_entropy_tree_rules,
    gaussian_exceedance_prob,
    quantile_exceedance_prob,
)

features_mod = importlib.import_module("src.04_features")
FEATURE_COLUMNS: list[str] = list(features_mod.FEATURE_COLUMNS)


def _make_xgb_mse(random_seed: int) -> XGBRegressor:
    return XGBRegressor(
        objective="reg:squarederror",
        n_estimators=260,
        learning_rate=0.045,
        max_depth=4,
        min_child_weight=15,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        tree_method="hist",
        n_jobs=-1,
        random_state=random_seed,
    )


def _make_xgb_quantile(alpha: float, random_seed: int) -> XGBRegressor:
    return XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=alpha,
        n_estimators=220,
        learning_rate=0.045,
        max_depth=4,
        min_child_weight=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        tree_method="hist",
        n_jobs=-1,
        random_state=random_seed,
    )


def _estimate_train_calibrated_sigmas(
    train_df: pd.DataFrame,
    *,
    random_seed: int,
    feature_cols: list[str] | None = None,
) -> dict[str, float]:
    """Estimate out-of-sample residual std strictly inside train_df via a chronological 80/20 holdout.

    Ensures every point-regression model (Persistence, Climatology, Simple/Multiple OLS, Ridge,
    XGBoost_MSE) receives a fair, leak-free residual scale for exceedance probability estimation.
    """
    cols = feature_cols if feature_cols is not None else FEATURE_COLUMNS
    unique_months = sorted(pd.to_datetime(train_df["target_year_month"]).unique())
    if len(unique_months) < 10:
        return {
            k: 0.60
            for k in ("Persistence", "Climatology", "Simple_OLS", "Multiple_OLS", "Ridge", "XGBoost_MSE")
        }

    split_idx = max(5, int(0.80 * len(unique_months)))
    val_start = unique_months[split_idx]
    sub_tr = train_df.loc[pd.to_datetime(train_df["target_year_month"]) < val_start]
    sub_va = train_df.loc[pd.to_datetime(train_df["target_year_month"]) >= val_start]
    if sub_tr.empty or sub_va.empty:
        return {
            k: 0.60
            for k in ("Persistence", "Climatology", "Simple_OLS", "Multiple_OLS", "Ridge", "XGBoost_MSE")
        }

    X_tr = sub_tr[cols].to_numpy(dtype=np.float32)
    X_va = sub_va[cols].to_numpy(dtype=np.float32)
    y_tr = sub_tr["target_sm_anom"].to_numpy(dtype=np.float64)
    y_va = sub_va["target_sm_anom"].to_numpy(dtype=np.float64)

    va_preds: dict[str, np.ndarray] = {
        "Persistence": sub_va["sm_anom_lag0"].to_numpy(dtype=np.float64),
        "Climatology": np.zeros(len(sub_va), dtype=np.float64),
    }

    s_ols = Pipeline([("imputer", SimpleImputer(strategy="median")), ("ols", LinearRegression())])
    s_ols.fit(sub_tr[["sm_anom_lag0"]].to_numpy(dtype=np.float64), y_tr)
    va_preds["Simple_OLS"] = s_ols.predict(sub_va[["sm_anom_lag0"]].to_numpy(dtype=np.float64))

    m_ols = Pipeline([("imputer", SimpleImputer(strategy="median")), ("ols", LinearRegression())])
    m_ols.fit(X_tr, y_tr)
    va_preds["Multiple_OLS"] = m_ols.predict(X_va)

    rdg = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=np.logspace(-2, 4, 25))),
        ]
    )
    rdg.fit(X_tr, y_tr)
    va_preds["Ridge"] = rdg.predict(X_va)

    xgb_m = _make_xgb_mse(random_seed)
    xgb_m.fit(X_tr, y_tr)
    va_preds["XGBoost_MSE"] = xgb_m.predict(X_va).astype(np.float64)

    sigmas: dict[str, float] = {}
    for name, yp in va_preds.items():
        resid_rmse = float(np.sqrt(np.mean((y_va - yp) ** 2)))
        sigmas[name] = max(resid_rmse, 0.12)
    return sigmas


def _fit_and_predict_fold(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    random_seed: int,
    fit_surrogate: bool = True,
    feature_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Fit all locked baselines and XGBoost models strictly on train_df and predict on test_df."""
    cols = feature_cols if feature_cols is not None else FEATURE_COLUMNS
    X_train = train_df[cols].to_numpy(dtype=np.float32)
    X_test = test_df[cols].to_numpy(dtype=np.float32)
    y_train = train_df["target_sm_anom"].to_numpy(dtype=np.float64)

    sigmas_cal = _estimate_train_calibrated_sigmas(
        train_df, random_seed=random_seed, feature_cols=cols
    )

    # 1. Persistence & Climatology baselines
    preds: dict[str, np.ndarray] = {
        "Persistence": test_df["sm_anom_lag0"].to_numpy(dtype=np.float64),
        "Climatology": np.zeros(len(test_df), dtype=np.float64),
    }

    # 2. Simple OLS (1 feature: sm_anom_lag0)
    simple_ols = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("ols", LinearRegression())]
    )
    simple_ols.fit(train_df[["sm_anom_lag0"]].to_numpy(dtype=np.float64), y_train)
    preds["Simple_OLS"] = simple_ols.predict(test_df[["sm_anom_lag0"]].to_numpy(dtype=np.float64))

    # 3. Multiple OLS (all predictor groups)
    multi_ols = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("ols", LinearRegression())]
    )
    multi_ols.fit(X_train, y_train)
    preds["Multiple_OLS"] = multi_ols.predict(X_test)
    ols_model: LinearRegression = multi_ols.named_steps["ols"]
    ols_coefs = {
        "intercept": float(ols_model.intercept_),
        "coefficients": {col: float(c) for col, c in zip(cols, ols_model.coef_)},
    }

    # 4. Regularized Ridge Regression
    ridge = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=np.logspace(-2, 4, 25))),
        ]
    )
    ridge.fit(X_train, y_train)
    preds["Ridge"] = ridge.predict(X_test)

    # 5. Primary Model: XGBoost MSE
    xgb_mse = _make_xgb_mse(random_seed)
    xgb_mse.fit(X_train, y_train)
    preds["XGBoost_MSE"] = xgb_mse.predict(X_test).astype(np.float64)

    # 6. Quantile XGBoost (Q10, Q50, Q90)
    q_preds: dict[str, np.ndarray] = {}
    for alpha, key in ((0.10, "q10"), (0.50, "q50"), (0.90, "q90")):
        q_model = _make_xgb_quantile(alpha, random_seed)
        q_model.fit(X_train, y_train)
        q_preds[key] = q_model.predict(X_test).astype(np.float64)
    q10, q50, q90 = enforce_non_crossing_quantiles(q_preds["q10"], q_preds["q50"], q_preds["q90"])
    preds["XGBoost_Q50"] = q50

    # Fair probabilistic exceedance estimates:
    # - Point regression models each use their own train-calibrated residual std (sigma_cal)
    # - XGBoost_Q50 uses its own non-parametric quantile interval [Q10, Q50, Q90]
    thr_p15 = test_df["anom_p15"].to_numpy(dtype=np.float64)
    probs: dict[str, np.ndarray] = {}
    for m_name, yp in preds.items():
        if m_name == "XGBoost_Q50":
            probs[m_name] = quantile_exceedance_prob(thr_p15, q10, q50, q90)
        else:
            probs[m_name] = gaussian_exceedance_prob(thr_p15, yp, sigmas_cal[m_name])

    # 7. Surrogate DecisionTreeClassifier (criterion="entropy", max_depth=3) on Extreme Dry <= P15
    surrogate_prob = None
    surrogate_pred = None
    surrogate_clf = None
    if fit_surrogate:
        y_train_bin = (
            train_df["target_sm_anom"].to_numpy(dtype=np.float64)
            <= train_df["anom_p15"].to_numpy(dtype=np.float64)
        ).astype(int)
        imp = SimpleImputer(strategy="median")
        X_tr_imp = imp.fit_transform(X_train)
        X_te_imp = imp.transform(X_test)
        surrogate_clf = DecisionTreeClassifier(
            criterion="entropy",
            max_depth=3,
            min_samples_leaf=max(100, int(0.005 * len(train_df))),
            class_weight="balanced",
            random_state=random_seed,
        )
        surrogate_clf.fit(X_tr_imp, y_train_bin)
        surrogate_prob = surrogate_clf.predict_proba(X_te_imp)[:, 1]
        surrogate_pred = (surrogate_prob >= 0.50).astype(int)

    return {
        "preds": preds,
        "probs": probs,
        "sigmas_cal": sigmas_cal,
        "q10": q10,
        "q50": q50,
        "q90": q90,
        "ols_coefs": ols_coefs,
        "ridge_alpha": float(ridge.named_steps["ridge"].alpha_),
        "surrogate_prob": surrogate_prob,
        "surrogate_pred": surrogate_pred,
        "surrogate_clf": surrogate_clf,
    }


def _reconstruct_raw(pred_anom: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    mu = df["target_sm_clim_mean"].to_numpy(dtype=np.float64)
    sd = df["target_sm_clim_std"].to_numpy(dtype=np.float64)
    return np.clip(mu + sd * np.asarray(pred_anom, dtype=np.float64), 0.0, 1.0)


def main() -> int:
    t0 = time.time()
    cfg = load_project_config()
    target_col = cfg["target"]["column"]
    horizons = [int(h) for h in cfg["temporal"]["horizons"]]
    folds = cfg["validation"]["expanding_window_folds"]
    random_seed = int(cfg["project"]["random_seed"])

    features_mod.assert_no_forbidden_features(FEATURE_COLUMNS, cfg)

    panel = pd.read_parquet(PROCESSED_DATA_DIR / "kalteng_panel.parquet")
    neighbors = pd.read_parquet(PROCESSED_DATA_DIR / "grid_neighbors.parquet")
    base_panel = features_mod.add_causal_base_features(panel, neighbors, target_col=target_col)

    print(
        f"[Phase 3] Target={target_col} | features={len(FEATURE_COLUMNS)} | "
        f"horizons={horizons} | expanding_folds={len(folds)} | spatial_blocks=5"
    )

    fold_metric_rows: list[dict[str, object]] = []
    oof_frames: list[pd.DataFrame] = []
    ols_h1_by_fold: dict[str, dict[str, Any]] = {}
    surrogate_rules_by_h: dict[int, dict[str, Any]] = {}

    # 1. Expanding Window Temporal CV (Primary Validation)
    for h in horizons:
        print(f"\n--- Expanding Window Temporal CV | Horizon h = {h} ---")
        for fold_cfg in folds:
            fold_name = str(fold_cfg["name"])
            test_year = int(fold_cfg["test_year"])
            tr_df, te_df, _ = features_mod.prepare_expanding_window_fold(
                base_panel,
                neighbors,
                test_year=test_year,
                horizon=h,
                target_col=target_col,
            )

            res = _fit_and_predict_fold(tr_df, te_df, random_seed=random_seed, fit_surrogate=True)
            if h == 1:
                ols_h1_by_fold[fold_name] = res["ols_coefs"]
            if test_year == folds[-1]["test_year"] and res["surrogate_clf"] is not None:
                rules, splits = extract_entropy_tree_rules(res["surrogate_clf"], FEATURE_COLUMNS)
                surrogate_rules_by_h[h] = {
                    "horizon": h,
                    "trained_on_fold": fold_name,
                    "n_train": int(len(tr_df)),
                    "splits": splits,
                    "rules": rules,
                }

            y_true_anom = te_df["target_sm_anom"].to_numpy(dtype=np.float64)
            y_true_raw = te_df["target_sm_raw"].to_numpy(dtype=np.float64)
            grid_ids = te_df["grid_id"].to_numpy()
            time_idx = te_df["target_year_month"]

            mse_pers = float(np.mean((y_true_anom - res["preds"]["Persistence"]) ** 2))
            mse_clim = float(np.mean((y_true_anom - res["preds"]["Climatology"]) ** 2))

            y_true_bin_p15 = (y_true_anom <= te_df["anom_p15"].to_numpy(dtype=np.float64)).astype(int)
            q_metrics = compute_quantile_metrics(y_true_anom, res["q10"], res["q50"], res["q90"])

            for model_name, y_pred_anom in res["preds"].items():
                y_pred_raw = _reconstruct_raw(y_pred_anom, te_df)
                reg_m = compute_regression_metrics(
                    y_true_anom,
                    y_pred_anom,
                    y_true_raw=y_true_raw,
                    y_pred_raw=y_pred_raw,
                    mse_persistence=mse_pers,
                    mse_climatology=mse_clim,
                    grid_ids=grid_ids,
                    time_index=time_idx,
                )
                row: dict[str, object] = {
                    "cv_scheme": "expanding_window",
                    "horizon": h,
                    "fold": fold_name,
                    "test_year": test_year,
                    "model": model_name,
                    "n_train": int(len(tr_df)),
                    "n_test": int(len(te_df)),
                    **reg_m,
                }
                cls_m = compute_extreme_dry_classification_metrics(
                    y_true_bin_p15,
                    res["probs"][model_name],
                    (y_pred_anom <= te_df["anom_p15"].to_numpy(dtype=np.float64)).astype(int),
                )
                row.update(cls_m)
                if model_name == "XGBoost_Q50":
                    row.update(q_metrics)
                fold_metric_rows.append(row)

            # Log Surrogate Decision Tree classification performance
            surr_cls = compute_extreme_dry_classification_metrics(
                y_true_bin_p15, res["surrogate_prob"], res["surrogate_pred"]
            )
            fold_metric_rows.append(
                {
                    "cv_scheme": "expanding_window",
                    "horizon": h,
                    "fold": fold_name,
                    "test_year": test_year,
                    "model": "Surrogate_Entropy_DT",
                    "n_train": int(len(tr_df)),
                    "n_test": int(len(te_df)),
                    **surr_cls,
                }
            )

            # Build OOF prediction table (for Phase 4 VIIRS Lift, False Negatives, and Phase 5 maps)
            pred_xgb_raw = _reconstruct_raw(res["preds"]["XGBoost_MSE"], te_df)
            pred_q10_raw = _reconstruct_raw(res["q10"], te_df)
            pred_q50_raw = _reconstruct_raw(res["q50"], te_df)
            pred_q90_raw = _reconstruct_raw(res["q90"], te_df)

            oof_part = pd.DataFrame(
                {
                    "fold": fold_name,
                    "horizon": np.int8(h),
                    "grid_id": te_df["grid_id"].astype(str),
                    "spatial_block_id": te_df["spatial_block_id"].astype(np.int8),
                    "origin_year_month": te_df["year_month"],
                    "target_year_month": te_df["target_year_month"],
                    "target_year": te_df["target_year"].astype(np.int16),
                    "target_month": te_df["target_month"].astype(np.int8),
                    "centroid_lat": te_df["centroid_lat"].astype(np.float32),
                    "centroid_lon": te_df["centroid_lon"].astype(np.float32),
                    "peat_fraction": te_df["peat_fraction"].astype(np.float32),
                    "peat_thickness_cm": te_df["peat_thickness_cm"].astype(np.float32),
                    "rain_60d_origin": te_df["rain_60d"].astype(np.float32),
                    "target_rain_60d": te_df["target_rain_60d"].astype(np.float32),
                    "target_sm_anom": y_true_anom.astype(np.float32),
                    "target_sm_raw": y_true_raw.astype(np.float32),
                    "target_sm_clim_mean": te_df["target_sm_clim_mean"].astype(np.float32),
                    "target_sm_clim_std": te_df["target_sm_clim_std"].astype(np.float32),
                    "target_viirs_hotspot_count": te_df["target_viirs_hotspot_count"].astype(np.int32),
                    "target_viirs_frp_sum": te_df["target_viirs_frp_sum"].astype(np.float32),
                    "anom_p10": te_df["anom_p10"].astype(np.float32),
                    "anom_p15": te_df["anom_p15"].astype(np.float32),
                    "anom_p20": te_df["anom_p20"].astype(np.float32),
                    "anom_p40": te_df["anom_p40"].astype(np.float32),
                    "raw_p10": te_df["raw_p10"].astype(np.float32),
                    "raw_p15": te_df["raw_p15"].astype(np.float32),
                    "raw_p20": te_df["raw_p20"].astype(np.float32),
                    "raw_p40": te_df["raw_p40"].astype(np.float32),
                    "pred_persistence": res["preds"]["Persistence"].astype(np.float32),
                    "pred_climatology": res["preds"]["Climatology"].astype(np.float32),
                    "pred_simple_ols": res["preds"]["Simple_OLS"].astype(np.float32),
                    "pred_multiple_ols": res["preds"]["Multiple_OLS"].astype(np.float32),
                    "pred_ridge": res["preds"]["Ridge"].astype(np.float32),
                    "pred_xgb_mse": res["preds"]["XGBoost_MSE"].astype(np.float32),
                    "pred_xgb_raw": pred_xgb_raw.astype(np.float32),
                    "pred_q10": res["q10"].astype(np.float32),
                    "pred_q50": res["q50"].astype(np.float32),
                    "pred_q90": res["q90"].astype(np.float32),
                    "pred_q10_raw": pred_q10_raw.astype(np.float32),
                    "pred_q50_raw": pred_q50_raw.astype(np.float32),
                    "pred_q90_raw": pred_q90_raw.astype(np.float32),
                    "interval_width_anom": (res["q90"] - res["q10"]).astype(np.float32),
                    "interval_width_raw": (pred_q90_raw - pred_q10_raw).astype(np.float32),
                    "prob_persistence": res["probs"]["Persistence"].astype(np.float32),
                    "prob_climatology": res["probs"]["Climatology"].astype(np.float32),
                    "prob_simple_ols": res["probs"]["Simple_OLS"].astype(np.float32),
                    "prob_multiple_ols": res["probs"]["Multiple_OLS"].astype(np.float32),
                    "prob_ridge": res["probs"]["Ridge"].astype(np.float32),
                    "prob_xgb_mse": res["probs"]["XGBoost_MSE"].astype(np.float32),
                    "prob_xgb_q50": res["probs"]["XGBoost_Q50"].astype(np.float32),
                    "prob_extreme_dry_p15": res["probs"]["XGBoost_MSE"].astype(np.float32),
                    "prob_surrogate_dt": res["surrogate_prob"].astype(np.float32),
                    "vuln_class_anom": assign_vulnerability_class(
                        res["preds"]["XGBoost_MSE"],
                        te_df["anom_p10"].to_numpy(),
                        te_df["anom_p20"].to_numpy(),
                        te_df["anom_p40"].to_numpy(),
                    ),
                    "vuln_class_raw": assign_vulnerability_class(
                        pred_xgb_raw,
                        te_df["raw_p10"].to_numpy(),
                        te_df["raw_p20"].to_numpy(),
                        te_df["raw_p40"].to_numpy(),
                    ),
                }
            )
            oof_frames.append(oof_part)

            xgb_row = [
                r for r in fold_metric_rows if r["fold"] == fold_name and r["horizon"] == h and r["model"] == "XGBoost_MSE"
            ][-1]
            print(
                f"  {fold_name:24s} | XGB R2={xgb_row['r2_anom']:+.3f} | "
                f"RMSE={xgb_row['rmse_anom']:.3f} | SS_pers={xgb_row['ss_persistence']:+.3f} | "
                f"SS_clim={xgb_row['ss_climatology']:+.3f} | PR-AUC={xgb_row['pr_auc']:.3f} | "
                f"Cov80={q_metrics['coverage_80pct']*100:.1f}%"
            )

    oof_df = pd.concat(oof_frames, ignore_index=True)
    fold_metrics_df = pd.DataFrame(fold_metric_rows)

    # Aggregate OOF Summary Metrics across all 4 expanding folds per (horizon, model)
    summary_rows: list[dict[str, object]] = []
    model_col_map = {
        "Persistence": ("pred_persistence", "prob_persistence"),
        "Climatology": ("pred_climatology", "prob_climatology"),
        "Simple_OLS": ("pred_simple_ols", "prob_simple_ols"),
        "Multiple_OLS": ("pred_multiple_ols", "prob_multiple_ols"),
        "Ridge": ("pred_ridge", "prob_ridge"),
        "XGBoost_MSE": ("pred_xgb_mse", "prob_xgb_mse"),
        "XGBoost_Q50": ("pred_q50", "prob_xgb_q50"),
    }
    for h in horizons:
        sub = oof_df.loc[oof_df["horizon"] == h]
        yt = sub["target_sm_anom"].to_numpy(dtype=np.float64)
        yt_raw = sub["target_sm_raw"].to_numpy(dtype=np.float64)
        gids = sub["grid_id"].to_numpy()
        t_idx = sub["target_year_month"]
        mse_pers = float(np.mean((yt - sub["pred_persistence"].to_numpy(dtype=np.float64)) ** 2))
        mse_clim = float(np.mean((yt - sub["pred_climatology"].to_numpy(dtype=np.float64)) ** 2))
        yt_bin = (yt <= sub["anom_p15"].to_numpy(dtype=np.float64)).astype(int)
        q_m = compute_quantile_metrics(
            yt, sub["pred_q10"].to_numpy(), sub["pred_q50"].to_numpy(), sub["pred_q90"].to_numpy()
        )
        for model_name, (pcol, prob_col) in model_col_map.items():
            yp = sub[pcol].to_numpy(dtype=np.float64)
            yp_raw = _reconstruct_raw(yp, sub)
            reg_m = compute_regression_metrics(
                yt,
                yp,
                y_true_raw=yt_raw,
                y_pred_raw=yp_raw,
                mse_persistence=mse_pers,
                mse_climatology=mse_clim,
                grid_ids=gids,
                time_index=t_idx,
            )
            prob = sub[prob_col].to_numpy(dtype=np.float64)
            cls_m = compute_extreme_dry_classification_metrics(
                yt_bin, prob, (yp <= sub["anom_p15"].to_numpy(dtype=np.float64)).astype(int)
            )
            row = {"cv_scheme": "expanding_window_oof", "horizon": h, "model": model_name, "n_test": int(len(sub)), **reg_m, **cls_m}
            if model_name == "XGBoost_Q50":
                row.update(q_m)
            summary_rows.append(row)

        surr_cls = compute_extreme_dry_classification_metrics(
            yt_bin,
            sub["prob_surrogate_dt"].to_numpy(dtype=np.float64),
            (sub["prob_surrogate_dt"].to_numpy(dtype=np.float64) >= 0.50).astype(int),
        )
        summary_rows.append(
            {
                "cv_scheme": "expanding_window_oof",
                "horizon": h,
                "model": "Surrogate_Entropy_DT",
                "n_test": int(len(sub)),
                **surr_cls,
            }
        )

    summary_df = pd.DataFrame(summary_rows)

    # 2. Spatio-Temporal Block CV (5 unseen blocks x 4 unseen future years = 20 strict folds/horizon)
    # Eliminates both cross-block neighbor leakage and global-climate temporal synchronicity leakage.
    print("\n--- Spatio-Temporal Block CV (5 unseen blocks x 4 future years, zero space/time leak) ---")
    spatial_rows: list[dict[str, object]] = []
    block_ids = sorted(int(b) for b in base_panel["spatial_block_id"].unique())
    test_years = [int(f["test_year"]) for f in folds]
    for h in horizons:
        block_oof_parts: list[pd.DataFrame] = []
        for ty in test_years:
            for blk in block_ids:
                tr_df, te_df, _ = features_mod.prepare_spatio_temporal_block_fold(
                    base_panel,
                    neighbors,
                    test_block_id=blk,
                    test_year=ty,
                    horizon=h,
                    target_col=target_col,
                )
                res = _fit_and_predict_fold(tr_df, te_df, random_seed=random_seed, fit_surrogate=False)
                part = pd.DataFrame(
                    {
                        "spatial_block_id": np.int8(blk),
                        "target_year_month": te_df["target_year_month"],
                        "grid_id": te_df["grid_id"].astype(str),
                        "target_sm_anom": te_df["target_sm_anom"].to_numpy(dtype=np.float64),
                        "target_sm_raw": te_df["target_sm_raw"].to_numpy(dtype=np.float64),
                        "target_sm_clim_mean": te_df["target_sm_clim_mean"].to_numpy(dtype=np.float64),
                        "target_sm_clim_std": te_df["target_sm_clim_std"].to_numpy(dtype=np.float64),
                        "anom_p15": te_df["anom_p15"].to_numpy(dtype=np.float64),
                        "pred_persistence": res["preds"]["Persistence"],
                        "pred_climatology": res["preds"]["Climatology"],
                        "pred_simple_ols": res["preds"]["Simple_OLS"],
                        "pred_multiple_ols": res["preds"]["Multiple_OLS"],
                        "pred_ridge": res["preds"]["Ridge"],
                        "pred_xgb_mse": res["preds"]["XGBoost_MSE"],
                        "pred_q10": res["q10"],
                        "pred_q50": res["q50"],
                        "pred_q90": res["q90"],
                        "prob_persistence": res["probs"]["Persistence"],
                        "prob_climatology": res["probs"]["Climatology"],
                        "prob_simple_ols": res["probs"]["Simple_OLS"],
                        "prob_multiple_ols": res["probs"]["Multiple_OLS"],
                        "prob_ridge": res["probs"]["Ridge"],
                        "prob_xgb_mse": res["probs"]["XGBoost_MSE"],
                        "prob_xgb_q50": res["probs"]["XGBoost_Q50"],
                    }
                )
                block_oof_parts.append(part)

        sp_oof = pd.concat(block_oof_parts, ignore_index=True)
        yt = sp_oof["target_sm_anom"].to_numpy(dtype=np.float64)
        yt_raw = sp_oof["target_sm_raw"].to_numpy(dtype=np.float64)
        gids = sp_oof["grid_id"].to_numpy()
        t_idx_sp = sp_oof["target_year_month"]
        mse_pers = float(np.mean((yt - sp_oof["pred_persistence"].to_numpy()) ** 2))
        mse_clim = float(np.mean((yt - sp_oof["pred_climatology"].to_numpy()) ** 2))
        yt_bin = (yt <= sp_oof["anom_p15"].to_numpy()).astype(int)
        q_m = compute_quantile_metrics(
            yt, sp_oof["pred_q10"].to_numpy(), sp_oof["pred_q50"].to_numpy(), sp_oof["pred_q90"].to_numpy()
        )
        for model_name, (pcol, prob_col) in model_col_map.items():
            yp = sp_oof[pcol].to_numpy(dtype=np.float64)
            yp_raw = _reconstruct_raw(yp, sp_oof)
            reg_m = compute_regression_metrics(
                yt,
                yp,
                y_true_raw=yt_raw,
                y_pred_raw=yp_raw,
                mse_persistence=mse_pers,
                mse_climatology=mse_clim,
                grid_ids=gids,
                time_index=t_idx_sp,
            )
            prob = sp_oof[prob_col].to_numpy(dtype=np.float64)
            cls_m = compute_extreme_dry_classification_metrics(
                yt_bin, prob, (yp <= sp_oof["anom_p15"].to_numpy()).astype(int)
            )
            row = {"cv_scheme": "spatio_temporal_block_cv", "horizon": h, "model": model_name, "n_test": int(len(sp_oof)), **reg_m, **cls_m}
            if model_name == "XGBoost_Q50":
                row.update(q_m)
            spatial_rows.append(row)

        xgb_sp = [r for r in spatial_rows if r["horizon"] == h and r["model"] == "XGBoost_MSE"][-1]
        print(
            f"  Spatio-Temporal Block CV h={h} | XGB R2={xgb_sp['r2_anom']:+.3f} | "
            f"RMSE={xgb_sp['rmse_anom']:.3f} | SS_pers={xgb_sp['ss_persistence']:+.3f} | "
            f"SS_clim={xgb_sp['ss_climatology']:+.3f} | Cov80={q_m['coverage_80pct']*100:.1f}%"
        )

    spatial_df = pd.DataFrame(spatial_rows)

    # Save official Phase 3 artifacts to outputs/metrics/
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(METRICS_DIR / "summary_metrics.csv", index=False)
    fold_metrics_df.to_csv(METRICS_DIR / "fold_metrics.csv", index=False)
    spatial_df.to_csv(METRICS_DIR / "spatial_block_metrics.csv", index=False)
    oof_df.to_parquet(METRICS_DIR / "predictions_oof.parquet", index=False)

    # Explicit Multiple OLS Equation for h=1 (latest full train fold + mean across folds)
    latest_fold_name = str(folds[-1]["name"])
    latest_ols = ols_h1_by_fold[latest_fold_name]
    terms = [f"{latest_ols['intercept']:+.4f}"] + [
        f"{coef:+.4f}*{feat}" for feat, coef in latest_ols["coefficients"].items()
    ]
    ols_payload = {
        "horizon": 1,
        "target": f"{target_col}_anom(t+1)",
        "primary_fold_equation_source": latest_fold_name,
        "equation_text": "Y_hat = " + " ".join(terms),
        "primary_fold_intercept": latest_ols["intercept"],
        "primary_fold_coefficients": latest_ols["coefficients"],
        "by_fold": ols_h1_by_fold,
    }
    (METRICS_DIR / "ols_equation_h1.json").write_text(
        json.dumps(ols_payload, indent=2), encoding="utf-8"
    )

    # Surrogate Entropy Decision Tree rules text & JSON
    (METRICS_DIR / "decision_rules_entropy.json").write_text(
        json.dumps(surrogate_rules_by_h, indent=2), encoding="utf-8"
    )
    txt_lines = [
        "SURROGATE DECISION TREE RULES (criterion=entropy, max_depth=3)",
        f"Target binary class: Extreme Dry ({target_col}_anom(t+h) <= historical grid P15)",
        "",
    ]
    for h in horizons:
        info = surrogate_rules_by_h[h]
        txt_lines.append(f"=== HORIZON h = {h} month(s) (trained on {info['trained_on_fold']}, n={info['n_train']:,}) ===")
        txt_lines.append("Top Information Gain Splits:")
        for sp in info["splits"]:
            txt_lines.append(
                f"  [depth={sp['depth']}] {sp['feature']} <= {sp['threshold']:.3f} | "
                f"Entropy={sp['entropy_before']:.4f} | InfoGain={sp['information_gain']:.4f} | n={sp['n_samples']:,}"
            )
        txt_lines.append("Extracted IF-THEN Decision Rules:")
        for idx, rl in enumerate(info["rules"], start=1):
            txt_lines.append(f"  Rule {idx}: {rl['rule_text']}")
        txt_lines.append("")
    (METRICS_DIR / "decision_rules_entropy.txt").write_text(
        "\n".join(txt_lines), encoding="utf-8"
    )

    # Gate 3 anti-leakage sanity check: flag unrealistic R2 > 0.96 at h >= 2 (AGENTS.md Section 2.4)
    for h in horizons:
        if h >= 2:
            r2_xgb = float(
                summary_df.loc[
                    (summary_df["horizon"] == h) & (summary_df["model"] == "XGBoost_MSE"), "r2_anom"
                ].iloc[0]
            )
            if r2_xgb > 0.96:
                raise RuntimeError(
                    f"Gate 3 leakage alert: suspiciously high R2={r2_xgb:.4f} at h={h}!"
                )

    elapsed = time.time() - t0
    print(f"\n[Phase 3 COMPLETE] Elapsed={elapsed:.1f}s | OOF rows={len(oof_df):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
