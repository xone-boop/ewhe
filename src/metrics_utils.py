"""Evaluation metrics, quantile calibration, decision-rule extraction, and VIIRS lift."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    fbeta_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.tree import DecisionTreeClassifier


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    """Compute mean quantile pinball (check) loss for quantile alpha in (0, 1)."""
    diff = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


def enforce_non_crossing_quantiles(
    q10: np.ndarray, q50: np.ndarray, q90: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort predicted quantiles row-wise to prevent quantile crossing."""
    stacked = np.vstack([q10, q50, q90])
    sorted_q = np.sort(stacked, axis=0)
    return sorted_q[0], sorted_q[1], sorted_q[2]


def _moving_block_bootstrap_ci(
    monthly_series: np.ndarray,
    *,
    block_len: int = 3,
    n_bootstrap: int = 1000,
    random_seed: int = 42,
) -> tuple[float, float]:
    """Compute 95% moving-block bootstrap CI for temporally autocorrelated monthly means."""
    arr = np.asarray(monthly_series, dtype=np.float64)
    n = len(arr)
    if n <= 1:
        val = float(arr[0]) if n == 1 else float("nan")
        return val, val
    b_len = max(1, min(int(block_len), n))
    n_blocks = int(np.ceil(n / b_len))
    max_start = n - b_len
    rng = np.random.default_rng(random_seed)
    boot_means = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + b_len) for s in starts])[:n]
        boot_means[b] = float(np.mean(arr[idx]))
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(lo), float(hi)


def compute_regression_metrics(
    y_true_anom: np.ndarray,
    y_pred_anom: np.ndarray,
    *,
    y_true_raw: np.ndarray,
    y_pred_raw: np.ndarray,
    mse_persistence: float,
    mse_climatology: float,
    grid_ids: np.ndarray | None = None,
    time_index: np.ndarray | pd.Series | None = None,
    bootstrap_block_len: int = 3,
    n_bootstrap: int = 1000,
    random_seed: int = 42,
) -> dict[str, float]:
    """Compute anomaly/raw RMSE, MAE, 95% CI (moving-block bootstrap over months), R2, and Skill Scores."""
    yt = np.asarray(y_true_anom, dtype=np.float64)
    yp = np.asarray(y_pred_anom, dtype=np.float64)
    mse = float(mean_squared_error(yt, yp))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(yt, yp))
    r2 = float(r2_score(yt, yp))

    # 95% CI for MAE respecting spatial-temporal dependence:
    # Aggregate abs_err to monthly provincial means, then apply moving-block bootstrap.
    abs_err = np.abs(yt - yp)
    if time_index is not None:
        t_ser = pd.Series(pd.to_datetime(time_index)).reset_index(drop=True)
        monthly_mae = (
            pd.Series(abs_err)
            .groupby(t_ser)
            .mean()
            .sort_index()
            .to_numpy(dtype=np.float64)
        )
        if len(monthly_mae) >= 4:
            ci_low, ci_high = _moving_block_bootstrap_ci(
                monthly_mae,
                block_len=bootstrap_block_len,
                n_bootstrap=n_bootstrap,
                random_seed=random_seed,
            )
        else:
            se = float(np.std(monthly_mae, ddof=1) / np.sqrt(len(monthly_mae))) if len(monthly_mae) > 1 else 0.0
            ci_low, ci_high = float(mae - 1.96 * se), float(mae + 1.96 * se)
    elif grid_ids is not None:
        grid_mae = pd.Series(abs_err).groupby(grid_ids).mean().to_numpy(dtype=np.float64)
        se = float(np.std(grid_mae, ddof=1) / np.sqrt(len(grid_mae))) if len(grid_mae) > 1 else 0.0
        mean_for_ci = float(np.mean(grid_mae))
        ci_low, ci_high = float(mean_for_ci - 1.96 * se), float(mean_for_ci + 1.96 * se)
    else:
        se = float(np.std(abs_err, ddof=1) / np.sqrt(len(abs_err))) if len(abs_err) > 1 else 0.0
        ci_low, ci_high = float(mae - 1.96 * se), float(mae + 1.96 * se)

    rmse_raw = float(np.sqrt(mean_squared_error(y_true_raw, y_pred_raw)))
    mae_raw = float(mean_absolute_error(y_true_raw, y_pred_raw))

    ss_pers = float(1.0 - mse / mse_persistence) if mse_persistence > 0 else float("nan")
    ss_clim = float(1.0 - mse / mse_climatology) if mse_climatology > 0 else float("nan")

    return {
        "rmse_anom": rmse,
        "mae_anom": mae,
        "mae_anom_ci95_low": float(ci_low),
        "mae_anom_ci95_high": float(ci_high),
        "r2_anom": r2,
        "rmse_raw": rmse_raw,
        "mae_raw": mae_raw,
        "ss_persistence": ss_pers,
        "ss_climatology": ss_clim,
    }


def compute_quantile_metrics(
    y_true: np.ndarray,
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
) -> dict[str, float]:
    """Compute Pinball Loss, 80% empirical coverage [Q10, Q90], and mean interval width."""
    q10_s, q50_s, q90_s = enforce_non_crossing_quantiles(q10, q50, q90)
    yt = np.asarray(y_true, dtype=np.float64)
    p10 = pinball_loss(yt, q10_s, 0.10)
    p50 = pinball_loss(yt, q50_s, 0.50)
    p90 = pinball_loss(yt, q90_s, 0.90)
    coverage = float(np.mean((yt >= q10_s) & (yt <= q90_s)))
    width = float(np.mean(q90_s - q10_s))
    return {
        "pinball_q10": p10,
        "pinball_q50": p50,
        "pinball_q90": p90,
        "pinball_mean": float((p10 + p50 + p90) / 3.0),
        "coverage_80pct": coverage,
        "mean_interval_width": width,
    }


def gaussian_exceedance_prob(
    threshold: np.ndarray,
    y_pred: np.ndarray,
    sigma: float | np.ndarray,
    min_sigma: float = 0.08,
) -> np.ndarray:
    """Estimate P(Y <= threshold) for any point-regression model using its calibrated residual std."""
    sd = np.maximum(np.asarray(sigma, dtype=np.float64), min_sigma)
    z = (np.asarray(threshold, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)) / sd
    return np.clip(norm.cdf(z), 0.0, 1.0)


def quantile_exceedance_prob(
    threshold: np.ndarray,
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    min_sigma: float = 0.08,
) -> np.ndarray:
    """Estimate P(Y <= threshold) from Q10/Q50/Q90 via a local Gaussian approximation."""
    q10_s, q50_s, q90_s = enforce_non_crossing_quantiles(q10, q50, q90)
    # For Normal distribution, Q90 - Q10 = 2 * 1.28155 * sigma = 2.56310 * sigma
    sigma = np.maximum((q90_s - q10_s) / 2.563103131, min_sigma)
    z = (np.asarray(threshold, dtype=np.float64) - q50_s) / sigma
    return np.clip(norm.cdf(z), 0.0, 1.0)


def compute_extreme_dry_classification_metrics(
    y_true_bin: np.ndarray,
    y_prob_extreme: np.ndarray,
    y_pred_bin: np.ndarray,
) -> dict[str, float]:
    """Compute PR-AUC, Recall, Precision, F2-Score, Brier Score, and Raw Accuracy."""
    yt = np.asarray(y_true_bin, dtype=int)
    yp = np.asarray(y_pred_bin, dtype=int)
    prob = np.clip(np.asarray(y_prob_extreme, dtype=np.float64), 0.0, 1.0)
    prevalence = float(np.mean(yt))
    if yt.sum() == 0 or yt.sum() == len(yt):
        pr_auc = float("nan")
    else:
        pr_auc = float(average_precision_score(yt, prob))
    return {
        "prevalence": prevalence,
        "pr_auc": pr_auc,
        "recall": float(recall_score(yt, yp, zero_division=0)),
        "precision": float(precision_score(yt, yp, zero_division=0)),
        "f2_score": float(fbeta_score(yt, yp, beta=2.0, zero_division=0)),
        "brier_score": float(brier_score_loss(yt, prob)),
        "raw_accuracy": float(np.mean(yt == yp)),
    }


def assign_vulnerability_class(
    values: np.ndarray,
    p10: np.ndarray,
    p20: np.ndarray,
    p40: np.ndarray,
) -> np.ndarray:
    """Map predicted moisture/anomaly values to 4 ordinal vulnerability classes."""
    v = np.asarray(values, dtype=np.float64)
    out = np.full(len(v), "Low", dtype=object)
    out = np.where(v <= p40, "Moderate", out)
    out = np.where(v <= p20, "High", out)
    out = np.where(v <= p10, "Extreme", out)
    return out


def compute_viirs_capture_and_lift(
    df: pd.DataFrame,
    score_col: str,
    hotspot_col: str = "target_viirs_hotspot_count",
    top_frac: float = 0.20,
    time_col: str = "target_year_month",
) -> dict[str, float]:
    """Compute both spatio-temporal (pooled) and within-month spatial VIIRS Capture & Lift."""
    total_hs = float(df[hotspot_col].sum())
    if total_hs <= 0 or df.empty:
        return {
            "total_hotspots": 0.0,
            "pooled_capture": float("nan"),
            "pooled_lift": float("nan"),
            "within_month_capture": float("nan"),
            "within_month_lift": float("nan"),
        }

    # Lower moisture/anomaly = drier = higher vulnerability
    n_top_all = max(1, int(np.ceil(top_frac * len(df))))
    pooled_cap = float(df.nsmallest(n_top_all, score_col)[hotspot_col].sum()) / total_hs

    wm_captured = 0.0
    for _, grp in df.groupby(time_col):
        n_top_m = max(1, int(np.ceil(top_frac * len(grp))))
        wm_captured += float(grp.nsmallest(n_top_m, score_col)[hotspot_col].sum())
    wm_cap = wm_captured / total_hs

    return {
        "total_hotspots": total_hs,
        "pooled_capture": pooled_cap,
        "pooled_lift": pooled_cap / top_frac,
        "within_month_capture": wm_cap,
        "within_month_lift": wm_cap / top_frac,
    }


def extract_entropy_tree_rules(
    clf: DecisionTreeClassifier,
    feature_names: list[str],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Extract leaf IF-THEN decision rules and node-level Information Gain from an entropy tree."""
    tree = clf.tree_
    rules: list[dict[str, object]] = []
    splits: list[dict[str, object]] = []

    def _walk(node_id: int, conditions: list[str], depth: int) -> None:
        feat_idx = int(tree.feature[node_id])
        n_node = int(tree.n_node_samples[node_id])
        impurity = float(tree.impurity[node_id])

        if feat_idx != -2:  # Internal split node
            left_id = int(tree.children_left[node_id])
            right_id = int(tree.children_right[node_id])
            w_node = float(tree.weighted_n_node_samples[node_id])
            w_left = float(tree.weighted_n_node_samples[left_id])
            w_right = float(tree.weighted_n_node_samples[right_id])
            ig = impurity - (
                (w_left / w_node) * float(tree.impurity[left_id])
                + (w_right / w_node) * float(tree.impurity[right_id])
            )
            ig = max(0.0, float(ig))
            fname = feature_names[feat_idx]
            thr = float(tree.threshold[node_id])
            splits.append(
                {
                    "node_id": node_id,
                    "depth": depth,
                    "feature": fname,
                    "threshold": thr,
                    "entropy_before": impurity,
                    "information_gain": float(ig),
                    "n_samples": n_node,
                }
            )
            _walk(left_id, conditions + [f"{fname} <= {thr:.3f}"], depth + 1)
            _walk(right_id, conditions + [f"{fname} > {thr:.3f}"], depth + 1)
        else:  # Leaf node
            # tree.value holds weighted class proportions/counts; convert to probability of Extreme Dry (class 1)
            counts = tree.value[node_id][0]
            total_w = float(np.sum(counts))
            prob_dry = float(counts[1] / total_w) if total_w > 0 and len(counts) > 1 else 0.0
            pred_label = "Extreme_Dry (<= P15)" if prob_dry >= 0.5 else "Not_Extreme_Dry (> P15)"
            rules.append(
                {
                    "leaf_id": node_id,
                    "depth": depth,
                    "n_samples": n_node,
                    "prob_extreme_dry": prob_dry,
                    "prediction": pred_label,
                    "conditions": conditions,
                    "rule_text": f"IF {' AND '.join(conditions)} THEN {pred_label} (P={prob_dry:.3f}, n={n_node})",
                }
            )

    _walk(0, [], 0)
    splits.sort(key=lambda r: (r["depth"], -r["information_gain"]))
    rules.sort(key=lambda r: -r["prob_extreme_dry"])
    return rules, splits
