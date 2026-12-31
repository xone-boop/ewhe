"""Unit tests for Phase 3 evaluation metrics, quantile calibration, and entropy rules."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from src.metrics_utils import (
    assign_vulnerability_class,
    compute_quantile_metrics,
    compute_regression_metrics,
    compute_viirs_capture_and_lift,
    enforce_non_crossing_quantiles,
    extract_entropy_tree_rules,
    gaussian_exceedance_prob,
    pinball_loss,
    quantile_exceedance_prob,
)


def test_pinball_loss_and_non_crossing_quantiles() -> None:
    y = np.array([0.0, 1.0, -1.0, 0.5])
    # Deliberately crossed quantiles on row 1
    q10 = np.array([-1.0, 0.9, -2.0, 0.0])
    q50 = np.array([0.0, 0.5, -1.0, 0.5])
    q90 = np.array([1.0, 0.2, 0.0, 1.0])

    q10_s, q50_s, q90_s = enforce_non_crossing_quantiles(q10, q50, q90)
    assert np.all(q10_s <= q50_s) and np.all(q50_s <= q90_s)
    assert pinball_loss(y, y, 0.5) == 0.0

    qm = compute_quantile_metrics(y, q10, q50, q90)
    assert 0.0 <= qm["coverage_80pct"] <= 1.0
    assert qm["mean_interval_width"] >= 0.0


def test_regression_skill_scores_and_ci95() -> None:
    yt = np.array([-1.5, -0.5, 0.2, 1.0, -1.2, 0.8])
    yp_good = yt + 0.1
    yp_pers = np.zeros_like(yt)
    mse_pers = float(np.mean((yt - yp_pers) ** 2))
    m = compute_regression_metrics(
        yt,
        yp_good,
        y_true_raw=np.full_like(yt, 0.5),
        y_pred_raw=np.full_like(yt, 0.51),
        mse_persistence=mse_pers,
        mse_climatology=mse_pers,
        grid_ids=np.array(["G1", "G1", "G2", "G2", "G3", "G3"]),
    )
    assert m["ss_persistence"] > 0.95
    assert m["r2_anom"] > 0.95
    assert m["mae_anom_ci95_low"] <= m["mae_anom"] <= m["mae_anom_ci95_high"]

    # Moving-block bootstrap CI over monthly series must reflect inter-month variance
    months = pd.date_range("2020-01-01", periods=12, freq="MS").repeat(4)
    rng = np.random.default_rng(7)
    yt_m = rng.normal(0.0, 1.0, size=len(months))
    # Vary error magnitude strongly across months so temporal uncertainty is wide
    month_err = np.repeat(np.linspace(0.1, 0.9, 12), 4)
    yp_m = yt_m + month_err
    m_boot = compute_regression_metrics(
        yt_m,
        yp_m,
        y_true_raw=np.full_like(yt_m, 0.5),
        y_pred_raw=np.full_like(yt_m, 0.55),
        mse_persistence=1.0,
        mse_climatology=1.0,
        time_index=months,
    )
    assert m_boot["mae_anom_ci95_low"] < m_boot["mae_anom"] < m_boot["mae_anom_ci95_high"]
    assert (m_boot["mae_anom_ci95_high"] - m_boot["mae_anom_ci95_low"]) > 0.15

    # Gaussian exceedance prob monotonicity
    gp = gaussian_exceedance_prob(np.array([-1.0, -1.0, -1.0]), np.array([-1.5, -1.0, -0.5]), sigma=0.4)
    assert gp[0] > gp[1] > gp[2]
    assert np.isclose(gp[1], 0.5, atol=1e-6)


def test_quantile_exceedance_prob_monotonicity_and_vulnerability_classes() -> None:
    thr = np.array([-1.0, -1.0, -1.0])
    q10 = np.array([-2.5, -1.5, 0.0])
    q50 = np.array([-1.8, -1.0, 0.8])
    q90 = np.array([-1.1, -0.5, 1.6])
    probs = quantile_exceedance_prob(thr, q10, q50, q90)
    assert probs[0] > probs[1] > probs[2]
    assert np.isclose(probs[1], 0.5, atol=1e-6)

    classes = assign_vulnerability_class(
        np.array([-2.0, -1.1, -0.7, 0.5]),
        p10=np.full(4, -1.3),
        p20=np.full(4, -0.9),
        p40=np.full(4, -0.3),
    )
    assert list(classes) == ["Extreme", "High", "Moderate", "Low"]


def test_viirs_capture_and_lift_computation() -> None:
    df = pd.DataFrame(
        {
            "target_year_month": ["2023-09-01"] * 5,
            "score": [-2.0, -1.0, 0.0, 0.5, 1.0],
            "target_viirs_hotspot_count": [80, 10, 5, 3, 2],
        }
    )
    res = compute_viirs_capture_and_lift(df, "score", top_frac=0.20)
    assert np.isclose(res["pooled_capture"], 0.80)
    assert np.isclose(res["pooled_lift"], 4.0)
    assert np.isclose(res["within_month_capture"], 0.80)


def test_extract_entropy_tree_rules_returns_positive_info_gain() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = (X[:, 0] < -0.9).astype(int)
    clf = DecisionTreeClassifier(
        criterion="entropy", max_depth=3, class_weight="balanced", random_state=0
    ).fit(X, y)
    rules, splits = extract_entropy_tree_rules(clf, ["f0", "f1", "f2"])
    assert len(rules) >= 2
    assert len(splits) >= 1
    assert splits[0]["feature"] == "f0"
    assert splits[0]["information_gain"] > 0.3
    assert all(sp["information_gain"] >= 0.0 for sp in splits)
