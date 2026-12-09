"""Unit tests for Phase 2 splitting and EDA functions."""

import numpy as np
import pandas as pd
import pytest

from src.data_loader import split_dataset
from src.eda import (
    compute_bivariate_target_summary,
    compute_multicollinearity_vif,
    compute_outlier_profile,
    compute_spatial_autocorrelation,
    compute_top_correlated_pairs,
    summarize_repayment_and_financial_behavior,
    verify_split_integrity,
)


def test_split_dataset_stratified_neutralizes_sorted_target() -> None:
    df = pd.DataFrame(
        {
            "x": np.arange(200, dtype=float),
            "y": np.array([0] * 100 + [1] * 100),
        }
    )
    train_df, val_df, test_df = split_dataset(
        df, target="y", stratify=True, random_state=42
    )
    summary = verify_split_integrity(train_df, val_df, test_df, "y", "classification")
    assert summary.loc["train", "n_rows"] == 140
    assert summary.loc["val", "n_rows"] == 30
    assert summary.loc["test", "n_rows"] == 30
    assert pytest.approx(summary.loc["train", "class_1_rate_pct"]) == 50.0
    assert pytest.approx(summary.loc["val", "class_1_rate_pct"]) == 50.0
    assert pytest.approx(summary.loc["test", "class_1_rate_pct"]) == 50.0


def test_split_dataset_rejects_invalid_sizes() -> None:
    df = pd.DataFrame({"x": [1, 2, 3], "y": [0, 1, 0]})
    with pytest.raises(ValueError, match="must equal 1.0"):
        split_dataset(df, target="y", train_size=0.5, val_size=0.2, test_size=0.2)


def test_compute_outlier_profile_flags_extreme_tail() -> None:
    vals = [10.0] * 48 + [1000.0, 2000.0]
    df = pd.DataFrame({"heavy": vals, "clean": np.linspace(0.0, 1.0, 50)})
    profile = compute_outlier_profile(df)
    assert profile.loc["heavy", "iqr_3_0_count"] == 2
    assert profile.loc["clean", "iqr_1_5_count"] == 0


def test_compute_bivariate_target_summary_classification_and_regression() -> None:
    rng = np.random.default_rng(42)
    y_cls = np.array([0] * 60 + [1] * 60)
    x_sig = y_cls * 5.0 + rng.normal(0.0, 0.5, size=120)
    df_cls = pd.DataFrame({"x_sig": x_sig, "y": y_cls})
    biv_cls = compute_bivariate_target_summary(df_cls, "y", "classification")
    assert biv_cls.loc["x_sig", "rank_biserial_r"] > 0.9
    assert biv_cls.loc["x_sig", "mwu_pvalue"] < 1e-10

    x_reg = np.linspace(-2.0, 2.0, 120)
    df_reg = pd.DataFrame({"x": x_reg, "y": x_reg**2})
    biv_reg = compute_bivariate_target_summary(df_reg, "y", "regression")
    assert biv_reg.loc["x", "mutual_info"] > 0.5


def test_compute_multicollinearity_vif_handles_exact_identity() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=100)
    b = rng.normal(size=100)
    c = a + b
    d = rng.normal(size=100)
    df = pd.DataFrame({"a": a, "b": b, "c": c, "d": d})
    vif = compute_multicollinearity_vif(df, ["a", "b", "c", "d"])
    assert np.isinf(vif.loc["a", "vif"])
    assert np.isinf(vif.loc["b", "vif"])
    assert np.isinf(vif.loc["c", "vif"])
    assert vif.loc["d", "vif"] < 2.0

    pairs = compute_top_correlated_pairs(df, ["a", "b", "c", "d"], threshold=0.5)
    assert len(pairs) >= 2


def test_compute_spatial_autocorrelation_detects_clustered_signal() -> None:
    rng = np.random.default_rng(7)
    lat = np.concatenate([rng.normal(47.2, 0.01, 40), rng.normal(47.7, 0.01, 40)])
    lon = np.concatenate([rng.normal(-122.4, 0.01, 40), rng.normal(-122.1, 0.01, 40)])
    price = np.concatenate([rng.normal(12.0, 0.1, 40), rng.normal(14.0, 0.1, 40)])
    df = pd.DataFrame({"lat": lat, "long": lon, "price": price})
    res = compute_spatial_autocorrelation(df, ["price"], k=5)
    assert res.loc["price", "morans_i"] > 0.85


def test_summarize_repayment_and_financial_behavior() -> None:
    df = pd.DataFrame(
        {
            "x1": [100000.0, 50000.0, 200000.0, 40000.0],
            "x5": [30, 40, 35, 28],
            "x6": [0.0, 2.0, -1.0, 1.0],
            "x7": [0.0, 2.0, 0.0, 1.0],
            "x8": [0.0, 0.0, 0.0, 1.0],
            "x9": [0.0, 0.0, 0.0, 0.0],
            "x10": [0.0, 0.0, 0.0, 0.0],
            "x11": [0.0, 0.0, 0.0, 0.0],
            "x12": [10000.0, 60000.0, 5000.0, 20000.0],
            "x13": [10000.0, 50000.0, 5000.0, 20000.0],
            "x14": [10000.0, 50000.0, 5000.0, 20000.0],
            "x15": [10000.0, 50000.0, 5000.0, 20000.0],
            "x16": [10000.0, 50000.0, 5000.0, 20000.0],
            "x17": [10000.0, 50000.0, 5000.0, 20000.0],
            "x18": [2000.0, 0.0, 5000.0, 0.0],
            "x19": [2000.0, 0.0, 5000.0, 500.0],
            "x20": [2000.0, 0.0, 5000.0, 500.0],
            "x21": [2000.0, 0.0, 5000.0, 500.0],
            "x22": [2000.0, 0.0, 5000.0, 500.0],
            "x23": [2000.0, 0.0, 5000.0, 500.0],
            "y": [0, 1, 0, 1],
        }
    )
    res = summarize_repayment_and_financial_behavior(df, target="y")
    assert set(res.keys()) == {
        "sept_repayment_risk",
        "monthly_delay_default_rate",
        "financial_class_profile",
    }
    assert (
        res["financial_class_profile"].loc["zero_pay_sept_pct", "y=1 (Default)"]
        == 100.0
    )
