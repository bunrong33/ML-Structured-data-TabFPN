"""Unit tests for Phase 3 preprocessing pipelines and feature engineering."""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    CLF_BASE_FEATURES,
    CLF_ENGINEERED_FEATURES,
    REG_BASE_FEATURES,
    REG_ENGINEERED_FEATURES,
    build_preprocessing_pipeline,
    engineer_credit_default_features,
    engineer_house_sales_features,
    fit_transform_splits,
    validate_transformed_splits,
)


def _make_reg_df(n: int = 80, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sqft_above = rng.uniform(600, 3000, size=n)
    sqft_basement = rng.choice([0.0, 400.0, 800.0], size=n)
    return pd.DataFrame(
        {
            "bedrooms": rng.integers(0, 6, size=n),
            "bathrooms": rng.choice([0.0, 1.0, 1.5, 2.5, 3.0], size=n),
            "sqft_living": sqft_above + sqft_basement,
            "sqft_lot": rng.uniform(1500, 20000, size=n),
            "grade": rng.integers(5, 12, size=n),
            "sqft_above": sqft_above,
            "sqft_basement": sqft_basement,
            "yr_built": rng.integers(1920, 2015, size=n).astype(float),
            "yr_renovated": rng.choice([0.0, 0.0, 0.0, 2005.0], size=n),
            "lat": rng.uniform(47.2, 47.7, size=n),
            "long": rng.uniform(-122.4, -121.8, size=n),
            "sqft_living15": rng.uniform(800, 3200, size=n),
            "sqft_lot15": rng.uniform(1500, 20000, size=n),
            "date_month": rng.integers(1, 13, size=n),
            "date_day": rng.integers(1, 29, size=n),
        }
    )


def _make_clf_df(n: int = 80, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data: dict[str, np.ndarray] = {
        "x1": rng.choice([20000.0, 50000.0, 150000.0, 300000.0], size=n),
        "x2": rng.integers(0, 2, size=n),
        "x5": rng.integers(21, 70, size=n),
    }
    for col in ["x6", "x7", "x8", "x9", "x10", "x11"]:
        data[col] = rng.choice([-2.0, -1.0, 0.0, 1.0, 2.0], size=n)
    for col in ["x12", "x13", "x14", "x15", "x16", "x17"]:
        data[col] = rng.normal(25000.0, 20000.0, size=n)
    for col in ["x18", "x19", "x20", "x21", "x22", "x23"]:
        data[col] = np.maximum(0.0, rng.normal(3000.0, 4000.0, size=n))
    return pd.DataFrame(data)


def test_engineer_house_sales_features_is_rowwise_and_finite() -> None:
    df = _make_reg_df(40)
    out = engineer_house_sales_features(df)
    assert list(out.columns) == REG_BASE_FEATURES + REG_ENGINEERED_FEATURES
    assert np.isfinite(out.to_numpy(dtype=float)).all()
    # Sentinel yr_renovated == 0 must not produce a >1000-year age.
    assert (out["years_since_update"] <= 100.0).all()


def test_engineer_credit_default_features_is_rowwise_and_finite() -> None:
    df = _make_clf_df(40)
    out = engineer_credit_default_features(df)
    assert list(out.columns) == CLF_BASE_FEATURES + CLF_ENGINEERED_FEATURES
    assert np.isfinite(out.to_numpy(dtype=float)).all()
    assert (out["delay_months_count"] >= 0).all()
    assert (out["delay_months_count"] <= 6).all()


@pytest.mark.parametrize("feature_set", ["F0", "F1"])
@pytest.mark.parametrize(
    "model_family", ["tree", "tabicl", "linear", "neural_quantile", "scarf"]
)
def test_regression_pipelines_fit_on_train_only(
    feature_set: str, model_family: str
) -> None:
    df = _make_reg_df(90)
    x_tr, x_va, x_te = df.iloc[:60], df.iloc[60:75], df.iloc[75:]
    pipe = build_preprocessing_pipeline(
        "regression", feature_set=feature_set, model_family=model_family
    )
    xt, xv, xte = fit_transform_splits(pipe, x_tr, x_va, x_te)
    report = validate_transformed_splits(xt, xv, xte, expected_rows=(60, 15, 15))
    assert report["nan_count"] == 0
    assert report["inf_count"] == 0
    if model_family == "linear":
        assert "sqft_basement" not in xt.columns


@pytest.mark.parametrize("feature_set", ["F0", "F1"])
@pytest.mark.parametrize(
    "model_family", ["tree", "tabicl", "linear", "neural_quantile", "scarf"]
)
def test_classification_pipelines_fit_on_train_only(
    feature_set: str, model_family: str
) -> None:
    df = _make_clf_df(90)
    x_tr, x_va, x_te = df.iloc[:60], df.iloc[60:75], df.iloc[75:]
    pipe = build_preprocessing_pipeline(
        "classification", feature_set=feature_set, model_family=model_family
    )
    xt, xv, xte = fit_transform_splits(pipe, x_tr, x_va, x_te)
    report = validate_transformed_splits(xt, xv, xte, expected_rows=(60, 15, 15))
    assert report["nan_count"] == 0
    assert report["inf_count"] == 0
    if model_family == "linear":
        assert xt.shape[1] > x_tr.shape[1]
