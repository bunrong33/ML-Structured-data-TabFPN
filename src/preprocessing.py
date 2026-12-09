"""Leakage-free preprocessing pipelines and domain feature engineering.

Supports two experimental feature sets:
- ``F0``: Original features with necessary preprocessing only.
- ``F1``: Original features plus domain-justified engineered features.

Supports five model-family preprocessing profiles grounded in Phase 1 & 2 EDA:
- ``tree``: LightGBM / XGBoost / CatBoost / RF (scale-invariant passthrough).
- ``tabicl``: TabICLv2 / TabPFN (raw scales & codes for internal ICL preprocessing).
- ``linear``: Ridge / LogisticRegression (Yeo-Johnson, scaling, one-hot,
  rank-deficiency handling).
- ``neural_quantile``: TabR / TabM (QuantileTransformer -> normal + OHE).
- ``scarf``: SCARF contrastive MLP (Yeo-Johnson / StandardScaler + OHE).
"""

from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    PowerTransformer,
    QuantileTransformer,
    StandardScaler,
)

FeatureSet = Literal["F0", "F1"]
ModelFamily = Literal["tree", "tabicl", "linear", "neural_quantile", "scarf"]

# Regression (King County House Sales) feature metadata
REG_BASE_FEATURES: list[str] = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "grade",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "yr_renovated",
    "lat",
    "long",
    "sqft_living15",
    "sqft_lot15",
    "date_month",
    "date_day",
]

REG_ENGINEERED_FEATURES: list[str] = [
    "has_basement",
    "bathrooms_per_bedroom",
    "sqft_per_bedroom",
    "is_renovated",
    "house_age",
    "years_since_update",
    "basement_ratio",
    "living_to_lot_ratio",
    "living_vs_neighbors_ratio",
    "lot_vs_neighbors_ratio",
    "date_month_sin",
    "date_month_cos",
    "dist_seattle_center",
]

# Classification (Default of Credit Card Clients) feature metadata
CLF_BASE_FEATURES: list[str] = [
    "x1",
    "x2",
    "x5",
    "x6",
    "x7",
    "x8",
    "x9",
    "x10",
    "x11",
    "x12",
    "x13",
    "x14",
    "x15",
    "x16",
    "x17",
    "x18",
    "x19",
    "x20",
    "x21",
    "x22",
    "x23",
]

CLF_PAY_STATUS_COLS: list[str] = ["x6", "x7", "x8", "x9", "x10", "x11"]
CLF_BILL_COLS: list[str] = ["x12", "x13", "x14", "x15", "x16", "x17"]
CLF_PAY_AMT_COLS: list[str] = ["x18", "x19", "x20", "x21", "x22", "x23"]

CLF_ENGINEERED_FEATURES: list[str] = [
    "util_sept",
    "util_mean_6m",
    "util_max_6m",
    "over_limit_count_6m",
    "delay_months_count",
    "max_delay_6m",
    "recent_delay_flag",
    "revolving_months_count",
    "bill_mean_6m",
    "pay_mean_6m",
    "zero_pay_months_count",
    "pay_to_bill_ratio_6m",
    "bill_trend_sept_vs_apr",
    "bill_std_6m",
    "pay_std_6m",
    "delay_trend_sept_vs_apr",
]

# Central Seattle/Bellevue high-price anchor identified in Phase 2 spatial EDA.
_SEATTLE_LAT = 47.6205
_SEATTLE_LONG = -122.3493
_HOUSE_REF_YEAR = 2015.0


def engineer_house_sales_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create row-wise, leak-free domain features for ``reg_num_house_sales``.

    Args:
        df: Feature DataFrame containing the 15 base house sales columns.

    Returns:
        Copy of ``df`` augmented with 13 engineered structural, renovation,
        surface-ratio, cyclical temporal, and spatial distance features.
    """
    out = df.copy()
    safe_bedrooms = np.maximum(out["bedrooms"].to_numpy(dtype=float), 1.0)
    sqft_living = out["sqft_living"].to_numpy(dtype=float)
    sqft_lot = out["sqft_lot"].to_numpy(dtype=float)
    sqft_basement = out["sqft_basement"].to_numpy(dtype=float)
    yr_built = out["yr_built"].to_numpy(dtype=float)
    yr_renovated = out["yr_renovated"].to_numpy(dtype=float)

    # 1. Structural property characteristics
    out["has_basement"] = (sqft_basement > 0.0).astype(float)
    out["bathrooms_per_bedroom"] = (
        out["bathrooms"].to_numpy(dtype=float) / safe_bedrooms
    )
    out["sqft_per_bedroom"] = sqft_living / safe_bedrooms

    # 2. Construction and renovation features (resolving yr_renovated=0 sentinel)
    is_renov = yr_renovated > 0.0
    out["is_renovated"] = is_renov.astype(float)
    out["house_age"] = _HOUSE_REF_YEAR - yr_built
    out["years_since_update"] = _HOUSE_REF_YEAR - np.where(
        is_renov, yr_renovated, yr_built
    )

    # 3. Surface-area ratios
    out["basement_ratio"] = sqft_basement / sqft_living
    out["living_to_lot_ratio"] = sqft_living / sqft_lot
    out["living_vs_neighbors_ratio"] = sqft_living / out["sqft_living15"].to_numpy(
        dtype=float
    )
    out["lot_vs_neighbors_ratio"] = sqft_lot / out["sqft_lot15"].to_numpy(dtype=float)

    # 4. Cyclical temporal and spatial distance features
    month_angle = 2.0 * np.pi * out["date_month"].to_numpy(dtype=float) / 12.0
    out["date_month_sin"] = np.sin(month_angle)
    out["date_month_cos"] = np.cos(month_angle)
    # Planar km distance at ~47.6 deg N (1 deg lat ~111 km, 1 deg lon ~75 km).
    d_lat_km = (out["lat"].to_numpy(dtype=float) - _SEATTLE_LAT) * 111.0
    d_lon_km = (out["long"].to_numpy(dtype=float) - _SEATTLE_LONG) * 75.0
    out["dist_seattle_center"] = np.hypot(d_lat_km, d_lon_km)

    return out


def engineer_credit_default_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create row-wise, leak-free domain features for credit card default.

    Args:
        df: Feature DataFrame containing the 21 base credit default columns.

    Returns:
        Copy of ``df`` augmented with 16 engineered credit utilization,
        repayment delay, aggregated bill/payment, and financial trend features.
    """
    out = df.copy()
    limit_bal = out["x1"].to_numpy(dtype=float)
    bills = out[CLF_BILL_COLS].to_numpy(dtype=float)
    pay_amts = out[CLF_PAY_AMT_COLS].to_numpy(dtype=float)
    pay_status = out[CLF_PAY_STATUS_COLS].to_numpy(dtype=float)

    # 1. Credit utilization ratios
    out["util_sept"] = bills[:, 0] / limit_bal
    out["util_mean_6m"] = bills.mean(axis=1) / limit_bal
    out["util_max_6m"] = bills.max(axis=1) / limit_bal
    out["over_limit_count_6m"] = (bills > limit_bal[:, None]).sum(axis=1).astype(float)

    # 2. Repayment behavior and historical delays
    out["delay_months_count"] = (pay_status >= 1.0).sum(axis=1).astype(float)
    out["max_delay_6m"] = np.maximum(pay_status.max(axis=1), 0.0)
    out["recent_delay_flag"] = (pay_status[:, 0] >= 1.0).astype(float)
    out["revolving_months_count"] = (pay_status == 0.0).sum(axis=1).astype(float)

    # 3. Aggregated bill and payment amounts
    bill_sum = bills.sum(axis=1)
    pay_sum = pay_amts.sum(axis=1)
    out["bill_mean_6m"] = bills.mean(axis=1)
    out["pay_mean_6m"] = pay_amts.mean(axis=1)
    out["zero_pay_months_count"] = (pay_amts == 0.0).sum(axis=1).astype(float)
    out["pay_to_bill_ratio_6m"] = pay_sum / (np.maximum(bill_sum, 0.0) + 1000.0)

    # 4. Financial trends and variability
    out["bill_trend_sept_vs_apr"] = (bills[:, 0] - bills[:, 5]) / limit_bal
    out["bill_std_6m"] = bills.std(axis=1, ddof=0)
    out["pay_std_6m"] = pay_amts.std(axis=1, ddof=0)
    out["delay_trend_sept_vs_apr"] = pay_status[:, 0] - pay_status[:, 5]

    return out


def _make_power_scaler() -> Pipeline:
    """Create a numerically stable Yeo-Johnson + standardization pipeline.

    Pre-scaling with ``StandardScaler`` brings large-magnitude features (e.g.,
    ``sqft_lot``, ``yr_built``, or ``x1`` credit limits) to O(1) scale before
    Yeo-Johnson MLE optimization, preventing ``np.power`` overflow and SciPy
    ``BracketError`` on ``scipy >= 1.15``.
    """
    return Pipeline(
        [
            ("pre_scale", StandardScaler()),
            ("power", PowerTransformer(method="yeo-johnson", standardize=True)),
        ]
    )


def _build_regression_column_transformer(
    feature_set: FeatureSet,
    model_family: ModelFamily,
    random_state: int = 42,
) -> ColumnTransformer:
    """Build model-specific ColumnTransformer for ``reg_num_house_sales``."""
    all_cols = (
        REG_BASE_FEATURES + REG_ENGINEERED_FEATURES
        if feature_set == "F1"
        else list(REG_BASE_FEATURES)
    )

    if model_family in {"tree", "tabicl"}:
        return ColumnTransformer(
            transformers=[("num", "passthrough", all_cols)],
            remainder="drop",
            verbose_feature_names_out=False,
        )

    binary_cols = ["has_basement", "is_renovated"] if feature_set == "F1" else []

    if model_family == "linear":
        # Drop sqft_basement to resolve exact collinearity with sqft_living/above.
        drop_cols = {"sqft_basement"}
        if feature_set == "F1":
            # Raw yr_renovated (95.9% sentinel zeros) is replaced in F1.
            drop_cols.add("yr_renovated")
        num_cols = [c for c in all_cols if c not in drop_cols and c not in binary_cols]
        transformers: list[tuple[str, Any, list[str]]] = [
            (
                "num_power",
                _make_power_scaler(),
                num_cols,
            ),
        ]
        if binary_cols:
            transformers.append(("bin", "passthrough", binary_cols))
        return ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=False,
        )

    num_cols = [c for c in all_cols if c not in binary_cols]

    if model_family == "neural_quantile":
        # TabR / TabM: QuantileTransformer -> normal + StandardScaler for zero ties.
        quantile_pipe = Pipeline(
            [
                (
                    "quantile",
                    QuantileTransformer(
                        output_distribution="normal",
                        n_quantiles=1000,
                        subsample=1_000_000,
                        random_state=random_state,
                    ),
                ),
                ("scaler", StandardScaler()),
            ]
        )
        transformers = [("num_quantile", quantile_pipe, num_cols)]
        if binary_cols:
            transformers.append(("bin", "passthrough", binary_cols))
        return ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=False,
        )

    if model_family == "scarf":
        # SCARF: zero-mean, unit-variance MLP inputs with Yeo-Johnson stabilization.
        transformers = [
            (
                "num_power",
                _make_power_scaler(),
                num_cols,
            ),
        ]
        if binary_cols:
            transformers.append(("bin", StandardScaler(), binary_cols))
        return ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=False,
        )

    raise ValueError(f"Unsupported model_family: {model_family!r}")


def _build_classification_column_transformer(
    feature_set: FeatureSet,
    model_family: ModelFamily,
    random_state: int = 42,
) -> ColumnTransformer:
    """Build model-specific ColumnTransformer for credit card default."""
    all_cols = (
        CLF_BASE_FEATURES + CLF_ENGINEERED_FEATURES
        if feature_set == "F1"
        else list(CLF_BASE_FEATURES)
    )

    if model_family in {"tree", "tabicl"}:
        return ColumnTransformer(
            transformers=[("all", "passthrough", all_cols)],
            remainder="drop",
            verbose_feature_names_out=False,
        )

    binary_cols = ["x2"] + (["recent_delay_flag"] if feature_set == "F1" else [])

    if model_family == "linear":
        # One-hot encode non-monotonic ordinal repayment statuses x6..x11 + binary x2.
        cat_cols = ["x2", *CLF_PAY_STATUS_COLS]
        num_cols = [c for c in all_cols if c not in cat_cols and c not in binary_cols]
        transformers: list[tuple[str, Any, list[str]]] = [
            (
                "num_power",
                _make_power_scaler(),
                num_cols,
            ),
            (
                "cat_ohe",
                OneHotEncoder(
                    handle_unknown="ignore", drop="if_binary", sparse_output=False
                ),
                cat_cols,
            ),
        ]
        if feature_set == "F1":
            transformers.append(("bin", "passthrough", ["recent_delay_flag"]))
        return ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=False,
        )

    num_cols = [c for c in all_cols if c not in binary_cols]

    if model_family == "neural_quantile":
        # TabR / TabM: QuantileTransformer -> normal + StandardScaler, OHE on x2.
        quantile_pipe = Pipeline(
            [
                (
                    "quantile",
                    QuantileTransformer(
                        output_distribution="normal",
                        n_quantiles=1000,
                        subsample=1_000_000,
                        random_state=random_state,
                    ),
                ),
                ("scaler", StandardScaler()),
            ]
        )
        transformers = [
            ("num_quantile", quantile_pipe, num_cols),
            (
                "cat_ohe",
                OneHotEncoder(
                    handle_unknown="ignore", drop="if_binary", sparse_output=False
                ),
                ["x2"],
            ),
        ]
        if feature_set == "F1":
            transformers.append(("bin", "passthrough", ["recent_delay_flag"]))
        return ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=False,
        )

    if model_family == "scarf":
        # SCARF: stabilized standardized continuous features + OHE categoricals.
        transformers = [
            (
                "num_power",
                _make_power_scaler(),
                num_cols,
            ),
            (
                "cat_ohe",
                OneHotEncoder(
                    handle_unknown="ignore", drop="if_binary", sparse_output=False
                ),
                ["x2"],
            ),
        ]
        if feature_set == "F1":
            transformers.append(("bin", StandardScaler(), ["recent_delay_flag"]))
        return ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=False,
        )

    raise ValueError(f"Unsupported model_family: {model_family!r}")


def build_preprocessing_pipeline(
    task_type: Literal["regression", "classification"],
    feature_set: FeatureSet = "F0",
    model_family: ModelFamily = "tree",
    random_state: int = 42,
) -> Pipeline:
    """Build a leakage-free scikit-learn preprocessing Pipeline.

    Separates common row-wise feature engineering (``F0`` vs. ``F1``) from
    model-specific feature transformations (``tree``, ``tabicl``, ``linear``,
    ``neural_quantile`` for TabR/TabM, and ``scarf``).

    Args:
        task_type: ``"regression"`` or ``"classification"``.
        feature_set: ``"F0"`` (original features) or ``"F1"`` (original + engineered).
        model_family: Target model architecture preprocessing profile.
        random_state: Random seed for stochastic transformers (QuantileTransformer).

    Returns:
        Configured scikit-learn ``Pipeline`` outputting pandas DataFrames.
    """
    if feature_set not in {"F0", "F1"}:
        raise ValueError(f"feature_set must be 'F0' or 'F1', got {feature_set!r}.")

    steps: list[tuple[str, Any]] = []

    if task_type == "regression":
        if feature_set == "F1":
            steps.append(
                (
                    "feature_engineering",
                    FunctionTransformer(engineer_house_sales_features, validate=False),
                )
            )
        ct = _build_regression_column_transformer(
            feature_set=feature_set,
            model_family=model_family,
            random_state=random_state,
        )
    elif task_type == "classification":
        if feature_set == "F1":
            steps.append(
                (
                    "feature_engineering",
                    FunctionTransformer(
                        engineer_credit_default_features, validate=False
                    ),
                )
            )
        ct = _build_classification_column_transformer(
            feature_set=feature_set,
            model_family=model_family,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unsupported task_type: {task_type!r}")

    ct.set_output(transform="pandas")
    steps.append(("preprocess", ct))
    return Pipeline(steps=steps)


def fit_transform_splits(
    pipeline: Pipeline,
    x_train: pd.DataFrame,
    x_val: pd.DataFrame,
    x_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit a preprocessing pipeline on training data only and transform all splits.

    Args:
        pipeline: Unfitted scikit-learn ``Pipeline``.
        x_train: Training feature DataFrame.
        x_val: Validation feature DataFrame.
        x_test: Test feature DataFrame.

    Returns:
        Tuple of transformed ``(x_train_t, x_val_t, x_test_t)`` DataFrames.
    """
    x_train_t = pipeline.fit_transform(x_train)
    x_val_t = pipeline.transform(x_val)
    x_test_t = pipeline.transform(x_test)
    return x_train_t, x_val_t, x_test_t


def validate_transformed_splits(
    x_train: pd.DataFrame,
    x_val: pd.DataFrame,
    x_test: pd.DataFrame,
    expected_rows: tuple[int, int, int],
) -> dict[str, Any]:
    """Validate transformed splits for shape, schema alignment, and finiteness.

    Args:
        x_train: Transformed training DataFrame.
        x_val: Transformed validation DataFrame.
        x_test: Transformed test DataFrame.
        expected_rows: Expected ``(n_train, n_val, n_test)`` row counts.

    Returns:
        Dictionary of validation checks and summary statistics.

    Raises:
        AssertionError: If row counts, columns, or finiteness checks fail.
    """
    assert (len(x_train), len(x_val), len(x_test)) == expected_rows, (
        f"Row count mismatch: got {(len(x_train), len(x_val), len(x_test))}, "
        f"expected {expected_rows}."
    )
    assert list(x_train.columns) == list(x_val.columns) == list(x_test.columns), (
        "Column schema mismatch across transformed splits."
    )

    splits = {"train": x_train, "val": x_val, "test": x_test}
    nan_total = 0
    inf_total = 0
    for name, df_part in splits.items():
        arr = df_part.to_numpy(dtype=float)
        n_nan = int(np.isnan(arr).sum())
        n_inf = int(np.isinf(arr).sum())
        assert n_nan == 0, f"NaN values detected in {name}: {n_nan}"
        assert n_inf == 0, f"Infinite values detected in {name}: {n_inf}"
        nan_total += n_nan
        inf_total += n_inf

    train_arr = x_train.to_numpy(dtype=float)
    return {
        "n_features": int(x_train.shape[1]),
        "train_rows": int(len(x_train)),
        "val_rows": int(len(x_val)),
        "test_rows": int(len(x_test)),
        "nan_count": nan_total,
        "inf_count": inf_total,
        "train_mean_abs_max": float(np.abs(train_arr.mean(axis=0)).max()),
        "train_std_min": float(train_arr.std(axis=0).min()),
        "train_std_max": float(train_arr.std(axis=0).max()),
    }
