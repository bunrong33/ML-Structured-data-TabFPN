"""Reusable, vectorized functions for Phase 1 data quality assessment."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

ConsistencyRule = tuple[str, str, Callable[[pd.DataFrame], pd.Series]]


def inspect_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Return a schema summary table for every column in the DataFrame.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame indexed by column name with dtype, non-null count, cardinality,
        uniqueness ratio, integer-valued indicator for floats, and memory usage.
    """
    n_rows = len(df)
    records: list[dict[str, Any]] = []

    for col in df.columns:
        series = df[col]
        n_unique = int(series.nunique(dropna=True))
        is_float = pd.api.types.is_float_dtype(series)
        if is_float:
            valid = series.dropna().to_numpy()
            is_int_like = bool(
                valid.size > 0
                and np.all(np.isfinite(valid))
                and np.all(np.floor(valid) == valid)
            )
        else:
            is_int_like = False

        records.append(
            {
                "column": col,
                "dtype": str(series.dtype),
                "non_null": int(series.notna().sum()),
                "n_unique": n_unique,
                "unique_ratio": n_unique / n_rows if n_rows else 0.0,
                "float_is_integer_valued": is_int_like,
                "memory_kb": float(series.memory_usage(deep=True)) / 1024.0,
            }
        )

    return pd.DataFrame(records).set_index("column")


def classify_variables(
    df: pd.DataFrame,
    target: str,
    feature_groups: dict[str, list[str]],
    semantics: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Map every column to its semantic variable type and validate full coverage.

    Args:
        df: Input DataFrame.
        target: Name of the target column.
        feature_groups: Mapping of semantic role names to lists of feature names.
        semantics: Optional mapping of column names to human-readable descriptions.

    Returns:
        DataFrame detailing role, dtype, cardinality, sample values, and description.

    Raises:
        ValueError: If columns are missing from or duplicated across role mappings.
    """
    role_map: dict[str, str] = {target: "target"}
    for role, cols in feature_groups.items():
        for col in cols:
            if col in role_map:
                raise ValueError(f"Column '{col}' assigned to multiple roles.")
            role_map[col] = role

    missing_cols = set(df.columns) - set(role_map)
    extra_cols = set(role_map) - set(df.columns)
    if missing_cols or extra_cols:
        raise ValueError(
            f"Schema mismatch. Unassigned: {sorted(missing_cols)}; "
            f"Unknown: {sorted(extra_cols)}."
        )

    semantics = semantics or {}
    rows: list[dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        sample_vals = series.dropna().unique()[:5].tolist()
        rows.append(
            {
                "column": col,
                "role": role_map[col],
                "dtype": str(series.dtype),
                "n_unique": int(series.nunique(dropna=True)),
                "sample_values": sample_vals,
                "description": semantics.get(col, ""),
            }
        )

    return pd.DataFrame(rows).set_index("column")


def compute_descriptive_stats(
    df: pd.DataFrame,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Compute vectorized descriptive statistics for numeric columns.

    Args:
        df: Input DataFrame.
        columns: Optional subset of columns; defaults to all numeric columns.

    Returns:
        DataFrame with central tendency, dispersion, quantiles, shape, and sign stats.
    """
    numeric_df = (
        df[columns] if columns is not None else df.select_dtypes(include=[np.number])
    )
    quantiles = numeric_df.quantile([0.01, 0.25, 0.50, 0.75, 0.99]).T
    quantiles.columns = ["p01", "q25", "median", "q75", "p99"]

    stats = pd.DataFrame(
        {
            "count": numeric_df.count(),
            "mean": numeric_df.mean(),
            "std": numeric_df.std(),
            "min": numeric_df.min(),
            "p01": quantiles["p01"],
            "q25": quantiles["q25"],
            "median": quantiles["median"],
            "q75": quantiles["q75"],
            "p99": quantiles["p99"],
            "max": numeric_df.max(),
            "iqr": quantiles["q75"] - quantiles["q25"],
            "skew": numeric_df.skew(),
            "kurtosis": numeric_df.kurtosis(),
            "zero_pct": (numeric_df == 0).mean() * 100.0,
            "neg_pct": (numeric_df < 0).mean() * 100.0,
        }
    )
    return stats


def detect_missing_and_infinite(df: pd.DataFrame) -> pd.DataFrame:
    """Detect missing (NaN/None) and infinite (+inf/-inf) values per column.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame with counts and percentages of NaN, +inf, -inf, and total invalid.
    """
    n_rows = len(df)
    nan_count = df.isna().sum()

    pos_inf = pd.Series(0, index=df.columns, dtype="int64")
    neg_inf = pd.Series(0, index=df.columns, dtype="int64")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        arr = df[numeric_cols].to_numpy(dtype=float, copy=False)
        pos_inf.loc[numeric_cols] = np.isposinf(arr).sum(axis=0)
        neg_inf.loc[numeric_cols] = np.isneginf(arr).sum(axis=0)

    total_invalid = nan_count + pos_inf + neg_inf
    return pd.DataFrame(
        {
            "nan_count": nan_count,
            "nan_pct": (nan_count / n_rows * 100.0) if n_rows else 0.0,
            "pos_inf_count": pos_inf,
            "neg_inf_count": neg_inf,
            "total_invalid": total_invalid,
            "total_invalid_pct": (total_invalid / n_rows * 100.0) if n_rows else 0.0,
        }
    )


def check_duplicates_and_conflicts(
    df: pd.DataFrame,
    target: str,
) -> dict[str, Any]:
    """Identify exact row duplicates, feature-only duplicates, and target conflicts.

    Args:
        df: Input DataFrame.
        target: Name of the target column.

    Returns:
        Dictionary summarizing exact duplicates, feature-only duplicate groups,
        and rows with identical features but differing target values.
    """
    n_rows = len(df)
    feature_cols = [col for col in df.columns if col != target]

    exact_dup_mask = df.duplicated(keep=False)
    exact_dup_extra = int(df.duplicated(keep="first").sum())

    feat_dup_mask = df.duplicated(subset=feature_cols, keep=False)
    feat_dup_extra = int(df.duplicated(subset=feature_cols, keep="first").sum())

    conflict_groups = 0
    conflict_rows = 0
    conflict_examples = pd.DataFrame()

    if feat_dup_mask.any():
        dup_subset = df.loc[feat_dup_mask]
        grouped = dup_subset.groupby(feature_cols, dropna=False)[target]
        target_nunique = grouped.nunique(dropna=False)
        conflicting_keys = target_nunique[target_nunique > 1]
        conflict_groups = int(len(conflicting_keys))

        if conflict_groups > 0:
            group_sizes = grouped.size().loc[conflicting_keys.index]
            conflict_rows = int(group_sizes.sum())
            conflict_examples = pd.DataFrame(
                {
                    "row_count": group_sizes,
                    "target_nunique": conflicting_keys,
                    "target_min": grouped.min().loc[conflicting_keys.index],
                    "target_max": grouped.max().loc[conflicting_keys.index],
                }
            ).reset_index()

    return {
        "n_rows": n_rows,
        "exact_duplicate_rows_extra": exact_dup_extra,
        "exact_duplicate_rows_involved": int(exact_dup_mask.sum()),
        "exact_duplicate_pct": (exact_dup_extra / n_rows * 100.0) if n_rows else 0.0,
        "feature_duplicate_rows_extra": feat_dup_extra,
        "feature_duplicate_rows_involved": int(feat_dup_mask.sum()),
        "feature_duplicate_pct": (feat_dup_extra / n_rows * 100.0) if n_rows else 0.0,
        "conflicting_target_groups": conflict_groups,
        "conflicting_target_rows": conflict_rows,
        "conflict_examples": conflict_examples,
    }


def detect_constant_and_near_constant(
    df: pd.DataFrame,
    dominance_threshold: float = 0.95,
) -> pd.DataFrame:
    """Flag constant and near-constant features based on dominant value frequency.

    Args:
        df: Input DataFrame.
        dominance_threshold: Minimum proportion of the most frequent value to
            classify a feature as near-constant.

    Returns:
        DataFrame sorted by descending dominant value share.
    """
    n_rows = len(df)
    records: list[dict[str, Any]] = []

    for col in df.columns:
        counts = df[col].value_counts(dropna=False)
        top_val = counts.index[0]
        top_count = int(counts.iloc[0])
        top_share = top_count / n_rows if n_rows else 0.0
        n_unique = int(len(counts))

        records.append(
            {
                "column": col,
                "n_unique": n_unique,
                "top_value": top_val,
                "top_count": top_count,
                "top_share_pct": top_share * 100.0,
                "is_constant": n_unique <= 1,
                "is_near_constant": top_share >= dominance_threshold,
            }
        )

    return (
        pd.DataFrame(records)
        .set_index("column")
        .sort_values("top_share_pct", ascending=False)
    )


def run_logical_consistency_checks(
    df: pd.DataFrame,
    rules: list[ConsistencyRule],
) -> pd.DataFrame:
    """Evaluate a list of vectorized domain/logical consistency rules.

    Args:
        df: Input DataFrame.
        rules: Sequence of ``(rule_name, description, predicate_fn)`` tuples where
            ``predicate_fn(df)`` returns a boolean Series flagging violations.

    Returns:
        DataFrame summarizing violation counts and percentages for each rule.
    """
    n_rows = len(df)
    records: list[dict[str, Any]] = []

    for name, description, predicate in rules:
        mask = predicate(df)
        n_violations = int(mask.sum())
        records.append(
            {
                "rule": name,
                "violations": n_violations,
                "violation_pct": (n_violations / n_rows * 100.0) if n_rows else 0.0,
                "description": description,
            }
        )

    return pd.DataFrame(records).set_index("rule")


def get_house_sales_consistency_rules() -> list[ConsistencyRule]:
    """Return domain consistency rules for ``reg_num_house_sales``."""
    return [
        (
            "zero_bedrooms",
            "Properties with 0 bedrooms",
            lambda d: d["bedrooms"] == 0,
        ),
        (
            "extreme_bedrooms_gt10",
            "Properties with > 10 bedrooms (potential data-entry typo)",
            lambda d: d["bedrooms"] > 10,
        ),
        (
            "zero_bathrooms",
            "Properties with 0 bathrooms",
            lambda d: d["bathrooms"] == 0,
        ),
        (
            "sqft_identity_mismatch",
            "sqft_living != sqft_above + sqft_basement",
            lambda d: (
                ~np.isclose(d["sqft_living"], d["sqft_above"] + d["sqft_basement"])
            ),
        ),
        (
            "living_exceeds_lot",
            "sqft_living > sqft_lot (multi-story or condo/townhouse footprint)",
            lambda d: d["sqft_living"] > d["sqft_lot"],
        ),
        (
            "renovated_before_built",
            "yr_renovated > 0 and yr_renovated < yr_built",
            lambda d: (d["yr_renovated"] > 0) & (d["yr_renovated"] < d["yr_built"]),
        ),
        (
            "renovated_same_year_built",
            "yr_renovated > 0 and yr_renovated == yr_built",
            lambda d: (d["yr_renovated"] > 0) & (d["yr_renovated"] == d["yr_built"]),
        ),
        (
            "non_positive_areas",
            "Any of sqft_living, sqft_lot, sqft_above, sqft_living15, sqft_lot15 <= 0",
            lambda d: (
                d[
                    [
                        "sqft_living",
                        "sqft_lot",
                        "sqft_above",
                        "sqft_living15",
                        "sqft_lot15",
                    ]
                ]
                <= 0
            ).any(axis=1),
        ),
        (
            "negative_basement",
            "sqft_basement < 0",
            lambda d: d["sqft_basement"] < 0,
        ),
        (
            "invalid_calendar_day",
            "Impossible month/day pair (e.g., Feb > 29, Apr/Jun/Sep/Nov > 30)",
            lambda d: (
                ((d["date_month"] == 2) & (d["date_day"] > 29))
                | (d["date_month"].isin([4, 6, 9, 11]) & (d["date_day"] > 30))
                | (~d["date_month"].between(1, 12))
                | (~d["date_day"].between(1, 31))
            ),
        ),
        (
            "coords_outside_king_county",
            "lat outside [47.0, 47.9] or long outside [-122.6, -121.0]",
            lambda d: (
                (~d["lat"].between(47.0, 47.9)) | (~d["long"].between(-122.6, -121.0))
            ),
        ),
    ]


def get_credit_default_consistency_rules() -> list[ConsistencyRule]:
    """Return domain consistency rules for the credit card default dataset."""
    pay_status_cols = ["x6", "x7", "x8", "x9", "x10", "x11"]
    bill_cols = ["x12", "x13", "x14", "x15", "x16", "x17"]
    pay_amt_cols = ["x18", "x19", "x20", "x21", "x22", "x23"]

    return [
        (
            "non_positive_credit_limit",
            "Credit limit x1 <= 0",
            lambda d: d["x1"] <= 0,
        ),
        (
            "invalid_gender_code",
            "Gender indicator x2 not in {0, 1}",
            lambda d: ~d["x2"].isin([0, 1]),
        ),
        (
            "implausible_age",
            "Age x5 < 18 or x5 > 100",
            lambda d: (d["x5"] < 18) | (d["x5"] > 100),
        ),
        (
            "undocumented_pay_status_codes",
            "Any of x6..x11 takes -2 or 0 (undocumented in original UCI codebook)",
            lambda d: d[pay_status_cols].isin([-2, 0]).any(axis=1),
        ),
        (
            "pay_status_out_of_range",
            "Any of x6..x11 outside [-2, 9]",
            lambda d: ((d[pay_status_cols] < -2) | (d[pay_status_cols] > 9)).any(
                axis=1
            ),
        ),
        (
            "negative_bill_amount",
            "Any bill statement x12..x17 < 0 (credit overpayment / refund)",
            lambda d: (d[bill_cols] < 0).any(axis=1),
        ),
        (
            "negative_payment_amount",
            "Any payment amount x18..x23 < 0 (logically invalid)",
            lambda d: (d[pay_amt_cols] < 0).any(axis=1),
        ),
        (
            "sept_bill_exceeds_limit",
            "September bill x12 > credit limit x1 (over-limit balance)",
            lambda d: d["x12"] > d["x1"],
        ),
        (
            "no_consumption_with_positive_bill",
            "x6 == -2 (no consumption in Sept) while x12 > 0",
            lambda d: (d["x6"] == -2) & (d["x12"] > 0),
        ),
        (
            "paid_duly_with_zero_payment",
            "x6 == -1 (paid duly in Sept) while x12 > 0 and x18 == 0",
            lambda d: (d["x6"] == -1) & (d["x12"] > 0) & (d["x18"] == 0),
        ),
    ]


def assess_target_distribution(
    df: pd.DataFrame,
    target: str,
    task_type: str,
) -> dict[str, Any]:
    """Summarize target distribution for regression or classification tasks.

    Args:
        df: Input DataFrame.
        target: Name of the target column.
        task_type: Either ``"regression"`` or ``"classification"``.

    Returns:
        Dictionary of target summary metrics.
    """
    y = df[target]

    if task_type == "regression":
        q25, median, q75 = y.quantile([0.25, 0.50, 0.75]).to_numpy()
        iqr = float(q75 - q25)
        lower_fence = q25 - 1.5 * iqr
        upper_fence = q75 + 1.5 * iqr
        iqr_outliers = int(((y < lower_fence) | (y > upper_fence)).sum())
        return {
            "task_type": "regression",
            "n_samples": int(len(y)),
            "mean": float(y.mean()),
            "std": float(y.std()),
            "min": float(y.min()),
            "q25": float(q25),
            "median": float(median),
            "q75": float(q75),
            "max": float(y.max()),
            "iqr": iqr,
            "skew": float(y.skew()),
            "kurtosis": float(y.kurtosis()),
            "iqr_outlier_count": iqr_outliers,
            "iqr_outlier_pct": iqr_outliers / len(y) * 100.0 if len(y) else 0.0,
        }

    if task_type == "classification":
        counts = y.value_counts(dropna=False).sort_index()
        props = counts / len(y)
        entropy = float(-(props * np.log2(np.clip(props, 1e-12, 1.0))).sum())
        imbalance_ratio = (
            float(counts.max() / counts.min()) if counts.min() > 0 else np.inf
        )
        return {
            "task_type": "classification",
            "n_samples": int(len(y)),
            "n_classes": int(len(counts)),
            "class_counts": counts.to_dict(),
            "class_proportions": {k: float(v) for k, v in props.items()},
            "imbalance_ratio": imbalance_ratio,
            "shannon_entropy_bits": entropy,
        }

    raise ValueError(f"Unsupported task_type: {task_type!r}")


def assess_leakage_indicators(
    df: pd.DataFrame,
    target: str,
    task_type: str,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute statistical indicators of potential target leakage and collinearity.

    Args:
        df: Input DataFrame.
        target: Name of the target column.
        task_type: Either ``"regression"`` or ``"classification"``.
        random_state: Random seed for mutual information estimation.

    Returns:
        Dictionary containing:
        - ``target_associations``: Feature-vs-target association table (Pearson r,
          Spearman rho, mutual information, row-index rank correlation, flags).
        - ``high_collinearity_pairs``: Feature pairs with ``|Pearson r| >= 0.95``.
        - ``target_row_index_spearman_rho``: Spearman rank correlation between
          the target and row position (detects target-sorted tables).
    """
    feature_cols = [col for col in df.columns if col != target]
    x_df = df[feature_cols]
    y = df[target]

    pearson_r = x_df.corrwith(y, method="pearson")
    spearman_rho = x_df.corrwith(y, method="spearman")

    row_index = pd.Series(np.arange(len(df)), index=df.index)
    index_rho = x_df.corrwith(row_index, method="spearman")
    target_index_rho = float(y.corr(row_index, method="spearman"))

    if task_type == "regression":
        mi_scores = mutual_info_regression(x_df, y, random_state=random_state)
    elif task_type == "classification":
        mi_scores = mutual_info_classif(x_df, y, random_state=random_state)
    else:
        raise ValueError(f"Unsupported task_type: {task_type!r}")

    target_assoc = pd.DataFrame(
        {
            "pearson_r": pearson_r,
            "abs_pearson_r": pearson_r.abs(),
            "spearman_rho": spearman_rho,
            "abs_spearman_rho": spearman_rho.abs(),
            "mutual_info": mi_scores,
            "row_index_spearman_rho": index_rho,
            "flag_near_deterministic": (pearson_r.abs() >= 0.95)
            | (spearman_rho.abs() >= 0.95),
            "flag_index_correlated": index_rho.abs() >= 0.50,
        },
        index=feature_cols,
    ).sort_values("mutual_info", ascending=False)
    target_assoc.index.name = "feature"

    corr_matrix = x_df.corr(method="pearson").abs()
    upper_mask = np.triu(np.ones(corr_matrix.shape, dtype=bool), k=1)
    upper_corr = corr_matrix.where(upper_mask)
    high_pairs = (
        upper_corr.stack()
        .reset_index()
        .rename(
            columns={"level_0": "feature_1", "level_1": "feature_2", 0: "abs_pearson_r"}
        )
    )
    high_pairs = (
        high_pairs[high_pairs["abs_pearson_r"] >= 0.95]
        .sort_values("abs_pearson_r", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "target_associations": target_assoc,
        "high_collinearity_pairs": high_pairs,
        "target_row_index_spearman_rho": target_index_rho,
    }


def build_quality_summary(
    dataset_reports: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Assemble a side-by-side Phase 1 quality summary across datasets.

    Args:
        dataset_reports: Mapping from dataset name to metric dictionaries.

    Returns:
        DataFrame with one row per dataset summarizing key quality indicators.
    """
    return pd.DataFrame.from_dict(dataset_reports, orient="index")
