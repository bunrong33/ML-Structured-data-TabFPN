"""Reusable, vectorized functions for Phase 2 exploratory data analysis."""

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.neighbors import NearestNeighbors

from src.data_quality import (
    assess_leakage_indicators,
    compute_descriptive_stats,
)


def verify_split_integrity(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target: str,
    task_type: str,
) -> pd.DataFrame:
    """Verify split disjointness, sizes, and target distribution parity.

    Args:
        train_df: Training split DataFrame.
        val_df: Validation split DataFrame.
        test_df: Test split DataFrame.
        target: Name of the target column.
        task_type: Either ``"regression"`` or ``"classification"``.

    Returns:
        Summary DataFrame with one row per split and parity diagnostics.

    Raises:
        AssertionError: If any row index overlaps between splits.
    """
    idx_train, idx_val, idx_test = train_df.index, val_df.index, test_df.index
    if (
        idx_train.isin(idx_val).any()
        or idx_train.isin(idx_test).any()
        or idx_val.isin(idx_test).any()
    ):
        raise AssertionError("Overlap detected between train/val/test indices.")

    total = len(train_df) + len(val_df) + len(test_df)
    splits = [("train", train_df), ("val", val_df), ("test", test_df)]
    rows: list[dict[str, Any]] = []

    for name, part in splits:
        y = part[target]
        record: dict[str, Any] = {
            "split": name,
            "n_rows": len(part),
            "share_pct": len(part) / total * 100.0 if total else 0.0,
        }
        if task_type == "regression":
            ks_stat, ks_p = (
                (0.0, 1.0) if name == "train" else stats.ks_2samp(train_df[target], y)
            )
            record.update(
                {
                    "target_mean": float(y.mean()),
                    "target_std": float(y.std()),
                    "target_median": float(y.median()),
                    "ks_stat_vs_train": float(ks_stat),
                    "ks_pvalue_vs_train": float(ks_p),
                }
            )
        elif task_type == "classification":
            pos_rate = float((y == 1).mean())
            record.update(
                {
                    "class_0_count": int((y == 0).sum()),
                    "class_1_count": int((y == 1).sum()),
                    "class_1_rate_pct": pos_rate * 100.0,
                }
            )
        else:
            raise ValueError(f"Unsupported task_type: {task_type!r}")
        rows.append(record)

    return pd.DataFrame(rows).set_index("split")


def compute_outlier_profile(
    df: pd.DataFrame,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Profile dispersion, skewness, kurtosis, and outlier prevalence per feature.

    Uses both Tukey IQR fences (1.5x and 3.0x IQR) and robust MAD z-scores
    (|z_mad| > 3.5) in vectorized form.

    Args:
        df: Training DataFrame.
        columns: Optional subset of numeric columns.

    Returns:
        DataFrame sorted by descending mild IQR outlier percentage.
    """
    desc = compute_descriptive_stats(df, columns=columns)
    numeric_df = df[desc.index]

    q25 = desc["q25"]
    q75 = desc["q75"]
    iqr = desc["iqr"]
    median = desc["median"]

    mild_mask = (numeric_df < (q25 - 1.5 * iqr)) | (numeric_df > (q75 + 1.5 * iqr))
    extreme_mask = (numeric_df < (q25 - 3.0 * iqr)) | (numeric_df > (q75 + 3.0 * iqr))

    mad = (numeric_df - median).abs().median()
    # Scale MAD by 1.4826 for normal-distribution consistency; guard zero-MAD columns.
    safe_mad = mad.replace(0.0, np.nan)
    robust_z = (numeric_df - median).abs() / (1.4826 * safe_mad)
    mad_outlier_pct = (robust_z > 3.5).mean() * 100.0

    profile = pd.DataFrame(
        {
            "median": median,
            "iqr": iqr,
            "skew": desc["skew"],
            "kurtosis": desc["kurtosis"],
            "zero_pct": desc["zero_pct"],
            "iqr_1_5_count": mild_mask.sum(),
            "iqr_1_5_pct": mild_mask.mean() * 100.0,
            "iqr_3_0_count": extreme_mask.sum(),
            "iqr_3_0_pct": extreme_mask.mean() * 100.0,
            "mad_z_gt_3_5_pct": mad_outlier_pct,
        }
    )
    return profile.sort_values("iqr_1_5_pct", ascending=False)


def compute_bivariate_target_summary(
    df: pd.DataFrame,
    target: str,
    task_type: str,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute feature-target bivariate associations and non-parametric tests.

    Reuses ``assess_leakage_indicators`` for Pearson, Spearman, and mutual
    information. For classification, adds class-conditional medians, Mann-Whitney
    U p-values, and rank-biserial effect sizes. For regression, adds the
    non-linearity gap ``|Spearman| - |Pearson|``.

    Args:
        df: Training DataFrame.
        target: Target column name.
        task_type: Either ``"regression"`` or ``"classification"``.
        random_state: Random seed for mutual information.

    Returns:
        Feature-indexed DataFrame sorted by descending mutual information.
    """
    leak = assess_leakage_indicators(
        df, target=target, task_type=task_type, random_state=random_state
    )
    assoc = leak["target_associations"][
        ["pearson_r", "spearman_rho", "mutual_info"]
    ].copy()

    if task_type == "regression":
        assoc["spearman_minus_pearson"] = (
            assoc["spearman_rho"].abs() - assoc["pearson_r"].abs()
        )
        return assoc

    if task_type == "classification":
        y = df[target]
        mask_0 = y == 0
        mask_1 = y == 1
        n0 = int(mask_0.sum())
        n1 = int(mask_1.sum())

        med_0 = df.loc[mask_0, assoc.index].median()
        med_1 = df.loc[mask_1, assoc.index].median()
        mean_0 = df.loc[mask_0, assoc.index].mean()
        mean_1 = df.loc[mask_1, assoc.index].mean()

        p_vals: dict[str, float] = {}
        rank_biserial: dict[str, float] = {}
        for col in assoc.index:
            u_stat, p_val = stats.mannwhitneyu(
                df.loc[mask_1, col], df.loc[mask_0, col], alternative="two-sided"
            )
            p_vals[col] = float(p_val)
            # Rank-biserial correlation in [-1, 1]: positive means class 1 > class 0.
            rank_biserial[col] = float(2.0 * u_stat / (n0 * n1) - 1.0)

        assoc["median_y0"] = med_0
        assoc["median_y1"] = med_1
        assoc["mean_y0"] = mean_0
        assoc["mean_y1"] = mean_1
        assoc["rank_biserial_r"] = pd.Series(rank_biserial)
        assoc["mwu_pvalue"] = pd.Series(p_vals)
        return assoc

    raise ValueError(f"Unsupported task_type: {task_type!r}")


def compute_multicollinearity_vif(
    df: pd.DataFrame,
    feature_cols: list[str],
    tol: float = 1e-10,
) -> pd.DataFrame:
    """Compute Variance Inflation Factors (VIF) safely under rank deficiency.

    Regresses each standardized feature on all other features using least squares
    via ``np.linalg.lstsq`` so exact linear identities (e.g., ``sqft_living =
    sqft_above + sqft_basement``) cleanly yield ``r2 = 1.0`` and ``vif = inf``.

    Args:
        df: Training DataFrame.
        feature_cols: List of numeric feature columns.
        tol: Threshold below which ``1 - R^2`` is treated as exact collinearity.

    Returns:
        DataFrame indexed by feature with ``r2_on_others`` and ``vif``, sorted
        by descending VIF.
    """
    x_raw = df[feature_cols].to_numpy(dtype=float)
    std = x_raw.std(axis=0, ddof=0)
    x_std = (x_raw - x_raw.mean(axis=0)) / np.where(std == 0, 1.0, std)
    n_features = len(feature_cols)

    records: list[dict[str, Any]] = []
    for idx, col in enumerate(feature_cols):
        y_col = x_std[:, idx]
        other_mask = np.ones(n_features, dtype=bool)
        other_mask[idx] = False
        x_other = x_std[:, other_mask]

        coef, *_ = np.linalg.lstsq(x_other, y_col, rcond=None)
        y_hat = x_other @ coef
        ss_res = float(np.sum((y_col - y_hat) ** 2))
        ss_tot = float(np.sum((y_col - y_col.mean()) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
        r2 = float(np.clip(r2, 0.0, 1.0))
        vif = np.inf if (1.0 - r2) <= tol else float(1.0 / (1.0 - r2))

        records.append({"feature": col, "r2_on_others": r2, "vif": vif})

    return (
        pd.DataFrame(records).set_index("feature").sort_values("vif", ascending=False)
    )


def compute_top_correlated_pairs(
    df: pd.DataFrame,
    feature_cols: list[str],
    method: str = "pearson",
    threshold: float = 0.50,
) -> pd.DataFrame:
    """Return feature pairs whose absolute correlation meets or exceeds threshold.

    Args:
        df: Training DataFrame.
        feature_cols: Numeric feature column names.
        method: Correlation method (``"pearson"`` or ``"spearman"``).
        threshold: Minimum absolute correlation to retain.

    Returns:
        DataFrame of ``(feature_1, feature_2, corr, abs_corr)`` sorted descending.
    """
    corr = df[feature_cols].corr(method=method)
    upper_mask = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    pairs = (
        corr.where(upper_mask)
        .stack()
        .reset_index()
        .rename(columns={"level_0": "feature_1", "level_1": "feature_2", 0: "corr"})
    )
    pairs["abs_corr"] = pairs["corr"].abs()
    return (
        pairs[pairs["abs_corr"] >= threshold]
        .sort_values("abs_corr", ascending=False)
        .reset_index(drop=True)
    )


def compute_spatial_autocorrelation(
    df: pd.DataFrame,
    columns: list[str],
    coord_cols: tuple[str, str] = ("lat", "long"),
    k: int = 15,
) -> pd.DataFrame:
    """Compute k-NN Moran's I spatial autocorrelation for selected variables.

    Uses row-standardized k-nearest-neighbor weights in standardized coordinate
    space (excluding self-neighbors).

    Args:
        df: Training DataFrame containing coordinate and target/feature columns.
        columns: Variables for which to compute Moran's I and neighbor correlation.
        coord_cols: Tuple of ``(latitude_col, longitude_col)``.
        k: Number of spatial nearest neighbors.

    Returns:
        DataFrame indexed by variable with ``morans_i`` and ``knn_mean_pearson_r``.
    """
    coords = df[list(coord_cols)].to_numpy(dtype=float)
    coords_std = (coords - coords.mean(axis=0)) / coords.std(axis=0)

    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
    nn.fit(coords_std)
    _, indices = nn.kneighbors(coords_std)
    nbr_idx = indices[:, 1:]  # Drop self (index 0).

    rows: list[dict[str, Any]] = []
    for col in columns:
        vals = df[col].to_numpy(dtype=float)
        z = vals - vals.mean()
        denom = float(np.sum(z**2))
        nbr_z_mean = z[nbr_idx].mean(axis=1)
        morans_i = float(np.sum(z * nbr_z_mean) / denom) if denom > 0 else 0.0
        nbr_vals_mean = vals[nbr_idx].mean(axis=1)
        knn_corr = float(np.corrcoef(vals, nbr_vals_mean)[0, 1])
        rows.append(
            {
                "variable": col,
                "k_neighbors": k,
                "morans_i": morans_i,
                "knn_mean_pearson_r": knn_corr,
            }
        )

    return pd.DataFrame(rows).set_index("variable")


def summarize_repayment_and_financial_behavior(
    df: pd.DataFrame,
    target: str = "y",
) -> dict[str, pd.DataFrame]:
    """Summarize repayment-status risk curves and financial behavior by class.

    All derived diagnostic ratios (e.g., bill-to-limit utilization) are computed
    transiently without mutating ``df``.

    Args:
        df: Training DataFrame for ``clf_cat_default-of-credit-card-clients``.
        target: Binary target column name.

    Returns:
        Dictionary with keys:
        - ``sept_repayment_risk``: Default rate and count by ``x6`` (Sept status).
        - ``monthly_delay_default_rate``: Default rate when delayed (status >= 1)
          vs. not delayed across ``x6..x11``.
        - ``financial_class_profile``: Class-conditional medians and behavioral
          rates (credit limit, bill, payment, utilization, over-limit, zero-pay).
    """
    sept_risk = (
        df.groupby("x6")[target]
        .agg(count="size", default_rate="mean")
        .assign(
            share_pct=lambda d: d["count"] / len(df) * 100.0,
            default_rate_pct=lambda d: d["default_rate"] * 100.0,
        )[["count", "share_pct", "default_rate_pct"]]
    )

    pay_cols = ["x6", "x7", "x8", "x9", "x10", "x11"]
    month_labels = ["Sept", "Aug", "Jul", "Jun", "May", "Apr"]
    delay_rows: list[dict[str, Any]] = []
    for col, label in zip(pay_cols, month_labels, strict=True):
        delayed = df[col] >= 1
        delay_rows.append(
            {
                "feature": col,
                "month": label,
                "delayed_pct": float(delayed.mean() * 100.0),
                "default_rate_if_delayed_pct": float(
                    df.loc[delayed, target].mean() * 100.0
                ),
                "default_rate_if_not_delayed_pct": float(
                    df.loc[~delayed, target].mean() * 100.0
                ),
            }
        )
    monthly_delay = pd.DataFrame(delay_rows).set_index("feature")

    # Transient diagnostic series (never mutating df).
    bill_cols = ["x12", "x13", "x14", "x15", "x16", "x17"]
    pay_amt_cols = ["x18", "x19", "x20", "x21", "x22", "x23"]
    util_sept = df["x12"] / df["x1"]
    mean_bill = df[bill_cols].mean(axis=1)
    mean_pay = df[pay_amt_cols].mean(axis=1)
    any_delay = (df[pay_cols] >= 1).any(axis=1)
    over_limit_sept = df["x12"] > df["x1"]
    zero_pay_sept = df["x18"] == 0

    diag_df = pd.DataFrame(
        {
            "limit_bal_x1": df["x1"],
            "age_x5": df["x5"],
            "sept_bill_x12": df["x12"],
            "mean_6m_bill": mean_bill,
            "sept_pay_x18": df["x18"],
            "mean_6m_pay": mean_pay,
            "sept_utilization_ratio": util_sept,
            "any_delay_6m_pct": any_delay.astype(float) * 100.0,
            "over_limit_sept_pct": over_limit_sept.astype(float) * 100.0,
            "zero_pay_sept_pct": zero_pay_sept.astype(float) * 100.0,
            target: df[target],
        }
    )

    med_metrics = [
        "limit_bal_x1",
        "age_x5",
        "sept_bill_x12",
        "mean_6m_bill",
        "sept_pay_x18",
        "mean_6m_pay",
        "sept_utilization_ratio",
    ]
    rate_metrics = ["any_delay_6m_pct", "over_limit_sept_pct", "zero_pay_sept_pct"]

    grouped = diag_df.groupby(target)
    med_table = grouped[med_metrics].median().T
    rate_table = grouped[rate_metrics].mean().T
    profile = pd.concat([med_table, rate_table])
    profile.columns = ["y=0 (No Default)", "y=1 (Default)"]
    profile["diff (y1 - y0)"] = profile["y=1 (Default)"] - profile["y=0 (No Default)"]

    return {
        "sept_repayment_risk": sept_risk,
        "monthly_delay_default_rate": monthly_delay,
        "financial_class_profile": profile,
    }
