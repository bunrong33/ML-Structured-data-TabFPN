"""Statistical inference, paired bootstrap CIs, and multiple-comparison tests.

Implements non-parametric bootstrap confidence intervals, paired bootstrap
comparisons, paired Wilcoxon signed-rank tests on per-sample losses, effect
sizes (Cohen's d), and Holm-Bonferroni correction for Phase 7 evaluation.
"""

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score, root_mean_squared_error

TaskType = Literal["regression", "classification"]


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_resamples: int = 1000,
    ci: float = 0.95,
    random_state: int = 42,
) -> dict[str, float]:
    """Compute non-parametric bootstrap mean, std, and percentile CI.

    Args:
        y_true: Ground-truth targets.
        y_pred: Model predictions or predicted probabilities.
        metric_fn: Scalar metric callable ``(y_true, y_pred) -> float``.
        n_resamples: Number of bootstrap resamples.
        ci: Confidence level (default ``0.95``).
        random_state: Fixed RNG seed for reproducibility.

    Returns:
        Dictionary with ``point``, ``boot_mean``, ``boot_std``, ``ci_low``,
        and ``ci_high``.
    """
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    n = len(y_t)
    rng = np.random.default_rng(random_state)
    scores: list[float] = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        try:
            scores.append(float(metric_fn(y_t[idx], y_p[idx])))
        except ValueError:
            continue

    arr = np.asarray(scores, dtype=np.float64)
    alpha = (1.0 - ci) / 2.0
    return {
        "point": float(metric_fn(y_t, y_p)),
        "boot_mean": float(arr.mean()),
        "boot_std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "ci_low": float(np.quantile(arr, alpha)),
        "ci_high": float(np.quantile(arr, 1.0 - alpha)),
    }


def holm_bonferroni_correction(p_values: list[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down adjustment for multiple comparisons.

    Args:
        p_values: Raw p-values for ``m`` hypothesis tests.

    Returns:
        Adjusted p-values in the original input order, clipped to ``[0, 1]``.
    """
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, float(p_values[idx]) * (m - rank))
        running_max = max(running_max, adj)
        adjusted[idx] = running_max
    return adjusted.tolist()


def paired_bootstrap_comparison(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_resamples: int = 1000,
    ci: float = 0.95,
    random_state: int = 42,
) -> dict[str, float]:
    """Compare two models via paired bootstrap on identical resamples.

    Computes ``delta = metric(A) - metric(B)`` across paired resamples,
    reporting the percentile CI, two-sided bootstrap p-value, and effect size.
    """
    y_t = np.asarray(y_true)
    p_a = np.asarray(pred_a)
    p_b = np.asarray(pred_b)
    n = len(y_t)
    rng = np.random.default_rng(random_state)

    diffs: list[float] = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        try:
            m_a = float(metric_fn(y_t[idx], p_a[idx]))
            m_b = float(metric_fn(y_t[idx], p_b[idx]))
            diffs.append(m_a - m_b)
        except ValueError:
            continue

    arr = np.asarray(diffs, dtype=np.float64)
    alpha = (1.0 - ci) / 2.0
    p_le = float(np.mean(arr <= 0.0))
    p_ge = float(np.mean(arr >= 0.0))
    p_two_sided = min(1.0, 2.0 * min(p_le, p_ge))
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {
        "diff_point": float(metric_fn(y_t, p_a) - metric_fn(y_t, p_b)),
        "diff_mean": float(arr.mean()),
        "diff_ci_low": float(np.quantile(arr, alpha)),
        "diff_ci_high": float(np.quantile(arr, 1.0 - alpha)),
        "boot_p_value": p_two_sided,
        "boot_z_effect": float(arr.mean() / std) if std > 0.0 else 0.0,
    }


def paired_significance_table(
    y_true: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    task_type: TaskType,
    *,
    reference_model: str | None = None,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare every model against a reference model with Holm-Bonferroni correction.

    Uses paired bootstrap on the primary metric (RMSE or ROC-AUC) plus a
    paired Wilcoxon signed-rank test and Cohen's d on per-sample losses
    (squared errors for regression, Brier losses for classification).
    """
    y_t = np.asarray(y_true, dtype=np.float64)
    metric_fn: Callable[[np.ndarray, np.ndarray], float] = (
        (lambda yt, yp: float(root_mean_squared_error(yt, yp)))
        if task_type == "regression"
        else (lambda yt, yp: float(roc_auc_score(yt, yp)))
    )

    if reference_model is None:
        scores = {m: metric_fn(y_t, p) for m, p in preds_by_model.items()}
        reference_model = (
            min(scores, key=scores.__getitem__)
            if task_type == "regression"
            else max(scores, key=scores.__getitem__)
        )

    ref_pred = np.asarray(preds_by_model[reference_model], dtype=np.float64)
    ref_loss = (y_t - ref_pred) ** 2

    rows: list[dict[str, Any]] = []
    for model_name, pred in preds_by_model.items():
        if model_name == reference_model:
            continue
        p = np.asarray(pred, dtype=np.float64)
        boot = paired_bootstrap_comparison(
            y_t,
            p,
            ref_pred,
            metric_fn,
            n_resamples=n_resamples,
            random_state=random_state,
        )
        loss_diff = (y_t - p) ** 2 - ref_loss
        if np.allclose(loss_diff, 0.0):
            w_p = 1.0
            cohens_d = 0.0
        else:
            _, w_p_raw = wilcoxon(loss_diff, zero_method="wilcox")
            w_p = float(w_p_raw)
            sd = float(np.std(loss_diff, ddof=1))
            cohens_d = float(np.mean(loss_diff) / sd) if sd > 0.0 else 0.0

        rows.append(
            {
                "model": model_name,
                "reference_model": reference_model,
                "metric": "rmse" if task_type == "regression" else "roc_auc",
                "diff_vs_ref": boot["diff_point"],
                "ci_low": boot["diff_ci_low"],
                "ci_high": boot["diff_ci_high"],
                "boot_p_value": boot["boot_p_value"],
                "wilcoxon_p_value": w_p,
                "cohens_d_loss": cohens_d,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["boot_p_holm"] = holm_bonferroni_correction(df["boot_p_value"].tolist())
    df["wilcoxon_p_holm"] = holm_bonferroni_correction(df["wilcoxon_p_value"].tolist())
    df["significant_boot_holm"] = df["boot_p_holm"] < alpha
    df["significant_wilcoxon_holm"] = df["wilcoxon_p_holm"] < alpha
    return df.sort_values("boot_p_holm").reset_index(drop=True)
