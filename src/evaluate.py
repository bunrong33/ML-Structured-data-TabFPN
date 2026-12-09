"""Evaluation metrics and validation threshold selection utilities."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)


def evaluate_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute standard regression metrics (RMSE, MAE, R2).

    Args:
        y_true: Ground-truth continuous targets.
        y_pred: Model point predictions.

    Returns:
        Dictionary containing ``rmse``, ``mae``, and ``r2``.
    """
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_regression_full(
    y_true_log: np.ndarray,
    y_pred_log: np.ndarray,
) -> dict[str, float]:
    """Compute regression metrics on both log-price and original price scales.

    Args:
        y_true_log: Ground-truth log-transformed targets.
        y_pred_log: Model predictions on log scale.

    Returns:
        Dictionary containing ``rmse``, ``mae``, ``r2`` (log scale) plus
        ``price_rmse``, ``price_mae``, and ``price_mape`` (original scale).
    """
    base = evaluate_regression(y_true_log, y_pred_log)
    y_true_orig = np.exp(np.clip(y_true_log, -20.0, 20.0))
    y_pred_orig = np.exp(np.clip(y_pred_log, -20.0, 20.0))
    mape = float(
        np.mean(np.abs(y_true_orig - y_pred_orig) / np.maximum(y_true_orig, 1e-8))
    )
    return {
        **base,
        "price_rmse": float(root_mean_squared_error(y_true_orig, y_pred_orig)),
        "price_mae": float(mean_absolute_error(y_true_orig, y_pred_orig)),
        "price_mape": mape,
    }


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) using uniform probability bins.

    Args:
        y_true: Binary ground-truth labels (0 or 1).
        y_prob: Predicted positive-class probabilities in ``[0, 1]``.
        n_bins: Number of equal-width bins in ``[0, 1]``.

    Returns:
        Weighted average absolute gap between bin accuracy and confidence.
    """
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        low, high = edges[i], edges[i + 1]
        mask = (y_p >= low) & (y_p <= high if i == n_bins - 1 else y_p < high)
        count = int(mask.sum())
        if count > 0:
            ece += (count / n) * abs(float(y_t[mask].mean()) - float(y_p[mask].mean()))
    return float(ece)


def select_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> float:
    """Select the probability threshold maximizing F1-score on validation data.

    Uses the exact thresholds from ``precision_recall_curve`` in vectorized form.

    Args:
        y_true: Binary ground-truth labels (0 or 1).
        y_prob: Predicted positive-class probabilities in ``[0, 1]``.

    Returns:
        Optimal decision threshold maximizing F1-score.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    denom = precision[:-1] + recall[:-1]
    f1_scores = np.where(denom > 0.0, 2.0 * precision[:-1] * recall[:-1] / denom, 0.0)
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def evaluate_classification(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute threshold-free and threshold-dependent binary classification metrics.

    Args:
        y_true: Binary ground-truth labels (0 or 1).
        y_prob: Predicted positive-class probabilities.
        threshold: Decision threshold converting probabilities to class labels.

    Returns:
        Dictionary containing ``roc_auc``, ``pr_auc``, ``f1``, ``precision``,
        ``recall``, ``balanced_accuracy``, and ``threshold``.
    """
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "threshold": float(threshold),
    }


def evaluate_classification_full(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute full classification metrics including Brier score and ECE.

    Args:
        y_true: Binary ground-truth labels (0 or 1).
        y_prob: Predicted positive-class probabilities.
        threshold: Frozen decision threshold (selected on validation data).
        n_bins: Number of bins for Expected Calibration Error.

    Returns:
        Dictionary with standard classification metrics plus ``brier_score``
        and ``ece``.
    """
    base = evaluate_classification(y_true, y_prob, threshold=threshold)
    probs = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    return {
        **base,
        "brier_score": float(brier_score_loss(y_true, probs)),
        "ece": expected_calibration_error(y_true, probs, n_bins=n_bins),
    }
