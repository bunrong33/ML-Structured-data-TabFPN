"""Evaluation metrics and validation threshold selection utilities."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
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
