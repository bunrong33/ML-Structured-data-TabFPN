"""Unit tests for Phase 4 baseline models, metrics, and training pipeline."""

import numpy as np
import pandas as pd
import pytest

from src.evaluate import (
    evaluate_classification,
    evaluate_regression,
    select_optimal_threshold,
)
from src.models.baselines import (
    CLASSIFICATION_MODELS,
    REGRESSION_MODELS,
    SupervisedTabularMLP,
    TabularMLPEncoder,
    build_baseline_model,
)


def test_evaluate_regression_metrics() -> None:
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.0, 2.0, 3.0, 4.0])
    metrics = evaluate_regression(y_true, y_pred)
    assert metrics["rmse"] == 0.0
    assert metrics["mae"] == 0.0
    assert metrics["r2"] == 1.0


def test_select_optimal_threshold_and_evaluate_classification() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    thresh = select_optimal_threshold(y_true, y_prob)
    assert 0.3 < thresh <= 0.7
    metrics = evaluate_classification(y_true, y_prob, threshold=thresh)
    assert metrics["roc_auc"] == 1.0
    assert metrics["pr_auc"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["balanced_accuracy"] == 1.0


def test_tabular_mlp_encoder_and_supervised_wrapper_regression() -> None:
    rng = np.random.default_rng(42)
    x_tr = pd.DataFrame(rng.normal(size=(64, 6)))
    y_tr = x_tr.iloc[:, 0].to_numpy() * 2.0 + 1.0
    x_va = pd.DataFrame(rng.normal(size=(16, 6)))
    y_va = x_va.iloc[:, 0].to_numpy() * 2.0 + 1.0

    mlp = SupervisedTabularMLP(
        task_type="regression",
        hidden_dims=(32, 32),
        batch_size=16,
        max_epochs=5,
        patience=3,
        random_state=42,
    )
    mlp.fit(x_tr, y_tr, x_val=x_va, y_val=y_va)
    assert isinstance(mlp.encoder_, TabularMLPEncoder)
    assert mlp.encoder_.emb_dim == 32
    preds = mlp.predict(x_va)
    assert preds.shape == (16,)
    assert np.isfinite(preds).all()


def test_supervised_mlp_classification_predict_proba() -> None:
    rng = np.random.default_rng(42)
    x_tr = pd.DataFrame(rng.normal(size=(64, 5)))
    y_tr = (x_tr.iloc[:, 0].to_numpy() > 0.0).astype(int)
    x_va = pd.DataFrame(rng.normal(size=(16, 5)))
    y_va = (x_va.iloc[:, 0].to_numpy() > 0.0).astype(int)

    mlp = SupervisedTabularMLP(
        task_type="classification",
        hidden_dims=(32, 32),
        batch_size=16,
        max_epochs=5,
        patience=3,
        random_state=42,
    )
    mlp.fit(x_tr, y_tr, x_val=x_va, y_val=y_va)
    probs = mlp.predict_proba(x_va)
    assert probs.shape == (16, 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=1), 1.0)


@pytest.mark.parametrize("model_name", REGRESSION_MODELS)
def test_build_regression_baselines(model_name: str) -> None:
    est, family, cfg = build_baseline_model(model_name, "regression", random_state=42)
    assert est is not None
    assert family in {"linear", "tree", "scarf"}
    assert isinstance(cfg, dict)


@pytest.mark.parametrize("model_name", CLASSIFICATION_MODELS)
def test_build_classification_baselines(model_name: str) -> None:
    est, family, cfg = build_baseline_model(
        model_name, "classification", random_state=42
    )
    assert est is not None
    assert family in {"linear", "tree", "scarf"}
    assert isinstance(cfg, dict)
