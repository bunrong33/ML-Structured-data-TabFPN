"""Unit tests for Phase 5 modern tabular DL and foundation models."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.models.tabicl import TabICLv2Estimator
from src.models.tabm import TabMEstimator
from src.models.tabr import TabREstimator, TabRNetwork
from src.train_modern import build_modern_model, load_combined_val_metrics


def _make_synthetic_data(
    n_train: int = 120, n_val: int = 40, n_features: int = 8, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cols = [f"f{i}" for i in range(n_features)]
    x_tr = pd.DataFrame(rng.normal(size=(n_train, n_features)), columns=cols)
    x_va = pd.DataFrame(rng.normal(size=(n_val, n_features)), columns=cols)
    w = rng.normal(size=n_features)
    y_reg_tr = x_tr.to_numpy() @ w + 0.1 * rng.normal(size=n_train)
    y_reg_va = x_va.to_numpy() @ w + 0.1 * rng.normal(size=n_val)
    y_clf_tr = (y_reg_tr > np.median(y_reg_tr)).astype(int)
    y_clf_va = (y_reg_va > np.median(y_reg_tr)).astype(int)
    return x_tr, x_va, y_reg_tr, y_reg_va, y_clf_tr, y_clf_va


def test_tabr_self_masking_prevents_self_retrieval() -> None:
    torch.manual_seed(0)
    net = TabRNetwork(
        n_features=4,
        task_type="regression",
        d_main=16,
        context_size=2,
        context_dropout=0.0,
        dropout0=0.0,
        use_periodic_embeddings=False,
    )
    net.eval()
    x = torch.randn(5, 4)
    _, keys = net.encode(x)
    y_a = torch.tensor([100.0, 0.0, 0.0, 0.0, 0.0])
    y_b = torch.tensor([-100.0, 0.0, 0.0, 0.0, 0.0])

    # When sample 0 is masked from itself, changing y[0] must not affect pred[0].
    idx = torch.tensor([0])
    pred_a = net(x[:1], keys, y_a, query_indices=idx)
    pred_b = net(x[:1], keys, y_b, query_indices=idx)
    assert torch.allclose(pred_a, pred_b, atol=1e-6)


@pytest.mark.parametrize("task_type", ["regression", "classification"])
def test_tabr_estimator_fit_predict_and_checkpoint(
    task_type: str, tmp_path: Path
) -> None:
    x_tr, x_va, y_reg_tr, y_reg_va, y_clf_tr, y_clf_va = _make_synthetic_data()
    y_tr, y_va = (
        (y_reg_tr, y_reg_va) if task_type == "regression" else (y_clf_tr, y_clf_va)
    )

    ckpt = tmp_path / f"tabr_{task_type}.pt"
    hist = tmp_path / f"tabr_{task_type}_history.json"
    est = TabREstimator(
        task_type=task_type,  # type: ignore[arg-type]
        d_main=32,
        context_size=16,
        max_epochs=3,
        patience=2,
        batch_size=32,
        device="cpu",
    )
    est.fit(x_tr, y_tr, x_val=x_va, y_val=y_va, checkpoint_path=ckpt, history_path=hist)

    assert ckpt.exists()
    assert hist.exists()
    assert est.best_epoch_ >= 1
    assert len(est.history_) >= 1

    preds = est.predict(x_va)
    assert preds.shape == (len(x_va),)
    assert np.all(np.isfinite(preds))
    if task_type == "classification":
        probs = est.predict_proba(x_va)
        assert probs.shape == (len(x_va), 2)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


@pytest.mark.parametrize("task_type", ["regression", "classification"])
def test_tabm_estimator_fit_predict_and_checkpoint(
    task_type: str, tmp_path: Path
) -> None:
    x_tr, x_va, y_reg_tr, y_reg_va, y_clf_tr, y_clf_va = _make_synthetic_data()
    y_tr, y_va = (
        (y_reg_tr, y_reg_va) if task_type == "regression" else (y_clf_tr, y_clf_va)
    )

    ckpt = tmp_path / f"tabm_{task_type}.pt"
    hist = tmp_path / f"tabm_{task_type}_history.json"
    est = TabMEstimator(
        task_type=task_type,  # type: ignore[arg-type]
        k=8,
        d_block=32,
        n_blocks=1,
        n_bins=8,
        d_embedding=8,
        max_epochs=3,
        patience=2,
        batch_size=32,
        device="cpu",
    )
    est.fit(x_tr, y_tr, x_val=x_va, y_val=y_va, checkpoint_path=ckpt, history_path=hist)

    assert ckpt.exists()
    assert hist.exists()
    assert est.best_epoch_ >= 1

    preds = est.predict(x_va)
    assert preds.shape == (len(x_va),)
    assert np.all(np.isfinite(preds))
    if task_type == "classification":
        probs = est.predict_proba(x_va)
        assert probs.shape == (len(x_va), 2)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_tabicl_estimator_config_and_unfitted_guard() -> None:
    reg = TabICLv2Estimator(task_type="regression", n_estimators=4, device="cpu")
    clf = TabICLv2Estimator(task_type="classification", n_estimators=4, device="cpu")
    assert "v2" in reg.get_config()["checkpoint_version"]
    assert "v2" in clf.get_config()["checkpoint_version"]
    with pytest.raises(RuntimeError, match="fitted"):
        reg.predict(np.zeros((2, 4)))
    with pytest.raises(ValueError, match="classification"):
        reg.predict_proba(np.zeros((2, 4)))


def test_build_modern_model_preprocessing_mapping() -> None:
    _, fam_r = build_modern_model("tabr", "regression", device="cpu")
    _, fam_m = build_modern_model("tabm", "classification", device="cpu")
    _, fam_i = build_modern_model("tabicl", "regression", device="cpu")
    assert fam_r == "neural_quantile"
    assert fam_m == "neural_quantile"
    assert fam_i == "tabicl"


def test_load_combined_val_metrics(tmp_path: Path) -> None:
    metrics_dir = tmp_path / "results" / "metrics"
    metrics_dir.mkdir(parents=True)
    pd.DataFrame([{"model": "xgboost", "feature_set": "F0", "rmse": 0.20}]).to_csv(
        metrics_dir / "regression_baselines_val_metrics.csv", index=False
    )
    pd.DataFrame([{"model": "tabm", "feature_set": "F0", "rmse": 0.18}]).to_csv(
        metrics_dir / "regression_modern_val_metrics.csv", index=False
    )
    combined = load_combined_val_metrics("regression", project_root=tmp_path)
    assert list(combined["model"]) == ["tabm", "xgboost"]
    assert set(combined["phase"]) == {"Phase 4 (Classical)", "Phase 5 (Modern DL / FM)"}
