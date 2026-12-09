"""Classical ML baselines and reference PyTorch MLP encoder for SCARF."""

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.preprocessing import ModelFamily
from src.utils import (
    get_device,
    get_peak_gpu_memory_mb,
    is_cuda_available,
    reset_peak_gpu_memory,
    set_global_seed,
)

TaskType = Literal["regression", "classification"]

REGRESSION_MODELS: tuple[str, ...] = (
    "ridge",
    "random_forest",
    "xgboost",
    "catboost",
    "mlp",
)

CLASSIFICATION_MODELS: tuple[str, ...] = (
    "logistic_regression",
    "random_forest",
    "xgboost",
    "catboost",
    "mlp",
)


class TabularMLPEncoder(nn.Module):
    """Reference MLP encoder reusable as the backbone for SCARF experiments.

    Architecture follows standard tabular contrastive learning practice:
    stacked ``Linear -> BatchNorm1d -> ReLU -> Dropout`` blocks mapping input
    features into a dense representation space.

    Args:
        in_features: Number of preprocessed input features.
        hidden_dims: Widths of consecutive hidden encoder layers.
        dropout: Dropout probability applied after each activation.
    """

    def __init__(
        self,
        in_features: int,
        hidden_dims: tuple[int, ...] = (256, 256, 256),
        dropout: float = 0.1,
    ) -> None:
        """Initialize the MLP encoder blocks."""
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = in_features
        for dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev_dim, dim),
                    nn.BatchNorm1d(dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            prev_dim = dim
        self.net = nn.Sequential(*layers)
        self.emb_dim = prev_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input tabular features into dense embeddings."""
        return self.net(x)


class SupervisedTabularMLP:
    """Supervised MLP built on ``TabularMLPEncoder`` with validation early stopping.

    Exposes a lightweight scikit-learn-like interface (``fit``, ``predict``,
    ``predict_proba``) so all classical baselines share one training pipeline.
    """

    def __init__(
        self,
        task_type: TaskType,
        hidden_dims: tuple[int, ...] = (256, 256, 256),
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        max_epochs: int = 100,
        patience: int = 15,
        random_state: int = 42,
        device: str = "auto",
    ) -> None:
        """Initialize hyperparameters and resolve compute device."""
        self.task_type = task_type
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.random_state = random_state
        self.device = get_device(device)

        self.encoder_: TabularMLPEncoder | None = None
        self.head_: nn.Linear | None = None
        self.best_epoch_: int = 0
        self.best_val_loss_: float = float("inf")
        self.peak_gpu_memory_mb_: float = 0.0

    def get_config(self) -> dict[str, Any]:
        """Return a JSON-serializable hyperparameter dictionary."""
        return {
            "task_type": self.task_type,
            "hidden_dims": list(self.hidden_dims),
            "dropout": self.dropout,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "random_state": self.random_state,
            "device": str(self.device),
        }

    def _to_tensor(self, x: pd.DataFrame | np.ndarray) -> torch.Tensor:
        if isinstance(x, pd.DataFrame):
            arr = np.array(x.to_numpy(dtype=np.float32), copy=True)
        else:
            arr = np.array(x, dtype=np.float32, copy=True)
        return torch.from_numpy(arr)

    def fit(
        self,
        x_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        x_val: pd.DataFrame | np.ndarray | None = None,
        y_val: pd.Series | np.ndarray | None = None,
        *,
        checkpoint_path: str | Path | None = None,
        epoch_callback: Callable[[int, float], None] | None = None,
    ) -> "SupervisedTabularMLP":
        """Train the encoder and linear head with optional validation early stopping.

        Args:
            x_train: Preprocessed training features.
            y_train: Training target values.
            x_val: Optional preprocessed validation features for early stopping.
            y_val: Optional validation target values.
            checkpoint_path: Optional path to save best model weights.
            epoch_callback: Optional callback invoked after each validation epoch.

        Returns:
            Fitted ``SupervisedTabularMLP`` instance.
        """
        set_global_seed(self.random_state)
        reset_peak_gpu_memory()
        x_tr_t = self._to_tensor(x_train)
        y_tr_t = torch.from_numpy(np.asarray(y_train, dtype=np.float32))

        self.encoder_ = TabularMLPEncoder(
            in_features=x_tr_t.shape[1],
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(self.device)
        self.head_ = nn.Linear(self.encoder_.emb_dim, 1).to(self.device)

        params = list(self.encoder_.parameters()) + list(self.head_.parameters())
        optimizer = torch.optim.AdamW(
            params, lr=self.lr, weight_decay=self.weight_decay
        )
        criterion: nn.Module = (
            nn.MSELoss() if self.task_type == "regression" else nn.BCEWithLogitsLoss()
        )

        generator = torch.Generator().manual_seed(self.random_state)
        loader = DataLoader(
            TensorDataset(x_tr_t, y_tr_t),
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
            drop_last=len(x_tr_t) > self.batch_size,
        )

        has_val = x_val is not None and y_val is not None
        x_va_t = self._to_tensor(x_val).to(self.device) if has_val else None
        y_va_t = (
            torch.from_numpy(np.asarray(y_val, dtype=np.float32)).to(self.device)
            if has_val
            else None
        )

        best_state: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]] | None = (
            None
        )
        best_loss = float("inf")
        epochs_without_improve = 0

        for epoch in range(1, self.max_epochs + 1):
            self.encoder_.train()
            self.head_.train()
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                optimizer.zero_grad()
                logits = self.head_(self.encoder_(xb)).squeeze(-1)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

            if has_val and x_va_t is not None and y_va_t is not None:
                self.encoder_.eval()
                self.head_.eval()
                with torch.no_grad():
                    val_out = self.head_(self.encoder_(x_va_t)).squeeze(-1)
                    val_loss = float(criterion(val_out, y_va_t).item())
                if epoch_callback is not None:
                    epoch_callback(epoch, val_loss)
                if val_loss < best_loss - 1e-6:
                    best_loss = val_loss
                    self.best_epoch_ = epoch
                    self.best_val_loss_ = val_loss
                    best_state = (
                        deepcopy(self.encoder_.state_dict()),
                        deepcopy(self.head_.state_dict()),
                    )
                    epochs_without_improve = 0
                else:
                    epochs_without_improve += 1
                    if epochs_without_improve >= self.patience:
                        break
            else:
                self.best_epoch_ = epoch

        if best_state is not None:
            self.encoder_.load_state_dict(best_state[0])
            self.head_.load_state_dict(best_state[1])

        self.peak_gpu_memory_mb_ = get_peak_gpu_memory_mb()
        if checkpoint_path is not None:
            self.save_checkpoint(checkpoint_path)

        return self

    def save_checkpoint(self, path: str | Path) -> None:
        """Persist trained MLP encoder and head weights to disk."""
        assert self.encoder_ is not None and self.head_ is not None
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": self.get_config(),
                "encoder_state_dict": self.encoder_.state_dict(),
                "head_state_dict": self.head_.state_dict(),
                "best_epoch": self.best_epoch_,
                "best_val_loss": self.best_val_loss_,
            },
            dest,
        )

    def _forward_logits(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self.encoder_ is None or self.head_ is None:
            raise RuntimeError("Model must be fitted before prediction.")
        self.encoder_.eval()
        self.head_.eval()
        x_t = self._to_tensor(x).to(self.device)
        with torch.no_grad():
            return self.head_(self.encoder_(x_t)).squeeze(-1).cpu().numpy()

    def predict(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict continuous targets (regression) or binary labels (classification)."""
        raw = self._forward_logits(x)
        if self.task_type == "regression":
            return raw.astype(np.float64)
        probs = 1.0 / (1.0 + np.exp(-np.clip(raw, -50.0, 50.0)))
        return (probs >= 0.5).astype(int)

    def predict_proba(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict two-column class probabilities for binary classification."""
        if self.task_type != "classification":
            raise ValueError("predict_proba is only valid for classification tasks.")
        logits = self._forward_logits(x)
        pos_prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
        return np.column_stack([1.0 - pos_prob, pos_prob]).astype(np.float64)


def build_baseline_model(
    model_name: str,
    task_type: TaskType,
    random_state: int = 42,
    use_gpu: bool | None = None,
    overrides: dict[str, Any] | None = None,
) -> tuple[Any, ModelFamily, dict[str, Any]]:
    """Instantiate a documented baseline model and its preprocessing profile.

    Automatically accelerates XGBoost, CatBoost, and PyTorch MLP on CUDA GPUs
    (e.g., Google Colab T4) when ``use_gpu`` is ``True`` or auto-detected.

    Args:
        model_name: Identifier of the baseline model.
        task_type: ``"regression"`` or ``"classification"``.
        random_state: Fixed random seed for reproducibility.
        use_gpu: Whether to enable CUDA GPU acceleration. Defaults to
            auto-detection via ``torch.cuda.is_available()``.
        overrides: Optional hyperparameter override dictionary.

    Returns:
        Tuple of ``(estimator, model_family, config_dict)``.
    """
    gpu_enabled = is_cuda_available() if use_gpu is None else use_gpu
    xgb_device = "cuda" if gpu_enabled else "cpu"
    cb_task_type = "GPU" if gpu_enabled else "CPU"
    mlp_device = "cuda" if gpu_enabled else "cpu"
    extra = overrides or {}

    if task_type == "regression":
        if model_name == "ridge":
            params: dict[str, Any] = {
                "alpha": 1.0,
                "random_state": random_state,
                **extra,
            }
            return Ridge(**params), "linear", params
        if model_name == "random_forest":
            params = {
                "n_estimators": 200,
                "random_state": random_state,
                "n_jobs": -1,
                **extra,
            }
            return RandomForestRegressor(**params), "tree", params
        if model_name == "xgboost":
            from xgboost import XGBRegressor

            params = {
                "n_estimators": 300,
                "learning_rate": 0.05,
                "max_depth": 6,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "tree_method": "hist",
                "device": xgb_device,
                "random_state": random_state,
                "n_jobs": -1,
                **extra,
            }
            return XGBRegressor(**params), "tree", params
        if model_name == "catboost":
            params = {
                "iterations": 500,
                "learning_rate": 0.05,
                "depth": 6,
                "task_type": cb_task_type,
                "random_seed": random_state,
                "verbose": 0,
                **extra,
            }
            return CatBoostRegressor(**params), "tree", params
        if model_name == "mlp":
            mlp = SupervisedTabularMLP(
                task_type="regression",
                random_state=random_state,
                device=mlp_device,
                **extra,
            )
            return mlp, "scarf", mlp.get_config()

    elif task_type == "classification":
        if model_name == "logistic_regression":
            params = {
                "C": 1.0,
                "max_iter": 1000,
                "random_state": random_state,
                **extra,
            }
            return LogisticRegression(**params), "linear", params
        if model_name == "random_forest":
            params = {
                "n_estimators": 200,
                "random_state": random_state,
                "n_jobs": -1,
                **extra,
            }
            return RandomForestClassifier(**params), "tree", params
        if model_name == "xgboost":
            from xgboost import XGBClassifier

            params = {
                "n_estimators": 300,
                "learning_rate": 0.05,
                "max_depth": 6,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "eval_metric": "logloss",
                "tree_method": "hist",
                "device": xgb_device,
                "random_state": random_state,
                "n_jobs": -1,
                **extra,
            }
            return XGBClassifier(**params), "tree", params
        if model_name == "catboost":
            params = {
                "iterations": 500,
                "learning_rate": 0.05,
                "depth": 6,
                "task_type": cb_task_type,
                "random_seed": random_state,
                "verbose": 0,
                **extra,
            }
            return CatBoostClassifier(**params), "tree", params
        if model_name == "mlp":
            mlp = SupervisedTabularMLP(
                task_type="classification",
                random_state=random_state,
                device=mlp_device,
                **extra,
            )
            return mlp, "scarf", mlp.get_config()

    raise ValueError(f"Unsupported model {model_name!r} for task {task_type!r}.")
