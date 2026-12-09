"""TabM (ICLR 2025) parameter-efficient deep tabular ensemble wrapper.

Wraps the official ``tabm.TabM.make`` implementation from Gorishniy et al.
(ICLR 2025, ``yandex-research/tabm``) together with ``rtdl_num_embeddings``
piecewise-linear numerical embeddings (bins fit strictly on training data),
independent member-wise training loss, validation early stopping, and
checkpoint/history persistence.
"""

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from rtdl_num_embeddings import (
    PeriodicEmbeddings,
    PiecewiseLinearEmbeddings,
    compute_bins,
)
from tabm import TabM
from torch import nn
from torch.nn import functional
from torch.utils.data import DataLoader, TensorDataset

from src.utils import (
    get_device,
    get_peak_gpu_memory_mb,
    reset_peak_gpu_memory,
    save_json,
    set_global_seed,
    sync_if_cuda,
)

TaskType = Literal["regression", "classification"]
EmbeddingType = Literal["piecewise", "periodic", "none"]


def _to_float32_tensor(
    x: pd.DataFrame | np.ndarray, device: torch.device | str = "cpu"
) -> torch.Tensor:
    """Convert a DataFrame or ndarray to a writable float32 tensor."""
    arr = (
        x.to_numpy(dtype=np.float32, copy=True)
        if isinstance(x, pd.DataFrame)
        else np.array(x, dtype=np.float32, copy=True)
    )
    return torch.as_tensor(arr, dtype=torch.float32, device=device)


class TabMEstimator:
    """Scikit-learn-compatible wrapper around official ``tabm.TabM``.

    Trains ``k`` BatchEnsemble-style parameter-sharing submodels simultaneously
    using independent per-member losses, aggregates predictions by averaging
    outputs (regression) or probabilities (classification), and persists
    checkpoints and training histories.
    """

    def __init__(
        self,
        task_type: TaskType,
        *,
        arch_type: Literal["tabm", "tabm-mini", "tabm-packed"] = "tabm",
        k: int = 32,
        n_blocks: int = 2,
        d_block: int = 512,
        dropout: float = 0.1,
        embedding_type: EmbeddingType = "piecewise",
        n_bins: int = 48,
        d_embedding: int = 16,
        lr: float = 2e-3,
        weight_decay: float = 3e-4,
        batch_size: int = 256,
        eval_batch_size: int = 1024,
        max_epochs: int = 100,
        patience: int = 16,
        random_state: int = 42,
        device: str = "auto",
    ) -> None:
        """Initialize TabM hyperparameters and resolve compute device."""
        self.task_type = task_type
        self.arch_type = arch_type
        self.k = k
        self.n_blocks = n_blocks
        self.d_block = d_block
        self.dropout = dropout
        self.embedding_type = embedding_type
        self.n_bins = n_bins
        self.d_embedding = d_embedding
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.eval_batch_size = eval_batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.random_state = random_state
        self.device = get_device(device)

        self.model_: TabM | None = None
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0
        self.best_epoch_: int = 0
        self.best_val_loss_: float = float("inf")
        self.history_: list[dict[str, float]] = []
        self.context_prep_time_s_: float = 0.0
        self.peak_gpu_memory_mb_: float = 0.0

    def get_config(self) -> dict[str, Any]:
        """Return a JSON-serializable hyperparameter dictionary."""
        return {
            "task_type": self.task_type,
            "arch_type": self.arch_type,
            "k": self.k,
            "n_blocks": self.n_blocks,
            "d_block": self.d_block,
            "dropout": self.dropout,
            "embedding_type": self.embedding_type,
            "n_bins": self.n_bins,
            "d_embedding": self.d_embedding,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "random_state": self.random_state,
            "device": str(self.device),
        }

    def _build_num_embeddings(self, x_train_cpu: torch.Tensor) -> nn.Module | None:
        """Build numerical embeddings fit strictly on training data."""
        n_features = x_train_cpu.size(1)
        if self.embedding_type == "piecewise":
            bins = compute_bins(x_train_cpu, n_bins=self.n_bins)
            return PiecewiseLinearEmbeddings(
                bins,
                d_embedding=self.d_embedding,
                activation=False,
                version="B",
            )
        if self.embedding_type == "periodic":
            return PeriodicEmbeddings(
                n_features,
                d_embedding=self.d_embedding,
                activation=True,
                lite=False,
            )
        return None

    def _member_loss(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """Compute mean loss across all ``k`` ensemble members independently."""
        # y_pred: (B, k), y_true: (B,)
        target = y_true.unsqueeze(1).expand_as(y_pred)
        if self.task_type == "regression":
            return functional.mse_loss(y_pred, target)
        return functional.binary_cross_entropy_with_logits(y_pred, target)

    def _ensemble_val_loss(
        self, y_pred: torch.Tensor, y_true: torch.Tensor
    ) -> torch.Tensor:
        """Compute validation loss on the aggregated ensemble prediction."""
        if self.task_type == "regression":
            mean_pred = y_pred.mean(dim=1)
            return functional.mse_loss(mean_pred, y_true)
        probs = torch.sigmoid(y_pred).mean(dim=1).clamp(1e-6, 1.0 - 1e-6)
        return functional.binary_cross_entropy(probs, y_true)

    def fit(
        self,
        x_train: pd.DataFrame | np.ndarray,
        y_train: np.ndarray,
        *,
        x_val: pd.DataFrame | np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        checkpoint_path: str | Path | None = None,
        history_path: str | Path | None = None,
        epoch_callback: Callable[[int, float], None] | None = None,
    ) -> "TabMEstimator":
        """Fit official TabM with validation early stopping and checkpointing."""
        import time

        set_global_seed(self.random_state)
        reset_peak_gpu_memory()

        x_tr_cpu = _to_float32_tensor(x_train, device="cpu")
        y_tr_np = np.asarray(y_train, dtype=np.float32)

        if self.task_type == "regression":
            self.y_mean_ = float(y_tr_np.mean())
            self.y_std_ = float(y_tr_np.std()) or 1.0
            y_tr_scaled = (y_tr_np - self.y_mean_) / self.y_std_
        else:
            self.y_mean_ = 0.0
            self.y_std_ = 1.0
            y_tr_scaled = y_tr_np

        y_tr_cpu = torch.as_tensor(y_tr_scaled, dtype=torch.float32)

        # Time bin / embedding initialization on training data (context prep).
        sync_if_cuda()
        t_prep = time.perf_counter()
        num_embeddings = self._build_num_embeddings(x_tr_cpu)
        sync_if_cuda()
        self.context_prep_time_s_ = time.perf_counter() - t_prep

        self.model_ = TabM.make(
            n_num_features=x_tr_cpu.size(1),
            num_embeddings=num_embeddings,
            d_out=1,
            k=self.k,
            arch_type=self.arch_type,
            n_blocks=self.n_blocks,
            d_block=self.d_block,
            dropout=self.dropout,
        ).to(self.device)

        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        generator = torch.Generator().manual_seed(self.random_state)
        train_loader = DataLoader(
            TensorDataset(x_tr_cpu, y_tr_cpu),
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
        )

        has_val = x_val is not None and y_val is not None
        if has_val:
            x_va_t = _to_float32_tensor(x_val, device=self.device)
            y_va_np = np.asarray(y_val, dtype=np.float32)
            y_va_scaled = (
                (y_va_np - self.y_mean_) / self.y_std_
                if self.task_type == "regression"
                else y_va_np
            )
            y_va_t = torch.as_tensor(
                y_va_scaled, dtype=torch.float32, device=self.device
            )

        best_state: dict[str, torch.Tensor] | None = None
        best_val_loss = float("inf")
        best_epoch = 0
        epochs_no_improve = 0
        self.history_ = []

        for epoch in range(1, self.max_epochs + 1):
            self.model_.train()
            epoch_loss = 0.0
            n_seen = 0
            for bx, by in train_loader:
                bx = bx.to(self.device)
                by = by.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                preds = self.model_(bx).squeeze(-1)  # (B, k)
                loss = self._member_loss(preds, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += float(loss.item()) * bx.size(0)
                n_seen += int(bx.size(0))

            train_loss = epoch_loss / max(n_seen, 1)
            record: dict[str, float] = {"epoch": float(epoch), "train_loss": train_loss}

            if has_val:
                self.model_.eval()
                val_loss_sum = 0.0
                with torch.no_grad():
                    for start in range(0, x_va_t.size(0), self.eval_batch_size):
                        vx = x_va_t[start : start + self.eval_batch_size]
                        vy = y_va_t[start : start + self.eval_batch_size]
                        v_preds = self.model_(vx).squeeze(-1)
                        val_loss_sum += float(
                            self._ensemble_val_loss(v_preds, vy).item()
                        ) * vx.size(0)
                val_loss = val_loss_sum / max(x_va_t.size(0), 1)
                record["val_loss"] = val_loss
                if epoch_callback is not None:
                    epoch_callback(epoch, val_loss)

                if val_loss < best_val_loss - 1e-6:
                    best_val_loss = val_loss
                    best_epoch = epoch
                    best_state = deepcopy(self.model_.state_dict())
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve >= self.patience:
                        self.history_.append(record)
                        break
            else:
                best_epoch = epoch
                best_val_loss = train_loss

            self.history_.append(record)

        if best_state is not None:
            self.model_.load_state_dict(best_state)

        self.best_epoch_ = best_epoch
        self.best_val_loss_ = best_val_loss
        self.peak_gpu_memory_mb_ = get_peak_gpu_memory_mb()

        if checkpoint_path is not None:
            self.save_checkpoint(checkpoint_path)
        if history_path is not None:
            save_json(self.history_, history_path)

        return self

    def save_checkpoint(self, path: str | Path) -> None:
        """Persist trained TabM weights and metadata to disk."""
        assert self.model_ is not None
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": self.get_config(),
                "model_state_dict": self.model_.state_dict(),
                "y_mean": self.y_mean_,
                "y_std": self.y_std_,
                "best_epoch": self.best_epoch_,
                "best_val_loss": self.best_val_loss_,
            },
            dest,
        )

    @torch.no_grad()
    def _predict_members(self, x: pd.DataFrame | np.ndarray) -> torch.Tensor:
        """Return raw ``(N, k)`` predictions across all ensemble members."""
        if self.model_ is None:
            raise RuntimeError("TabMEstimator must be fitted before prediction.")
        self.model_.eval()
        x_t = _to_float32_tensor(x, device=self.device)
        outputs: list[torch.Tensor] = []
        for start in range(0, x_t.size(0), self.eval_batch_size):
            bx = x_t[start : start + self.eval_batch_size]
            outputs.append(self.model_(bx).squeeze(-1).cpu())
        return torch.cat(outputs, dim=0)

    def predict(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict continuous targets (regression) or binary labels (classification)."""
        member_out = self._predict_members(x)
        if self.task_type == "regression":
            mean_scaled = member_out.mean(dim=1).numpy()
            return (mean_scaled * self.y_std_ + self.y_mean_).astype(np.float64)
        probs = torch.sigmoid(member_out).mean(dim=1).numpy()
        return (probs >= 0.5).astype(int)

    def predict_proba(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict ensemble-averaged binary probabilities ``[P(y=0), P(y=1)]``."""
        if self.task_type != "classification":
            raise ValueError("predict_proba is only valid for classification tasks.")
        member_logits = self._predict_members(x)
        probs_pos = torch.sigmoid(member_logits).mean(dim=1).numpy()
        return np.column_stack([1.0 - probs_pos, probs_pos]).astype(np.float64)
