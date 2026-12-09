"""TabR (ICLR 2024) retrieval-augmented tabular neural network.

Implements the official TabR architecture from Gorishniy et al. (ICLR 2024,
``yandex-research/tabular-dl-tabr``), combining ``rtdl_num_embeddings``
periodic numerical embeddings, learned negative squared-L2 nearest-neighbor
retrieval over the training candidate bank, key-difference value correction,
and residual MLP prediction blocks.
"""

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from rtdl_num_embeddings import PeriodicEmbeddings
from torch import nn
from torch.nn import functional

from src.utils import (
    get_device,
    get_peak_gpu_memory_mb,
    reset_peak_gpu_memory,
    save_json,
    set_global_seed,
    sync_if_cuda,
)

TaskType = Literal["regression", "classification"]


def _to_float32_tensor(
    x: pd.DataFrame | np.ndarray, device: torch.device
) -> torch.Tensor:
    """Convert a DataFrame or ndarray to a contiguous float32 tensor on device."""
    arr = (
        x.to_numpy(dtype=np.float32, copy=True)
        if isinstance(x, pd.DataFrame)
        else np.array(x, dtype=np.float32, copy=True)
    )
    return torch.as_tensor(arr, dtype=torch.float32, device=device)


class _TabRResidualBlock(nn.Module):
    """Pre-norm residual block used in TabR encoder and predictor stacks."""

    def __init__(
        self, d_main: int, d_multiplier: float = 2.0, dropout: float = 0.1
    ) -> None:
        """Initialize the TabR residual block."""
        super().__init__()
        d_hidden = int(d_main * d_multiplier)
        self.block = nn.Sequential(
            nn.LayerNorm(d_main),
            nn.Linear(d_main, d_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_main),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply residual transformation."""
        return x + self.block(x)


class TabRNetwork(nn.Module):
    """Core PyTorch TabR network (Encoder -> Retrieval/Context -> Predictor).

    Follows ``bin/tabr.py`` from ``yandex-research/tabular-dl-tabr``:
    - Periodic numerical embeddings (``rtdl_num_embeddings.PeriodicEmbeddings``)
    - Input projection to ``d_main`` + optional encoder residual blocks
    - Key projection ``K`` with negative squared L2 similarity
    - Top-``context_size`` neighbor retrieval strictly from training candidates
      (self-masked during training to prevent label leakage)
    - Value function ``V(k_i - k_j, y_j) = label_encoder(y_j) + T(k_i - k_j)``
    - Residual context injection + predictor residual blocks + output head
    """

    def __init__(
        self,
        n_features: int,
        task_type: TaskType,
        *,
        d_main: int = 256,
        d_multiplier: float = 2.0,
        encoder_n_blocks: int = 0,
        predictor_n_blocks: int = 1,
        context_size: int = 96,
        context_dropout: float = 0.1,
        dropout0: float = 0.1,
        use_periodic_embeddings: bool = True,
        d_embedding: int = 24,
        n_frequencies: int = 48,
        frequency_init_scale: float = 0.01,
    ) -> None:
        """Initialize the TabR modules."""
        super().__init__()
        self.task_type = task_type
        self.d_main = d_main
        self.context_size = context_size

        if use_periodic_embeddings:
            self.num_embeddings: nn.Module | None = PeriodicEmbeddings(
                n_features,
                d_embedding=d_embedding,
                n_frequencies=n_frequencies,
                frequency_init_scale=frequency_init_scale,
                activation=True,
                lite=False,
            )
            d_in = n_features * d_embedding
        else:
            self.num_embeddings = None
            d_in = n_features

        self.input_proj = nn.Linear(d_in, d_main)
        self.encoder_blocks = nn.ModuleList(
            [
                _TabRResidualBlock(d_main, d_multiplier, dropout0)
                for _ in range(encoder_n_blocks)
            ]
        )

        # Retrieval branch: Key projection K, context dropout, label encoder, value T.
        self.key_proj = nn.Linear(d_main, d_main)
        self.context_dropout = nn.Dropout(context_dropout)
        if task_type == "regression":
            self.label_encoder: nn.Module = nn.Linear(1, d_main, bias=False)
        else:
            self.label_encoder = nn.Embedding(2, d_main)

        self.value_net = nn.Sequential(
            nn.Linear(d_main, d_main, bias=False),
            nn.Dropout(dropout0),
            nn.ReLU(),
            nn.Linear(d_main, d_main, bias=False),
        )

        # Predictor branch.
        self.predictor_blocks = nn.ModuleList(
            [
                _TabRResidualBlock(d_main, d_multiplier, dropout0)
                for _ in range(predictor_n_blocks)
            ]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_main),
            nn.ReLU(),
            nn.Linear(d_main, 1),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map preprocessed features to ``(hidden_repr, retrieval_key)``."""
        if self.num_embeddings is not None:
            x = self.num_embeddings(x).flatten(1, 2)
        h = self.input_proj(x)
        for block in self.encoder_blocks:
            h = block(h)
        k = self.key_proj(h)
        return h, k

    def forward(
        self,
        x_query: torch.Tensor,
        candidate_keys: torch.Tensor,
        candidate_y: torch.Tensor,
        *,
        query_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute TabR predictions for query samples using training candidates.

        Args:
            x_query: Query feature batch of shape ``(B, F)``.
            candidate_keys: Precomputed key matrix of training candidates ``(N, D)``.
            candidate_y: Training candidate targets ``(N,)``.
            query_indices: Optional candidate indices of query rows during training;
                when provided, each query is masked from retrieving itself.

        Returns:
            Predictions of shape ``(B,)`` (standardized targets for regression or
            logits for binary classification).
        """
        h_q, k_q = self.encode(x_query)

        # Exact negative squared L2 distances: -||k_q - k_c||^2
        # Using cdist^2 is numerically stable and fast on GPU for N <= 20k.
        dists_sq = torch.cdist(k_q, candidate_keys, p=2.0).pow(2)
        similarities = -dists_sq

        if query_indices is not None:
            # Strictly mask self-retrieval to prevent trivial label leakage.
            row_ids = torch.arange(k_q.size(0), device=k_q.device)
            similarities[row_ids, query_indices] = -torch.inf

        m = min(
            self.context_size,
            candidate_keys.size(0) - (1 if query_indices is not None else 0),
        )
        top_sim, top_idx = torch.topk(similarities, k=m, dim=1)

        # Attention weights over top-m retrieved training neighbors.
        weights = functional.softmax(top_sim, dim=-1)
        weights = self.context_dropout(weights)

        # Gather neighbor keys and labels.
        nbr_keys = candidate_keys[top_idx]  # (B, m, D)
        nbr_y = candidate_y[top_idx]  # (B, m)

        if self.task_type == "regression":
            nbr_label_emb = self.label_encoder(nbr_y.unsqueeze(-1))
        else:
            nbr_label_emb = self.label_encoder(nbr_y.long())

        key_diff = k_q.unsqueeze(1) - nbr_keys  # (B, m, D)
        values = nbr_label_emb + self.value_net(key_diff)
        context = torch.einsum("bm,bmd->bd", weights, values)

        h = h_q + context
        for block in self.predictor_blocks:
            h = block(h)
        return self.head(h).squeeze(-1)


class TabREstimator:
    """Scikit-learn-compatible TabR estimator with early stopping & checkpointing.

    Maintains a strict training-only candidate bank during both training (with
    self-masking) and inference, tracks training/context/inference timing and
    peak GPU memory, and persists checkpoints and training histories.
    """

    def __init__(
        self,
        task_type: TaskType,
        *,
        d_main: int = 256,
        d_multiplier: float = 2.0,
        encoder_n_blocks: int = 0,
        predictor_n_blocks: int = 1,
        context_size: int = 96,
        context_dropout: float = 0.1,
        dropout0: float = 0.1,
        use_periodic_embeddings: bool = True,
        d_embedding: int = 24,
        n_frequencies: int = 48,
        frequency_init_scale: float = 0.01,
        lr: float = 3e-4,
        weight_decay: float = 1e-5,
        batch_size: int = 256,
        eval_batch_size: int = 512,
        max_epochs: int = 100,
        patience: int = 16,
        random_state: int = 42,
        device: str = "auto",
    ) -> None:
        """Initialize TabR hyperparameters and resolve compute device."""
        self.task_type = task_type
        self.d_main = d_main
        self.d_multiplier = d_multiplier
        self.encoder_n_blocks = encoder_n_blocks
        self.predictor_n_blocks = predictor_n_blocks
        self.context_size = context_size
        self.context_dropout = context_dropout
        self.dropout0 = dropout0
        self.use_periodic_embeddings = use_periodic_embeddings
        self.d_embedding = d_embedding
        self.n_frequencies = n_frequencies
        self.frequency_init_scale = frequency_init_scale
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.eval_batch_size = eval_batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.random_state = random_state
        self.device = get_device(device)

        self.model_: TabRNetwork | None = None
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0
        self.train_x_: torch.Tensor | None = None
        self.train_y_: torch.Tensor | None = None
        self.cached_candidate_keys_: torch.Tensor | None = None
        self.best_epoch_: int = 0
        self.best_val_loss_: float = float("inf")
        self.history_: list[dict[str, float]] = []
        self.context_prep_time_s_: float = 0.0
        self.peak_gpu_memory_mb_: float = 0.0

    def get_config(self) -> dict[str, Any]:
        """Return a JSON-serializable hyperparameter dictionary."""
        return {
            "task_type": self.task_type,
            "d_main": self.d_main,
            "d_multiplier": self.d_multiplier,
            "encoder_n_blocks": self.encoder_n_blocks,
            "predictor_n_blocks": self.predictor_n_blocks,
            "context_size": self.context_size,
            "context_dropout": self.context_dropout,
            "dropout0": self.dropout0,
            "use_periodic_embeddings": self.use_periodic_embeddings,
            "d_embedding": self.d_embedding,
            "n_frequencies": self.n_frequencies,
            "frequency_init_scale": self.frequency_init_scale,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "random_state": self.random_state,
            "device": str(self.device),
        }

    @torch.no_grad()
    def _encode_candidate_keys(self, x_cand: torch.Tensor) -> torch.Tensor:
        """Compute retrieval keys for all training candidates in eval batches."""
        assert self.model_ is not None
        was_training = self.model_.training
        self.model_.eval()
        keys_list: list[torch.Tensor] = []
        for start in range(0, x_cand.size(0), self.eval_batch_size):
            _, k = self.model_.encode(x_cand[start : start + self.eval_batch_size])
            keys_list.append(k)
        if was_training:
            self.model_.train()
        return torch.cat(keys_list, dim=0)

    def _compute_loss(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute task-appropriate loss."""
        if self.task_type == "regression":
            return functional.mse_loss(preds, targets)
        return functional.binary_cross_entropy_with_logits(preds, targets)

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
    ) -> "TabREstimator":
        """Fit TabR with training-only retrieval, early stopping, and checkpointing."""
        import time

        set_global_seed(self.random_state)
        reset_peak_gpu_memory()

        x_tr = _to_float32_tensor(x_train, self.device)
        y_tr_np = np.asarray(y_train, dtype=np.float32)

        if self.task_type == "regression":
            self.y_mean_ = float(y_tr_np.mean())
            self.y_std_ = float(y_tr_np.std()) or 1.0
            y_tr_scaled = (y_tr_np - self.y_mean_) / self.y_std_
        else:
            self.y_mean_ = 0.0
            self.y_std_ = 1.0
            y_tr_scaled = y_tr_np

        y_tr = torch.as_tensor(y_tr_scaled, dtype=torch.float32, device=self.device)
        self.train_x_ = x_tr
        self.train_y_ = y_tr

        has_val = x_val is not None and y_val is not None
        if has_val:
            x_va = _to_float32_tensor(x_val, self.device)
            y_va_np = np.asarray(y_val, dtype=np.float32)
            y_va_scaled = (
                (y_va_np - self.y_mean_) / self.y_std_
                if self.task_type == "regression"
                else y_va_np
            )
            y_va = torch.as_tensor(y_va_scaled, dtype=torch.float32, device=self.device)

        self.model_ = TabRNetwork(
            n_features=x_tr.size(1),
            task_type=self.task_type,
            d_main=self.d_main,
            d_multiplier=self.d_multiplier,
            encoder_n_blocks=self.encoder_n_blocks,
            predictor_n_blocks=self.predictor_n_blocks,
            context_size=self.context_size,
            context_dropout=self.context_dropout,
            dropout0=self.dropout0,
            use_periodic_embeddings=self.use_periodic_embeddings,
            d_embedding=self.d_embedding,
            n_frequencies=self.n_frequencies,
            frequency_init_scale=self.frequency_init_scale,
        ).to(self.device)

        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        n_train = x_tr.size(0)
        best_state: dict[str, torch.Tensor] | None = None
        best_val_loss = float("inf")
        best_epoch = 0
        epochs_no_improve = 0
        self.history_ = []

        generator = torch.Generator(device="cpu").manual_seed(self.random_state)

        for epoch in range(1, self.max_epochs + 1):
            self.model_.train()
            perm = torch.randperm(n_train, generator=generator, device="cpu").to(
                self.device
            )

            # Refresh candidate key bank at epoch start; batches update keys in-place.
            cand_keys = self._encode_candidate_keys(x_tr)

            epoch_loss = 0.0
            n_seen = 0
            for start in range(0, n_train, self.batch_size):
                idx = perm[start : start + self.batch_size]
                bx = x_tr[idx]
                by = y_tr[idx]

                optimizer.zero_grad(set_to_none=True)
                preds = self.model_(bx, cand_keys, y_tr, query_indices=idx)
                loss = self._compute_loss(preds, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=1.0)
                optimizer.step()

                # Refresh keys for updated minibatch rows without gradients.
                with torch.no_grad():
                    _, updated_k = self.model_.encode(bx)
                    cand_keys[idx] = updated_k.detach()

                epoch_loss += float(loss.item()) * idx.size(0)
                n_seen += int(idx.size(0))

            train_loss = epoch_loss / max(n_seen, 1)
            record: dict[str, float] = {"epoch": float(epoch), "train_loss": train_loss}

            if has_val:
                self.model_.eval()
                val_cand_keys = self._encode_candidate_keys(x_tr)
                val_loss_sum = 0.0
                with torch.no_grad():
                    for start in range(0, x_va.size(0), self.eval_batch_size):
                        vx = x_va[start : start + self.eval_batch_size]
                        vy = y_va[start : start + self.eval_batch_size]
                        v_preds = self.model_(
                            vx, val_cand_keys, y_tr, query_indices=None
                        )
                        val_loss_sum += float(
                            self._compute_loss(v_preds, vy).item()
                        ) * vx.size(0)
                val_loss = val_loss_sum / max(x_va.size(0), 1)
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

        # Precompute and time the final training candidate key bank for inference.
        sync_if_cuda()
        t_ctx = time.perf_counter()
        self.cached_candidate_keys_ = self._encode_candidate_keys(x_tr)
        sync_if_cuda()
        self.context_prep_time_s_ = time.perf_counter() - t_ctx
        self.peak_gpu_memory_mb_ = get_peak_gpu_memory_mb()

        if checkpoint_path is not None:
            self.save_checkpoint(checkpoint_path)
        if history_path is not None:
            save_json(self.history_, history_path)

        return self

    def save_checkpoint(self, path: str | Path) -> None:
        """Persist trained TabR weights and metadata to disk."""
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
    def _predict_raw(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Run batched inference strictly against the training candidate bank."""
        if (
            self.model_ is None
            or self.cached_candidate_keys_ is None
            or self.train_y_ is None
        ):
            raise RuntimeError("TabREstimator must be fitted before prediction.")
        self.model_.eval()
        x_t = _to_float32_tensor(x, self.device)
        outputs: list[np.ndarray] = []
        for start in range(0, x_t.size(0), self.eval_batch_size):
            bx = x_t[start : start + self.eval_batch_size]
            out = self.model_(
                bx, self.cached_candidate_keys_, self.train_y_, query_indices=None
            )
            outputs.append(out.cpu().numpy())
        return np.concatenate(outputs, axis=0)

    def predict(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict continuous targets (regression) or binary labels (classification)."""
        raw = self._predict_raw(x)
        if self.task_type == "regression":
            return (raw * self.y_std_ + self.y_mean_).astype(np.float64)
        probs = 1.0 / (1.0 + np.exp(-np.clip(raw, -50.0, 50.0)))
        return (probs >= 0.5).astype(int)

    def predict_proba(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict binary class probabilities ``[P(y=0), P(y=1)]``."""
        if self.task_type != "classification":
            raise ValueError("predict_proba is only valid for classification tasks.")
        logits = self._predict_raw(x)
        probs_pos = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
        return np.column_stack([1.0 - probs_pos, probs_pos]).astype(np.float64)
