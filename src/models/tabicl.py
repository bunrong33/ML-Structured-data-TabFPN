"""TabICLv2 (2026) tabular foundation model wrapper.

Wraps the official ``tabicl.TabICLClassifier`` and ``tabicl.TabICLRegressor``
implementations from INRIA SODA (``soda-inria/tabicl``, v2 pretrained weights),
exposing a consistent Phase 5 interface with strict train-only context
construction, separate context-preparation and inference timing, and peak
GPU memory monitoring.
"""

import time
from typing import Any, Literal

import numpy as np
import pandas as pd
from tabicl import TabICLClassifier, TabICLRegressor

from src.utils import (
    get_device,
    get_peak_gpu_memory_mb,
    reset_peak_gpu_memory,
    sync_if_cuda,
)

TaskType = Literal["regression", "classification"]

DEFAULT_CLF_CHECKPOINT = "tabicl-classifier-v2-20260212.ckpt"
DEFAULT_REG_CHECKPOINT = "tabicl-regressor-v2-20260212.ckpt"


class TabICLv2Estimator:
    """Consistent wrapper around pretrained ``TabICLClassifier`` / ``TabICLRegressor``.

    Uses pretrained TabICLv2 weights without gradient-based retraining:
    - ``fit(x_train, y_train)`` builds the in-context learning (ICL) context
      exclusively from the training split and records ``context_prep_time_s_``.
    - ``predict`` / ``predict_proba`` runs forward-pass in-context inference
      and updates ``peak_gpu_memory_mb_``.
    """

    def __init__(
        self,
        task_type: TaskType,
        *,
        n_estimators: int = 8,
        outlier_threshold: float = 4.0,
        softmax_temperature: float = 0.9,
        batch_size: int | None = 8,
        kv_cache: bool | str = False,
        checkpoint_version: str | None = None,
        use_amp: bool | str = "auto",
        random_state: int = 42,
        device: str = "auto",
        verbose: bool = False,
    ) -> None:
        """Initialize TabICLv2 configuration and resolve compute device."""
        self.task_type = task_type
        self.n_estimators = n_estimators
        self.outlier_threshold = outlier_threshold
        self.softmax_temperature = softmax_temperature
        self.batch_size = batch_size
        self.kv_cache = kv_cache
        self.checkpoint_version = checkpoint_version or (
            DEFAULT_REG_CHECKPOINT
            if task_type == "regression"
            else DEFAULT_CLF_CHECKPOINT
        )
        self.use_amp = use_amp
        self.random_state = random_state
        self.device = get_device(device)
        self.verbose = verbose

        self.model_: TabICLClassifier | TabICLRegressor | None = None
        self.context_prep_time_s_: float = 0.0
        self.peak_gpu_memory_mb_: float = 0.0

    def get_config(self) -> dict[str, Any]:
        """Return a JSON-serializable hyperparameter dictionary."""
        cfg: dict[str, Any] = {
            "task_type": self.task_type,
            "n_estimators": self.n_estimators,
            "outlier_threshold": self.outlier_threshold,
            "batch_size": self.batch_size,
            "kv_cache": self.kv_cache,
            "checkpoint_version": self.checkpoint_version,
            "use_amp": self.use_amp,
            "random_state": self.random_state,
            "device": str(self.device),
        }
        if self.task_type == "classification":
            cfg["softmax_temperature"] = self.softmax_temperature
        return cfg

    def _build_estimator(self) -> TabICLClassifier | TabICLRegressor:
        """Instantiate the official TabICLv2 scikit-learn estimator."""
        common_kwargs: dict[str, Any] = {
            "n_estimators": self.n_estimators,
            "outlier_threshold": self.outlier_threshold,
            "batch_size": self.batch_size,
            "kv_cache": self.kv_cache,
            "checkpoint_version": self.checkpoint_version,
            "device": self.device,
            "use_amp": self.use_amp,
            "random_state": self.random_state,
            "verbose": self.verbose,
        }
        if self.task_type == "regression":
            return TabICLRegressor(**common_kwargs)
        return TabICLClassifier(
            softmax_temperature=self.softmax_temperature, **common_kwargs
        )

    def fit(
        self,
        x_train: pd.DataFrame | np.ndarray,
        y_train: np.ndarray,
    ) -> "TabICLv2Estimator":
        """Prepare the training-only in-context learning context (no retraining)."""
        reset_peak_gpu_memory()
        self.model_ = self._build_estimator()

        sync_if_cuda()
        t0 = time.perf_counter()
        self.model_.fit(x_train, y_train)
        sync_if_cuda()
        self.context_prep_time_s_ = time.perf_counter() - t0
        self.peak_gpu_memory_mb_ = max(
            self.peak_gpu_memory_mb_, get_peak_gpu_memory_mb()
        )
        return self

    def predict(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Run zero-shot in-context inference for regression or classification."""
        if self.model_ is None:
            raise RuntimeError("TabICLv2Estimator must be fitted before prediction.")
        sync_if_cuda()
        preds = np.asarray(self.model_.predict(x))
        sync_if_cuda()
        self.peak_gpu_memory_mb_ = max(
            self.peak_gpu_memory_mb_, get_peak_gpu_memory_mb()
        )
        if self.task_type == "regression":
            return preds.astype(np.float64)
        return preds.astype(int)

    def predict_proba(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Run zero-shot in-context probability inference for classification."""
        if self.task_type != "classification":
            raise ValueError("predict_proba is only valid for classification tasks.")
        if self.model_ is None:
            raise RuntimeError("TabICLv2Estimator must be fitted before prediction.")
        sync_if_cuda()
        probs = np.asarray(self.model_.predict_proba(x), dtype=np.float64)
        sync_if_cuda()
        self.peak_gpu_memory_mb_ = max(
            self.peak_gpu_memory_mb_, get_peak_gpu_memory_mb()
        )
        return probs
