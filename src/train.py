"""Unified training and validation-only benchmarking loop for Phase 4 baselines."""

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_loader import load_dataset_from_config, split_dataset
from src.evaluate import (
    evaluate_classification,
    evaluate_regression,
    select_optimal_threshold,
)
from src.models.baselines import (
    CLASSIFICATION_MODELS,
    REGRESSION_MODELS,
    SupervisedTabularMLP,
    build_baseline_model,
)
from src.preprocessing import (
    FeatureSet,
    build_preprocessing_pipeline,
    fit_transform_splits,
)
from src.utils import get_device_summary, is_cuda_available, save_json, set_global_seed


def _sync_if_cuda() -> None:
    """Synchronize CUDA streams before wall-clock timing measurements."""
    if is_cuda_available():
        import torch

        torch.cuda.synchronize()


def run_baseline_suite(
    config: dict[str, Any],
    project_root: str | Path = ".",
    *,
    feature_sets: tuple[FeatureSet, ...] = ("F0", "F1"),
    model_names: tuple[str, ...] | None = None,
    use_gpu: bool | None = None,
    save_outputs: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Train and evaluate all classical baselines on validation data only.

    The test split is intentionally never evaluated here and remains untouched
    until final evaluation. Automatically accelerates XGBoost, CatBoost, and
    PyTorch MLP on CUDA GPUs (e.g., Google Colab T4) when available.

    Args:
        config: Parsed dataset YAML configuration dictionary.
        project_root: Project root directory for resolving data and result paths.
        feature_sets: Feature configurations to benchmark (default ``("F0", "F1")``).
        model_names: Optional subset of baseline model names to execute.
        use_gpu: Whether to enable CUDA GPU acceleration (defaults to auto-detect).
        save_outputs: Whether to save metrics CSV, config JSON, and validation
            predictions Parquet under ``results/metrics/``.

    Returns:
        Tuple of ``(metrics_df, val_predictions_df, configs_dict)``.
    """
    root = Path(project_root)
    ds_cfg = config["dataset"]
    task_type = ds_cfg["task_type"]
    target = ds_cfg["target"]
    seed = int(config["split"]["random_state"])
    device_label = get_device_summary()

    set_global_seed(seed)
    df = load_dataset_from_config(config, project_root=root)
    train_df, val_df, test_df = split_dataset(df, target=target, **config["split"])

    x_train = train_df.drop(columns=[target])
    y_train = train_df[target].to_numpy()
    x_val = val_df.drop(columns=[target])
    y_val = val_df[target].to_numpy()
    x_test = test_df.drop(columns=[target])

    models_to_run = (
        model_names
        if model_names is not None
        else (REGRESSION_MODELS if task_type == "regression" else CLASSIFICATION_MODELS)
    )

    metrics_rows: list[dict[str, Any]] = []
    val_preds: dict[str, np.ndarray] = {"y_val": y_val}
    configs_payload: dict[str, Any] = {
        "dataset": ds_cfg["name"],
        "task_type": task_type,
        "compute_device": device_label,
        "split": config["split"],
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test_untouched": int(len(test_df)),
        "runs": {},
    }

    # Cache preprocessed splits by (feature_set, model_family) to stay DRY and fast.
    prep_cache: dict[tuple[FeatureSet, str], tuple[pd.DataFrame, pd.DataFrame]] = {}

    for fset in feature_sets:
        for model_name in models_to_run:
            set_global_seed(seed)
            model, family, model_cfg = build_baseline_model(
                model_name=model_name,
                task_type=task_type,
                random_state=seed,
                use_gpu=use_gpu,
            )

            cache_key = (fset, family)
            if cache_key not in prep_cache:
                pipe = build_preprocessing_pipeline(
                    task_type=task_type,
                    feature_set=fset,
                    model_family=family,
                    random_state=seed,
                )
                xt, xv, _ = fit_transform_splits(pipe, x_train, x_val, x_test)
                prep_cache[cache_key] = (xt, xv)
            xt, xv = prep_cache[cache_key]

            _sync_if_cuda()
            t0 = time.perf_counter()
            if isinstance(model, SupervisedTabularMLP):
                model.fit(xt, y_train, x_val=xv, y_val=y_val)
            else:
                model.fit(xt, y_train)
            _sync_if_cuda()
            train_time_s = time.perf_counter() - t0

            _sync_if_cuda()
            t1 = time.perf_counter()
            if task_type == "regression":
                val_output = np.asarray(model.predict(xv), dtype=np.float64)
            else:
                val_output = np.asarray(model.predict_proba(xv)[:, 1], dtype=np.float64)
            _sync_if_cuda()
            val_inf_time_s = time.perf_counter() - t1

            run_id = f"{model_name}__{fset}"
            val_preds[run_id] = val_output

            row: dict[str, Any] = {
                "model": model_name,
                "feature_set": fset,
                "model_family": family,
                "device": device_label,
                "n_features": int(xt.shape[1]),
                "train_time_s": float(train_time_s),
                "val_inference_time_s": float(val_inf_time_s),
            }

            if task_type == "regression":
                row.update(evaluate_regression(y_val, val_output))
            else:
                opt_thresh = select_optimal_threshold(y_val, val_output)
                row.update(
                    evaluate_classification(y_val, val_output, threshold=opt_thresh)
                )

            if isinstance(model, SupervisedTabularMLP):
                row["best_epoch"] = model.best_epoch_

            metrics_rows.append(row)
            configs_payload["runs"][run_id] = {
                "model": model_name,
                "feature_set": fset,
                "model_family": family,
                "n_features": int(xt.shape[1]),
                "hyperparameters": model_cfg,
                "metrics": {
                    k: v
                    for k, v in row.items()
                    if k not in {"model", "feature_set", "model_family"}
                },
            }

    metrics_df = pd.DataFrame(metrics_rows)
    sort_col = "rmse" if task_type == "regression" else "roc_auc"
    metrics_df = metrics_df.sort_values(
        by=["feature_set", sort_col],
        ascending=[True, task_type == "regression"],
    ).reset_index(drop=True)

    val_preds_df = pd.DataFrame(val_preds, index=val_df.index)

    if save_outputs:
        out_dir = root / "results" / "metrics"
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics_df.to_csv(
            out_dir / f"{task_type}_baselines_val_metrics.csv", index=False
        )
        val_preds_df.to_parquet(
            out_dir / f"{task_type}_baselines_val_predictions.parquet"
        )
        save_json(configs_payload, out_dir / f"{task_type}_baselines_configs.json")

    return metrics_df, val_preds_df, configs_payload
