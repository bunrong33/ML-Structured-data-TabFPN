"""Unified Phase 5 benchmarking loop for TabR, TabM, and TabICLv2.

Reuses the exact Phase 1-4 data splits, model-specific preprocessing pipelines,
and validation-only evaluation metrics. Persists checkpoints, training
histories, validation predictions, run configs, and computational efficiency
metrics (training, context preparation, inference time, and peak GPU memory).
"""

import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.data_loader import load_dataset_from_config, split_dataset
from src.evaluate import (
    evaluate_classification,
    evaluate_regression,
    select_optimal_threshold,
)
from src.models.tabicl import TabICLv2Estimator
from src.models.tabm import TabMEstimator
from src.models.tabr import TabREstimator
from src.preprocessing import (
    FeatureSet,
    ModelFamily,
    build_preprocessing_pipeline,
    fit_transform_splits,
)
from src.utils import (
    get_device_summary,
    save_json,
    set_global_seed,
    sync_if_cuda,
)

ModernModelName = Literal["tabr", "tabm", "tabicl"]

MODERN_MODELS: tuple[ModernModelName, ...] = ("tabr", "tabm", "tabicl")

MODEL_PREPROCESSING_FAMILY: dict[ModernModelName, ModelFamily] = {
    "tabr": "neural_quantile",
    "tabm": "neural_quantile",
    "tabicl": "tabicl",
}


def build_modern_model(
    model_name: ModernModelName,
    task_type: Literal["regression", "classification"],
    *,
    random_state: int = 42,
    device: str = "auto",
    overrides: dict[str, Any] | None = None,
) -> tuple[TabREstimator | TabMEstimator | TabICLv2Estimator, ModelFamily]:
    """Instantiate a Phase 5 model with recommended default hyperparameters.

    Args:
        model_name: One of ``"tabr"``, ``"tabm"``, or ``"tabicl"``.
        task_type: ``"regression"`` or ``"classification"``.
        random_state: Random seed for reproducibility.
        device: PyTorch device string or ``"auto"``.
        overrides: Optional keyword overrides for model hyperparameters.

    Returns:
        Tuple of ``(estimator, preprocessing_model_family)``.
    """
    kwargs: dict[str, Any] = {
        "task_type": task_type,
        "random_state": random_state,
        "device": device,
    }
    if overrides:
        kwargs.update(overrides)

    if model_name == "tabr":
        return TabREstimator(**kwargs), MODEL_PREPROCESSING_FAMILY["tabr"]
    if model_name == "tabm":
        return TabMEstimator(**kwargs), MODEL_PREPROCESSING_FAMILY["tabm"]
    if model_name == "tabicl":
        return TabICLv2Estimator(**kwargs), MODEL_PREPROCESSING_FAMILY["tabicl"]
    raise ValueError(f"Unsupported Phase 5 model: {model_name!r}")


def run_modern_suite(
    config: dict[str, Any],
    project_root: str | Path = ".",
    *,
    feature_sets: tuple[FeatureSet, ...] = ("F0", "F1"),
    model_names: tuple[ModernModelName, ...] = MODERN_MODELS,
    model_overrides: dict[str, dict[str, Any]] | None = None,
    device: str = "auto",
    save_outputs: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run TabR, TabM, and TabICLv2 benchmarks on validation data only.

    The test split is never evaluated and remains strictly untouched.

    Args:
        config: Parsed dataset YAML configuration dictionary.
        project_root: Project root directory for resolving data and outputs.
        feature_sets: Feature configurations to benchmark (default ``("F0", "F1")``).
        model_names: Subset of Phase 5 models to run.
        model_overrides: Optional per-model hyperparameter override dicts.
        device: PyTorch device string or ``"auto"``.
        save_outputs: Whether to persist metrics CSV, validation predictions
            Parquet, run configs JSON, checkpoints, and training histories.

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

    ckpt_dir = root / "results" / "checkpoints" / task_type
    hist_dir = root / "results" / "histories" / task_type
    if save_outputs:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        hist_dir.mkdir(parents=True, exist_ok=True)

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

    prep_cache: dict[
        tuple[FeatureSet, ModelFamily], tuple[pd.DataFrame, pd.DataFrame]
    ] = {}

    for fset in feature_sets:
        for model_name in model_names:
            set_global_seed(seed)
            overrides = (model_overrides or {}).get(model_name)
            model, family = build_modern_model(
                model_name=model_name,
                task_type=task_type,
                random_state=seed,
                device=device,
                overrides=overrides,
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

            run_id = f"{model_name}__{fset}"
            ckpt_path = ckpt_dir / f"{run_id}.pt" if save_outputs else None
            hist_path = hist_dir / f"{run_id}_history.json" if save_outputs else None

            if isinstance(model, TabICLv2Estimator):
                # Pretrained foundation model: zero retraining, only ICL context prep.
                model.fit(xt, y_train)
                train_time_s = 0.0
                context_prep_time_s = model.context_prep_time_s_
            else:
                sync_if_cuda()
                t0 = time.perf_counter()
                model.fit(
                    xt,
                    y_train,
                    x_val=xv,
                    y_val=y_val,
                    checkpoint_path=ckpt_path,
                    history_path=hist_path,
                )
                sync_if_cuda()
                total_fit_s = time.perf_counter() - t0
                context_prep_time_s = model.context_prep_time_s_
                train_time_s = max(total_fit_s - context_prep_time_s, 0.0)

            sync_if_cuda()
            t1 = time.perf_counter()
            if task_type == "regression":
                val_output = np.asarray(model.predict(xv), dtype=np.float64)
            else:
                val_output = np.asarray(model.predict_proba(xv)[:, 1], dtype=np.float64)
            sync_if_cuda()
            val_inf_time_s = time.perf_counter() - t1

            val_preds[run_id] = val_output

            row: dict[str, Any] = {
                "model": model_name,
                "feature_set": fset,
                "model_family": family,
                "device": device_label,
                "n_features": int(xt.shape[1]),
                "train_time_s": float(train_time_s),
                "context_prep_time_s": float(context_prep_time_s),
                "val_inference_time_s": float(val_inf_time_s),
                "peak_gpu_memory_mb": float(model.peak_gpu_memory_mb_),
            }

            if task_type == "regression":
                row.update(evaluate_regression(y_val, val_output))
            else:
                opt_thresh = select_optimal_threshold(y_val, val_output)
                row.update(
                    evaluate_classification(y_val, val_output, threshold=opt_thresh)
                )

            if isinstance(model, (TabREstimator, TabMEstimator)):
                row["best_epoch"] = int(model.best_epoch_)

            metrics_rows.append(row)
            configs_payload["runs"][run_id] = {
                "model": model_name,
                "feature_set": fset,
                "model_family": family,
                "n_features": int(xt.shape[1]),
                "hyperparameters": model.get_config(),
                "checkpoint_path": str(ckpt_path)
                if ckpt_path and not isinstance(model, TabICLv2Estimator)
                else None,
                "history_path": str(hist_path)
                if hist_path and not isinstance(model, TabICLv2Estimator)
                else None,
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
        metrics_df.to_csv(out_dir / f"{task_type}_modern_val_metrics.csv", index=False)
        val_preds_df.to_parquet(out_dir / f"{task_type}_modern_val_predictions.parquet")
        save_json(configs_payload, out_dir / f"{task_type}_modern_configs.json")

    return metrics_df, val_preds_df, configs_payload


def load_combined_val_metrics(
    task_type: Literal["regression", "classification"],
    project_root: str | Path = ".",
) -> pd.DataFrame:
    """Combine Phase 4 classical baselines and Phase 5 modern validation metrics.

    Args:
        task_type: ``"regression"`` or ``"classification"``.
        project_root: Project root directory containing ``results/metrics/``.

    Returns:
        Sorted DataFrame comparing all available classical and modern models.
    """
    metrics_dir = Path(project_root) / "results" / "metrics"
    frames: list[pd.DataFrame] = []

    base_path = metrics_dir / f"{task_type}_baselines_val_metrics.csv"
    if base_path.exists():
        df_base = pd.read_csv(base_path)
        df_base["phase"] = "Phase 4 (Classical)"
        frames.append(df_base)

    mod_path = metrics_dir / f"{task_type}_modern_val_metrics.csv"
    if mod_path.exists():
        df_mod = pd.read_csv(mod_path)
        df_mod["phase"] = "Phase 5 (Modern DL / FM)"
        frames.append(df_mod)

    if not frames:
        raise FileNotFoundError(f"No metrics CSV files found in {metrics_dir}.")

    combined = pd.concat(frames, ignore_index=True)
    sort_col = "rmse" if task_type == "regression" else "roc_auc"
    return combined.sort_values(
        by=["feature_set", sort_col],
        ascending=[True, task_type == "regression"],
    ).reset_index(drop=True)
