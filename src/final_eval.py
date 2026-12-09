"""Phase 7 final frozen-configuration test-set evaluation module.

Evaluates all classical, modern deep learning, and foundation models ONCE on
the previously untouched test split using frozen hyperparameters (from
``configs/optimized/`` or documented defaults) and validation-selected
classification thresholds. Computes 95% bootstrap CIs and Holm-Bonferroni
corrected paired significance tests.
"""

import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, root_mean_squared_error

from src.data_loader import load_dataset_from_config, split_dataset
from src.evaluate import (
    evaluate_classification_full,
    evaluate_regression_full,
    select_optimal_threshold,
)
from src.hpo import (
    ALL_HPO_MODELS,
    MODEL_FAMILY_MAP,
    NEURAL_MODELS,
    _fit_and_eval_validation,
    _instantiate_model,
    _params_to_overrides,
    _seed_for_model,
)
from src.preprocessing import (
    FeatureSet,
    build_preprocessing_pipeline,
    fit_transform_splits,
)
from src.robustness import load_frozen_params
from src.stats import bootstrap_metric_ci, paired_significance_table
from src.utils import get_device_summary, save_json, sync_if_cuda

TaskType = Literal["regression", "classification"]


def run_final_test_evaluation(
    config: dict[str, Any],
    *,
    project_root: str | Path = ".",
    models: tuple[str, ...] | None = None,
    feature_set: FeatureSet = "F0",
    use_optimized: bool = True,
    n_bootstrap: int = 1000,
    use_gpu: bool | None = None,
    fixed_overrides_by_model: dict[str, dict[str, Any]] | None = None,
    save_outputs: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run final frozen-config evaluation on the untouched test split.

    Protocol guarantees:
    - Preprocessing pipelines are fit exclusively on ``train``.
    - Early stopping and classification threshold selection use ``val`` only.
    - ``test`` is evaluated strictly once per frozen model configuration.

    Returns:
        Tuple of ``(test_metrics_df, test_predictions_df, significance_df)``.
    """
    root = Path(project_root)
    ds_cfg = config["dataset"]
    task_type: TaskType = ds_cfg["task_type"]
    target = ds_cfg["target"]
    seed = int(config["split"]["random_state"])
    target_models = models if models is not None else ALL_HPO_MODELS[task_type]

    df = load_dataset_from_config(config, project_root=root)
    train_df, val_df, test_df = split_dataset(df, target=target, **config["split"])

    x_train, y_train = train_df.drop(columns=[target]), train_df[target].to_numpy()
    x_val, y_val = val_df.drop(columns=[target]), val_df[target].to_numpy()
    x_test, y_test = test_df.drop(columns=[target]), test_df[target].to_numpy()

    primary_fn = (
        (lambda yt, yp: float(root_mean_squared_error(yt, yp)))
        if task_type == "regression"
        else (lambda yt, yp: float(roc_auc_score(yt, yp)))
    )

    prep_cache: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
    metrics_rows: list[dict[str, Any]] = []
    test_preds: dict[str, np.ndarray] = {"y_test": y_test}
    preds_for_stats: dict[str, np.ndarray] = {}
    configs_payload: dict[str, Any] = {
        "dataset": ds_cfg["name"],
        "task_type": task_type,
        "feature_set": feature_set,
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
        "runs": {},
    }

    for model_name in target_models:
        family = MODEL_FAMILY_MAP[model_name]
        if family not in prep_cache:
            pipe = build_preprocessing_pipeline(
                task_type,
                feature_set=feature_set,
                model_family=family,
                random_state=seed,
            )
            prep_cache[family] = fit_transform_splits(pipe, x_train, x_val, x_test)
        xt, xv, xte = prep_cache[family]

        raw_params, cfg_source = (
            load_frozen_params(task_type, model_name, root)
            if use_optimized
            else ({}, "default")
        )
        overrides = _params_to_overrides(
            model_name, raw_params, (fixed_overrides_by_model or {}).get(model_name)
        )

        _seed_for_model(model_name, seed)
        model = _instantiate_model(
            model_name,
            task_type,
            random_state=seed,
            overrides=overrides,
            use_gpu=use_gpu,
        )

        # Fit on train (with val for early stopping) and select frozen threshold on val.
        val_metrics, val_out, fit_s, _, peak_mb = _fit_and_eval_validation(
            model, model_name, task_type, xt, y_train, xv, y_val
        )
        frozen_thresh = (
            select_optimal_threshold(y_val, val_out)
            if task_type == "classification"
            else None
        )

        # Final single-pass inference on the untouched test split.
        is_neural = model_name in NEURAL_MODELS
        if is_neural:
            sync_if_cuda()
        t0 = time.perf_counter()
        if task_type == "regression":
            test_out = np.asarray(model.predict(xte), dtype=np.float64)
            test_m = evaluate_regression_full(y_test, test_out)
        else:
            assert frozen_thresh is not None
            test_out = np.asarray(model.predict_proba(xte)[:, 1], dtype=np.float64)
            test_m = evaluate_classification_full(
                y_test, test_out, threshold=frozen_thresh
            )
        if is_neural:
            sync_if_cuda()
        test_inf_s = time.perf_counter() - t0

        ci = bootstrap_metric_ci(
            y_test,
            test_out,
            primary_fn,
            n_resamples=n_bootstrap,
            random_state=seed,
        )

        test_preds[model_name] = test_out
        preds_for_stats[model_name] = test_out

        row: dict[str, Any] = {
            "model": model_name,
            "config_source": cfg_source,
            "feature_set": feature_set,
            "model_family": family,
            "device": get_device_summary() if is_neural else "cpu",
            "fit_time_s": float(fit_s),
            "test_inference_time_s": float(test_inf_s),
            "peak_gpu_memory_mb": float(peak_mb),
            **test_m,
            "ci95_low": ci["ci_low"],
            "ci95_high": ci["ci_high"],
            "boot_std": ci["boot_std"],
        }
        metrics_rows.append(row)
        configs_payload["runs"][model_name] = {
            "config_source": cfg_source,
            "params": raw_params,
            "val_metrics": val_metrics,
            "test_metrics": test_m,
        }

    sort_col = "rmse" if task_type == "regression" else "roc_auc"
    metrics_df = (
        pd.DataFrame(metrics_rows)
        .sort_values(by=sort_col, ascending=(task_type == "regression"))
        .reset_index(drop=True)
    )
    preds_df = pd.DataFrame(test_preds, index=test_df.index)
    sig_df = (
        paired_significance_table(
            y_test,
            preds_for_stats,
            task_type,
            n_resamples=n_bootstrap,
            random_state=seed,
        )
        if len(preds_for_stats) >= 2
        else pd.DataFrame()
    )

    if save_outputs:
        out_dir = root / "results" / "final"
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics_df.to_csv(out_dir / f"{task_type}_test_metrics.csv", index=False)
        preds_df.to_parquet(out_dir / f"{task_type}_test_predictions.parquet")
        if not sig_df.empty:
            sig_df.to_csv(out_dir / f"{task_type}_statistical_tests.csv", index=False)
        save_json(configs_payload, out_dir / f"{task_type}_final_configs.json")

    return metrics_df, preds_df, sig_df
