"""Phase 6 Optuna hyperparameter optimization and multi-seed stability module.

Provides a unified, leakage-free HPO framework covering all Phase 4 classical
models (Ridge / Logistic Regression, Random Forest, XGBoost, CatBoost, MLP)
and Phase 5 modern tabular architectures (TabR, TabM, TabICLv2).

Key guarantees:
- Uses validation data exclusively; the test split is never accessed.
- Uses Optuna ``TPESampler`` with fixed seeds and ``MedianPruner`` for
  iterative neural models.
- Persists studies to SQLite (``results/hpo/optuna_studies.db``) so
  interrupted runs resume automatically without repeating completed trials.
- Exports optimal configurations to YAML (``configs/optimized/``), trial
  histories to CSV, hyperparameter importances to JSON, and neural checkpoints.
"""

import random
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import optuna
import pandas as pd
import yaml
from optuna.importance import get_param_importances
from optuna.pruners import MedianPruner, NopPruner
from optuna.samplers import TPESampler
from optuna.trial import TrialState

from src.data_loader import load_dataset_from_config, split_dataset
from src.evaluate import (
    evaluate_classification,
    evaluate_regression,
    select_optimal_threshold,
)
from src.preprocessing import (
    FeatureSet,
    ModelFamily,
    build_preprocessing_pipeline,
    fit_transform_splits,
)
from src.utils import (
    get_device_summary,
    get_peak_gpu_memory_mb,
    is_cuda_available,
    reset_peak_gpu_memory,
    save_json,
    set_global_seed,
    sync_if_cuda,
)

TaskType = Literal["regression", "classification"]

CLASSICAL_CPU_MODELS: dict[TaskType, tuple[str, ...]] = {
    "regression": ("ridge", "random_forest", "xgboost", "catboost"),
    "classification": ("logistic_regression", "random_forest", "xgboost", "catboost"),
}

GPU_RECOMMENDED_MODELS: tuple[str, ...] = ("mlp", "tabr", "tabm", "tabicl")

ALL_HPO_MODELS: dict[TaskType, tuple[str, ...]] = {
    "regression": (
        "ridge",
        "random_forest",
        "xgboost",
        "catboost",
        "mlp",
        "tabr",
        "tabm",
        "tabicl",
    ),
    "classification": (
        "logistic_regression",
        "random_forest",
        "xgboost",
        "catboost",
        "mlp",
        "tabr",
        "tabm",
        "tabicl",
    ),
}

DEFAULT_TRIAL_BUDGETS: dict[str, int] = {
    "ridge": 20,
    "logistic_regression": 20,
    "random_forest": 20,
    "xgboost": 20,
    "catboost": 20,
    "mlp": 20,
    "tabr": 20,
    "tabm": 20,
    # Pretrained foundation model: only lightweight inference-time config tuning.
    "tabicl": 8,
}

MODEL_FAMILY_MAP: dict[str, ModelFamily] = {
    "ridge": "linear",
    "logistic_regression": "linear",
    "random_forest": "tree",
    "xgboost": "tree",
    "catboost": "tree",
    "mlp": "scarf",
    "tabr": "neural_quantile",
    "tabm": "neural_quantile",
    "tabicl": "tabicl",
}

NEURAL_MODELS: frozenset[str] = frozenset({"mlp", "tabr", "tabm", "tabicl"})


def _seed_for_model(model_name: str, seed: int) -> None:
    """Seed RNGs without importing PyTorch for classical CPU models."""
    if model_name in NEURAL_MODELS:
        set_global_seed(seed)
    else:
        random.seed(seed)
        np.random.seed(seed)


def suggest_hyperparameters(
    trial: optuna.Trial,
    model_name: str,
    task_type: TaskType,
) -> dict[str, Any]:
    """Sample architecture-specific hyperparameters grounded in official papers.

    Args:
        trial: Active Optuna trial.
        model_name: Model identifier.
        task_type: ``"regression"`` or ``"classification"``.

    Returns:
        Dictionary of sampled hyperparameters ready to pass as overrides.
    """
    if model_name == "ridge":
        return {"alpha": trial.suggest_float("alpha", 1e-4, 1e3, log=True)}

    if model_name == "logistic_regression":
        return {"C": trial.suggest_float("C", 1e-4, 1e2, log=True)}

    if model_name == "random_forest":
        return {
            "n_estimators": trial.suggest_categorical("n_estimators", [200, 300, 500]),
            "max_depth": trial.suggest_categorical("max_depth", [None, 8, 12, 16, 24]),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
            "max_features": trial.suggest_categorical(
                "max_features", ["sqrt", 0.5, 0.8]
            ),
        }

    if model_name == "xgboost":
        return {
            "n_estimators": 1500,
            "early_stopping_rounds": 50,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_float(
                "min_child_weight", 0.1, 20.0, log=True
            ),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-6, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }

    if model_name == "catboost":
        return {
            "iterations": 1500,
            "early_stopping_rounds": 50,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "depth": trial.suggest_int("depth", 4, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.5, 2.0),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
        }

    if model_name == "mlp":
        n_layers = trial.suggest_int("n_layers", 2, 4)
        hidden_dim = trial.suggest_categorical("hidden_dim", [128, 256, 512])
        return {
            "hidden_dims": tuple([hidden_dim] * n_layers),
            "dropout": trial.suggest_float("dropout", 0.0, 0.4),
            "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512]),
        }

    if model_name == "tabr":
        return {
            "d_main": trial.suggest_categorical("d_main", [128, 256, 384]),
            "context_size": trial.suggest_categorical(
                "context_size", [32, 64, 96, 128]
            ),
            "context_dropout": trial.suggest_float("context_dropout", 0.0, 0.4),
            "dropout0": trial.suggest_float("dropout0", 0.0, 0.4),
            "encoder_n_blocks": trial.suggest_int("encoder_n_blocks", 0, 1),
            "predictor_n_blocks": trial.suggest_int("predictor_n_blocks", 1, 2),
            "lr": trial.suggest_float("lr", 1e-4, 2e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            "frequency_init_scale": trial.suggest_float(
                "frequency_init_scale", 1e-2, 1.0, log=True
            ),
        }

    if model_name == "tabm":
        return {
            "arch_type": trial.suggest_categorical("arch_type", ["tabm", "tabm-mini"]),
            "k": trial.suggest_categorical("k", [16, 32]),
            "n_blocks": trial.suggest_int("n_blocks", 2, 3),
            "d_block": trial.suggest_categorical("d_block", [256, 512]),
            "dropout": trial.suggest_float("dropout", 0.0, 0.4),
            "d_embedding": trial.suggest_categorical("d_embedding", [8, 16, 24]),
            "n_bins": trial.suggest_categorical("n_bins", [24, 48, 64]),
            "lr": trial.suggest_float("lr", 3e-4, 5e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
        }

    if model_name == "tabicl":
        params: dict[str, Any] = {
            "n_estimators": trial.suggest_categorical("n_estimators", [4, 8, 16]),
            "outlier_threshold": trial.suggest_categorical(
                "outlier_threshold", [3.0, 4.0, 5.0]
            ),
        }
        if task_type == "classification":
            params["softmax_temperature"] = trial.suggest_categorical(
                "softmax_temperature", [0.7, 0.9, 1.0]
            )
        return params

    raise ValueError(f"Unsupported HPO model: {model_name!r}")


def _params_to_overrides(
    model_name: str,
    raw_params: dict[str, Any],
    fixed_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert Optuna's flat ``best_params`` dict into estimator kwargs."""
    overrides = dict(raw_params)
    if model_name == "mlp" and "n_layers" in overrides and "hidden_dim" in overrides:
        n_layers = int(overrides.pop("n_layers"))
        hidden_dim = int(overrides.pop("hidden_dim"))
        overrides["hidden_dims"] = tuple([hidden_dim] * n_layers)
    if model_name == "xgboost":
        overrides.setdefault("n_estimators", 1500)
        overrides.setdefault("early_stopping_rounds", 50)
    if model_name == "catboost":
        overrides.setdefault("iterations", 1500)
        overrides.setdefault("early_stopping_rounds", 50)
    if fixed_overrides:
        overrides.update(fixed_overrides)
    return overrides


def _instantiate_model(
    model_name: str,
    task_type: TaskType,
    *,
    random_state: int,
    overrides: dict[str, Any] | None = None,
    use_gpu: bool | None = None,
) -> Any:
    """Instantiate any classical or modern model with optional overrides."""
    extra = overrides or {}
    if model_name in {"tabr", "tabm", "tabicl"}:
        from src.train_modern import build_modern_model

        device = (
            "cuda" if (is_cuda_available() if use_gpu is None else use_gpu) else "cpu"
        )
        model, _ = build_modern_model(
            model_name=model_name,  # type: ignore[arg-type]
            task_type=task_type,
            random_state=random_state,
            device=device,
            overrides=extra,
        )
        return model

    if model_name == "mlp":
        from src.models.baselines import build_baseline_model

        model, _, _ = build_baseline_model(
            model_name="mlp",
            task_type=task_type,
            random_state=random_state,
            use_gpu=use_gpu,
            overrides=extra,
        )
        return model

    # Classical CPU/GBDT models instantiated lazily to avoid importing PyTorch
    # alongside XGBoost's OpenMP runtime on macOS ARM64.
    gpu_enabled = bool(use_gpu) if use_gpu is not None else False
    if model_name == "ridge":
        from sklearn.linear_model import Ridge

        return Ridge(**{"alpha": 1.0, "random_state": random_state, **extra})
    if model_name == "logistic_regression":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(
            **{"C": 1.0, "max_iter": 1000, "random_state": random_state, **extra}
        )
    if model_name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

        rf_cls = (
            RandomForestRegressor
            if task_type == "regression"
            else RandomForestClassifier
        )
        return rf_cls(
            **{"n_estimators": 200, "random_state": random_state, "n_jobs": -1, **extra}
        )
    if model_name == "xgboost":
        from xgboost import XGBClassifier, XGBRegressor

        xgb_params: dict[str, Any] = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "device": "cuda" if gpu_enabled else "cpu",
            "random_state": random_state,
            "n_jobs": -1,
            **extra,
        }
        if task_type == "classification":
            xgb_params.setdefault("eval_metric", "logloss")
            return XGBClassifier(**xgb_params)
        return XGBRegressor(**xgb_params)
    if model_name == "catboost":
        from catboost import CatBoostClassifier, CatBoostRegressor

        cb_params: dict[str, Any] = {
            "iterations": 500,
            "learning_rate": 0.05,
            "depth": 6,
            "task_type": "GPU" if gpu_enabled else "CPU",
            "random_seed": random_state,
            "verbose": 0,
            **extra,
        }
        cb_cls = CatBoostRegressor if task_type == "regression" else CatBoostClassifier
        return cb_cls(**cb_params)
    raise ValueError(f"Unsupported HPO model: {model_name!r}")


def _fit_and_eval_validation(
    model: Any,
    model_name: str,
    task_type: TaskType,
    xt: pd.DataFrame,
    y_train: np.ndarray,
    xv: pd.DataFrame,
    y_val: np.ndarray,
    *,
    checkpoint_path: str | Path | None = None,
    trial: optuna.Trial | None = None,
) -> tuple[dict[str, float], np.ndarray, float, float, float]:
    """Fit a single model strictly on train and evaluate strictly on validation."""
    is_neural = model_name in NEURAL_MODELS
    if is_neural:
        reset_peak_gpu_memory()

    def _pruning_callback(epoch: int, val_loss: float) -> None:
        if trial is not None:
            trial.report(val_loss, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

    if is_neural:
        sync_if_cuda()
    t0 = time.perf_counter()
    if model_name in {"tabr", "tabm", "mlp"}:
        model.fit(
            xt,
            y_train,
            x_val=xv,
            y_val=y_val,
            checkpoint_path=checkpoint_path,
            epoch_callback=_pruning_callback if trial is not None else None,
        )
    elif model_name == "tabicl":
        model.fit(xt, y_train)
    elif model_name == "xgboost" and getattr(model, "early_stopping_rounds", None):
        model.fit(xt, y_train, eval_set=[(xv, y_val)], verbose=False)
    elif model_name == "catboost" and model.get_params().get("early_stopping_rounds"):
        model.fit(xt, y_train, eval_set=(xv, y_val), verbose=False)
    else:
        model.fit(xt, y_train)
    if is_neural:
        sync_if_cuda()
    fit_time_s = time.perf_counter() - t0

    if is_neural:
        sync_if_cuda()
    t1 = time.perf_counter()
    if task_type == "regression":
        val_output = np.asarray(model.predict(xv), dtype=np.float64)
        metrics = evaluate_regression(y_val, val_output)
    else:
        val_output = np.asarray(model.predict_proba(xv)[:, 1], dtype=np.float64)
        opt_thresh = select_optimal_threshold(y_val, val_output)
        metrics = evaluate_classification(y_val, val_output, threshold=opt_thresh)
    if is_neural:
        sync_if_cuda()
    inf_time_s = time.perf_counter() - t1

    peak_mem_mb = (
        getattr(model, "peak_gpu_memory_mb_", get_peak_gpu_memory_mb())
        if is_neural
        else 0.0
    )
    return metrics, val_output, fit_time_s, inf_time_s, float(peak_mem_mb)


def _export_optimized_yaml(payload: dict[str, Any], path: Path) -> None:
    """Write an optimized hyperparameter configuration to YAML."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False, default_flow_style=False)


def optimize_model(
    config: dict[str, Any],
    model_name: str,
    *,
    project_root: str | Path = ".",
    feature_set: FeatureSet = "F0",
    n_trials: int | None = None,
    use_gpu: bool | None = None,
    fixed_overrides: dict[str, Any] | None = None,
    storage_url: str | None = None,
    study_name: str | None = None,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Run (or resume) a persistent Optuna TPE study for one model and task.

    Evaluates strictly on validation data (RMSE minimization for regression,
    ROC-AUC maximization for classification). Never accesses the test split.

    Args:
        config: Parsed dataset YAML configuration dictionary.
        model_name: Model identifier to optimize.
        project_root: Project root directory.
        feature_set: Primary optimization feature set (default ``"F0"``).
        n_trials: Total target completed trials (defaults to model budget).
        use_gpu: Whether to use CUDA GPU acceleration (defaults to auto-detect).
        fixed_overrides: Optional fixed estimator overrides (e.g., for pilot runs).
        storage_url: Optional Optuna RDB storage URL (defaults to SQLite under
            ``results/hpo/optuna_studies.db``).
        study_name: Optional custom study name.
        save_artifacts: Whether to export YAML, trials CSV, importances JSON,
            and best checkpoint.

    Returns:
        Dictionary summarizing the study, best hyperparameters, validation
        metrics, and computational cost.
    """
    root = Path(project_root)
    ds_cfg = config["dataset"]
    task_type: TaskType = ds_cfg["task_type"]
    target = ds_cfg["target"]
    seed = int(config["split"]["random_state"])
    family = MODEL_FAMILY_MAP[model_name]
    target_trials = (
        n_trials if n_trials is not None else DEFAULT_TRIAL_BUDGETS[model_name]
    )

    _seed_for_model(model_name, seed)
    df = load_dataset_from_config(config, project_root=root)
    train_df, val_df, test_df = split_dataset(df, target=target, **config["split"])
    x_train = train_df.drop(columns=[target])
    y_train = train_df[target].to_numpy()
    x_val = val_df.drop(columns=[target])
    y_val = val_df[target].to_numpy()
    x_test = test_df.drop(columns=[target])

    pipe = build_preprocessing_pipeline(
        task_type=task_type,
        feature_set=feature_set,
        model_family=family,
        random_state=seed,
    )
    xt, xv, _ = fit_transform_splits(pipe, x_train, x_val, x_test)

    hpo_dir = root / "results" / "hpo"
    hpo_dir.mkdir(parents=True, exist_ok=True)
    db_path = hpo_dir / "optuna_studies.db"
    resolved_storage = storage_url or f"sqlite:///{db_path.resolve()}"
    resolved_study_name = study_name or f"{task_type}__{model_name}__{feature_set}"

    direction = "minimize" if task_type == "regression" else "maximize"
    metric_key = "rmse" if task_type == "regression" else "roc_auc"
    use_pruner = model_name in {"mlp", "tabr", "tabm"}
    pruner = (
        MedianPruner(n_startup_trials=5, n_warmup_steps=5)
        if use_pruner
        else NopPruner()
    )

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        study_name=resolved_study_name,
        storage=resolved_storage,
        load_if_exists=True,
        direction=direction,
        sampler=TPESampler(seed=seed),
        pruner=pruner,
    )

    completed_before = sum(t.state == TrialState.COMPLETE for t in study.trials)
    remaining_trials = max(0, target_trials - completed_before)

    t_study_start = time.perf_counter()

    def _objective(trial: optuna.Trial) -> float:
        _seed_for_model(model_name, seed)
        sampled = suggest_hyperparameters(trial, model_name, task_type)
        overrides = _params_to_overrides(model_name, sampled, fixed_overrides)
        model = _instantiate_model(
            model_name,
            task_type,
            random_state=seed,
            overrides=overrides,
            use_gpu=use_gpu,
        )
        metrics, _, fit_s, inf_s, peak_mb = _fit_and_eval_validation(
            model,
            model_name,
            task_type,
            xt,
            y_train,
            xv,
            y_val,
            trial=trial,
        )
        for k, v in metrics.items():
            trial.set_user_attr(k, float(v))
        trial.set_user_attr("fit_time_s", float(fit_s))
        trial.set_user_attr("val_inference_time_s", float(inf_s))
        trial.set_user_attr("peak_gpu_memory_mb", float(peak_mb))
        return float(metrics[metric_key])

    if remaining_trials > 0:
        study.optimize(_objective, n_trials=remaining_trials, gc_after_trial=True)

    study_wall_time_s = time.perf_counter() - t_study_start

    # Refit best configuration once on train to persist checkpoint and exact metrics.
    best_overrides = _params_to_overrides(
        model_name, study.best_params, fixed_overrides
    )
    ckpt_path: Path | None = None
    if save_artifacts and model_name in {"mlp", "tabr", "tabm"}:
        ckpt_path = (
            root
            / "results"
            / "checkpoints"
            / task_type
            / f"{model_name}__{feature_set}_optimized.pt"
        )

    _seed_for_model(model_name, seed)
    best_model = _instantiate_model(
        model_name,
        task_type,
        random_state=seed,
        overrides=best_overrides,
        use_gpu=use_gpu,
    )
    best_metrics, _, best_fit_s, best_inf_s, best_peak_mb = _fit_and_eval_validation(
        best_model,
        model_name,
        task_type,
        xt,
        y_train,
        xv,
        y_val,
        checkpoint_path=ckpt_path,
    )

    # Compute hyperparameter importances when enough completed trials exist.
    n_complete = sum(t.state == TrialState.COMPLETE for t in study.trials)
    n_pruned = sum(t.state == TrialState.PRUNED for t in study.trials)
    importances: dict[str, float] = {}
    if n_complete >= 4 and len(study.best_params) >= 2:
        try:
            importances = {k: float(v) for k, v in get_param_importances(study).items()}
        except (ValueError, RuntimeError):
            importances = {}

    yaml_payload: dict[str, Any] = {
        "study_name": resolved_study_name,
        "dataset": ds_cfg["name"],
        "task_type": task_type,
        "model": model_name,
        "feature_set": feature_set,
        "model_family": family,
        "device": get_device_summary() if model_name in NEURAL_MODELS else "cpu",
        "optimization_metric": metric_key,
        "direction": direction,
        "n_trials_complete": n_complete,
        "n_trials_pruned": n_pruned,
        "best_value": float(study.best_value),
        "best_params": dict(study.best_params),
        "best_val_metrics": {k: float(v) for k, v in best_metrics.items()},
        "best_fit_time_s": float(best_fit_s),
        "best_val_inference_time_s": float(best_inf_s),
        "best_peak_gpu_memory_mb": float(best_peak_mb),
        "checkpoint_path": str(ckpt_path) if ckpt_path is not None else None,
    }

    if save_artifacts:
        trials_dir = hpo_dir / "trials"
        trials_dir.mkdir(parents=True, exist_ok=True)
        study.trials_dataframe().to_csv(
            trials_dir / f"{task_type}_{model_name}_trials.csv", index=False
        )
        if importances:
            save_json(
                importances,
                hpo_dir / "importance" / f"{task_type}_{model_name}_importance.json",
            )
        _export_optimized_yaml(
            yaml_payload,
            root / "configs" / "optimized" / task_type / f"{model_name}.yaml",
        )

    return {
        "model": model_name,
        "task_type": task_type,
        "feature_set": feature_set,
        "model_family": family,
        "n_trials_complete": n_complete,
        "n_trials_pruned": n_pruned,
        "study_wall_time_s": float(study_wall_time_s),
        "best_fit_time_s": float(best_fit_s),
        "best_val_inference_time_s": float(best_inf_s),
        "best_peak_gpu_memory_mb": float(best_peak_mb),
        **best_metrics,
        "best_params": dict(study.best_params),
        "importances": importances,
    }


def run_hpo_suite(
    config: dict[str, Any],
    *,
    project_root: str | Path = ".",
    models: tuple[str, ...] | None = None,
    feature_set: FeatureSet = "F0",
    n_trials_override: int | None = None,
    use_gpu: bool | None = None,
    fixed_overrides_by_model: dict[str, dict[str, Any]] | None = None,
    save_artifacts: bool = True,
) -> pd.DataFrame:
    """Optimize a suite of models for a task and save a consolidated summary CSV."""
    root = Path(project_root)
    task_type: TaskType = config["dataset"]["task_type"]
    target_models = models if models is not None else ALL_HPO_MODELS[task_type]

    rows: list[dict[str, Any]] = []
    for model_name in target_models:
        result = optimize_model(
            config,
            model_name,
            project_root=root,
            feature_set=feature_set,
            n_trials=n_trials_override,
            use_gpu=use_gpu,
            fixed_overrides=(fixed_overrides_by_model or {}).get(model_name),
            save_artifacts=save_artifacts,
        )
        summary_row = {
            k: v for k, v in result.items() if k not in {"best_params", "importances"}
        }
        rows.append(summary_row)

    summary_df = pd.DataFrame(rows)
    sort_col = "rmse" if task_type == "regression" else "roc_auc"
    summary_df = summary_df.sort_values(
        by=sort_col, ascending=(task_type == "regression")
    ).reset_index(drop=True)

    if save_artifacts:
        hpo_dir = root / "results" / "hpo"
        hpo_dir.mkdir(parents=True, exist_ok=True)
        summary_path = hpo_dir / f"{task_type}_hpo_summary.csv"
        if summary_path.exists():
            # Merge with previously optimized models (e.g., local CPU + Colab GPU runs).
            prev = pd.read_csv(summary_path)
            prev = prev[~prev["model"].isin(summary_df["model"])]
            summary_df = (
                pd.concat([prev, summary_df], ignore_index=True)
                .sort_values(by=sort_col, ascending=(task_type == "regression"))
                .reset_index(drop=True)
            )
        summary_df.to_csv(summary_path, index=False)

    return summary_df


def evaluate_config_stability(
    config: dict[str, Any],
    model_name: str,
    best_params: dict[str, Any],
    *,
    seeds: tuple[int, ...] = (42, 43, 44),
    project_root: str | Path = ".",
    feature_set: FeatureSet = "F0",
    use_gpu: bool | None = None,
    fixed_overrides: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Evaluate stability of an optimized configuration across multiple random seeds.

    Preserves the identical train/validation split (test split untouched) while
    varying the model training/sampling random seed.

    Returns:
        Tuple of ``(per_seed_df, aggregated_mean_std_dict)``.
    """
    root = Path(project_root)
    task_type: TaskType = config["dataset"]["task_type"]
    target = config["dataset"]["target"]
    split_seed = int(config["split"]["random_state"])
    family = MODEL_FAMILY_MAP[model_name]

    df = load_dataset_from_config(config, project_root=root)
    train_df, val_df, test_df = split_dataset(df, target=target, **config["split"])
    x_train = train_df.drop(columns=[target])
    y_train = train_df[target].to_numpy()
    x_val = val_df.drop(columns=[target])
    y_val = val_df[target].to_numpy()
    x_test = test_df.drop(columns=[target])

    pipe = build_preprocessing_pipeline(
        task_type=task_type,
        feature_set=feature_set,
        model_family=family,
        random_state=split_seed,
    )
    xt, xv, _ = fit_transform_splits(pipe, x_train, x_val, x_test)

    overrides = _params_to_overrides(model_name, best_params, fixed_overrides)
    seed_rows: list[dict[str, Any]] = []
    for seed in seeds:
        _seed_for_model(model_name, seed)
        model = _instantiate_model(
            model_name,
            task_type,
            random_state=seed,
            overrides=overrides,
            use_gpu=use_gpu,
        )
        metrics, _, fit_s, inf_s, peak_mb = _fit_and_eval_validation(
            model, model_name, task_type, xt, y_train, xv, y_val
        )
        seed_rows.append(
            {
                "model": model_name,
                "seed": seed,
                "fit_time_s": fit_s,
                "val_inference_time_s": inf_s,
                "peak_gpu_memory_mb": peak_mb,
                **metrics,
            }
        )

    per_seed_df = pd.DataFrame(seed_rows)
    primary_metric = "rmse" if task_type == "regression" else "roc_auc"
    agg = {
        f"{primary_metric}_mean": float(per_seed_df[primary_metric].mean()),
        f"{primary_metric}_std": float(per_seed_df[primary_metric].std(ddof=0)),
        "fit_time_s_mean": float(per_seed_df["fit_time_s"].mean()),
    }
    return per_seed_df, agg
