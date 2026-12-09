"""Phase 7 robustness perturbations and component ablation studies.

All robustness and exploratory ablation studies evaluate strictly on the
validation split (or a separately defined spatial holdout split for house
prices) so the primary test split remains completely untouched until final
frozen-config evaluation.
"""

from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.data_loader import load_dataset_from_config, split_dataset
from src.evaluate import (
    evaluate_classification_full,
    evaluate_regression_full,
    select_optimal_threshold,
)
from src.hpo import (
    MODEL_FAMILY_MAP,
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

TaskType = Literal["regression", "classification"]


def load_frozen_params(
    task_type: TaskType,
    model_name: str,
    project_root: str | Path = ".",
) -> tuple[dict[str, Any], str]:
    """Load frozen optimized params from YAML if available, else default."""
    yaml_path = (
        Path(project_root) / "configs" / "optimized" / task_type / f"{model_name}.yaml"
    )
    if yaml_path.exists():
        payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        return dict(payload.get("best_params", {})), "optimized"
    return {}, "default"


def inject_missing_and_impute(
    x_train: pd.DataFrame,
    x_eval: pd.DataFrame,
    *,
    missing_rate: float,
    categorical_cols: list[str],
    random_state: int = 42,
) -> pd.DataFrame:
    """Inject test-time MCAR missingness and impute using train statistics only.

    Categorical columns are imputed with their training-set mode so all
    categorical values remain valid. Numerical columns are imputed with their
    training-set median.
    """
    if missing_rate <= 0.0:
        return x_eval.copy()
    rng = np.random.default_rng(random_state)
    corrupted = x_eval.copy()
    cat_set = set(categorical_cols)

    for col in corrupted.columns:
        mask = rng.random(len(corrupted)) < missing_rate
        if not mask.any():
            continue
        if col in cat_set:
            fill_val = x_train[col].mode(dropna=True).iloc[0]
        else:
            fill_val = float(x_train[col].median())
        corrupted.loc[mask, col] = fill_val
    return corrupted


def corrupt_numerical_features(
    x_train: pd.DataFrame,
    x_eval: pd.DataFrame,
    *,
    noise_sigma: float,
    numerical_cols: list[str],
    random_state: int = 42,
) -> pd.DataFrame:
    """Add test-time Gaussian noise scaled by training std to numerical columns.

    Categorical columns are never modified.
    """
    if noise_sigma <= 0.0:
        return x_eval.copy()
    rng = np.random.default_rng(random_state)
    corrupted = x_eval.copy()
    for col in numerical_cols:
        if col not in corrupted.columns:
            continue
        col_std = float(x_train[col].std(ddof=0))
        if col_std <= 0.0:
            continue
        noise = rng.normal(loc=0.0, scale=noise_sigma * col_std, size=len(corrupted))
        corrupted[col] = corrupted[col].astype(float) + noise
    return corrupted


def make_spatial_split(
    df: pd.DataFrame,
    *,
    lat_quantile: float = 0.80,
    val_fraction: float = 0.15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create a geographic out-of-region split for ``reg_num_house_sales``.

    Holds out the northernmost King County properties (``lat >= quantile``)
    as a spatial OOD test region, and splits the remaining southern region
    into train and validation splits.
    """
    threshold = float(df["lat"].quantile(lat_quantile))
    ood_test = df[df["lat"] >= threshold].copy()
    in_region = df[df["lat"] < threshold].copy()
    train_df, val_df = train_test_split(
        in_region, test_size=val_fraction, shuffle=True, random_state=random_state
    )
    return train_df, val_df, ood_test


def _eval_fitted_model(
    model: Any,
    task_type: TaskType,
    xv: pd.DataFrame,
    y_val: np.ndarray,
    *,
    threshold: float | None = None,
) -> dict[str, float]:
    """Evaluate an already-fitted model on transformed features."""
    if task_type == "regression":
        preds = np.asarray(model.predict(xv), dtype=np.float64)
        return evaluate_regression_full(y_val, preds)
    probs = np.asarray(model.predict_proba(xv)[:, 1], dtype=np.float64)
    th = threshold if threshold is not None else select_optimal_threshold(y_val, probs)
    return evaluate_classification_full(y_val, probs, threshold=th)


def run_label_efficiency_study(
    config: dict[str, Any],
    models: tuple[str, ...],
    *,
    fractions: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 1.00),
    project_root: str | Path = ".",
    feature_set: FeatureSet = "F0",
    use_gpu: bool | None = None,
    fixed_overrides_by_model: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Evaluate model degradation under reduced labeled training data (val split)."""
    root = Path(project_root)
    task_type: TaskType = config["dataset"]["task_type"]
    target = config["dataset"]["target"]
    seed = int(config["split"]["random_state"])

    df = load_dataset_from_config(config, project_root=root)
    train_df, val_df, test_df = split_dataset(df, target=target, **config["split"])
    x_val = val_df.drop(columns=[target])
    y_val = val_df[target].to_numpy()
    x_test = test_df.drop(columns=[target])

    rows: list[dict[str, Any]] = []
    for frac in fractions:
        if frac < 1.0:
            strat = train_df[target] if task_type == "classification" else None
            sub_tr, _ = train_test_split(
                train_df,
                train_size=frac,
                stratify=strat,
                random_state=seed,
            )
        else:
            sub_tr = train_df

        x_tr = sub_tr.drop(columns=[target])
        y_tr = sub_tr[target].to_numpy()

        for model_name in models:
            family = MODEL_FAMILY_MAP[model_name]
            pipe = build_preprocessing_pipeline(
                task_type,
                feature_set=feature_set,
                model_family=family,
                random_state=seed,
            )
            xt, xv, _ = fit_transform_splits(pipe, x_tr, x_val, x_test)
            best_params, _ = load_frozen_params(task_type, model_name, root)
            overrides = _params_to_overrides(
                model_name,
                best_params,
                (fixed_overrides_by_model or {}).get(model_name),
            )
            _seed_for_model(model_name, seed)
            model = _instantiate_model(
                model_name,
                task_type,
                random_state=seed,
                overrides=overrides,
                use_gpu=use_gpu,
            )
            metrics, _, fit_s, inf_s, _ = _fit_and_eval_validation(
                model, model_name, task_type, xt, y_tr, xv, y_val
            )
            rows.append(
                {
                    "model": model_name,
                    "train_fraction": frac,
                    "n_train": len(sub_tr),
                    "fit_time_s": fit_s,
                    "val_inference_time_s": inf_s,
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def run_test_time_perturbation_study(
    config: dict[str, Any],
    models: tuple[str, ...],
    *,
    perturbation: Literal["missingness", "noise"],
    levels: tuple[float, ...],
    project_root: str | Path = ".",
    feature_set: FeatureSet = "F0",
    use_gpu: bool | None = None,
    fixed_overrides_by_model: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Evaluate models trained on clean data under test-time corruption (val split).

    Each model is fitted ONCE on clean training data and evaluated across all
    perturbation intensities on the validation split (using frozen clean-val
    thresholds for classification).
    """
    root = Path(project_root)
    task_type: TaskType = config["dataset"]["task_type"]
    target = config["dataset"]["target"]
    seed = int(config["split"]["random_state"])
    cat_cols = list(config.get("feature_groups", {}).get("categorical", []))
    num_cols = list(config.get("feature_groups", {}).get("numerical_continuous", []))

    df = load_dataset_from_config(config, project_root=root)
    train_df, val_df, test_df = split_dataset(df, target=target, **config["split"])
    x_train = train_df.drop(columns=[target])
    y_train = train_df[target].to_numpy()
    x_val = val_df.drop(columns=[target])
    y_val = val_df[target].to_numpy()
    x_test = test_df.drop(columns=[target])

    rows: list[dict[str, Any]] = []
    for model_name in models:
        family = MODEL_FAMILY_MAP[model_name]
        pipe = build_preprocessing_pipeline(
            task_type, feature_set=feature_set, model_family=family, random_state=seed
        )
        xt, xv_clean, _ = fit_transform_splits(pipe, x_train, x_val, x_test)
        best_params, _ = load_frozen_params(task_type, model_name, root)
        overrides = _params_to_overrides(
            model_name, best_params, (fixed_overrides_by_model or {}).get(model_name)
        )
        _seed_for_model(model_name, seed)
        model = _instantiate_model(
            model_name,
            task_type,
            random_state=seed,
            overrides=overrides,
            use_gpu=use_gpu,
        )
        clean_metrics, _, _, _, _ = _fit_and_eval_validation(
            model, model_name, task_type, xt, y_train, xv_clean, y_val
        )
        frozen_thresh = clean_metrics.get("threshold")

        for level in levels:
            if perturbation == "missingness":
                x_eval_pert = inject_missing_and_impute(
                    x_train,
                    x_val,
                    missing_rate=level,
                    categorical_cols=cat_cols,
                    random_state=seed,
                )
            else:
                x_eval_pert = corrupt_numerical_features(
                    x_train,
                    x_val,
                    noise_sigma=level,
                    numerical_cols=num_cols,
                    random_state=seed,
                )
            xv_pert = pipe.transform(x_eval_pert)
            m = _eval_fitted_model(
                model, task_type, xv_pert, y_val, threshold=frozen_thresh
            )
            rows.append(
                {
                    "model": model_name,
                    "perturbation": perturbation,
                    "level": float(level),
                    **m,
                }
            )
    return pd.DataFrame(rows)


def run_spatial_generalization_study(
    reg_config: dict[str, Any],
    models: tuple[str, ...],
    *,
    lat_quantile: float = 0.80,
    project_root: str | Path = ".",
    feature_set: FeatureSet = "F0",
    use_gpu: bool | None = None,
    fixed_overrides_by_model: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Evaluate out-of-region spatial generalization on ``reg_num_house_sales``."""
    root = Path(project_root)
    target = reg_config["dataset"]["target"]
    seed = int(reg_config["split"]["random_state"])
    df = load_dataset_from_config(reg_config, project_root=root)

    train_df, val_df, ood_df = make_spatial_split(
        df, lat_quantile=lat_quantile, random_state=seed
    )
    x_tr, y_tr = train_df.drop(columns=[target]), train_df[target].to_numpy()
    x_va, y_va = val_df.drop(columns=[target]), val_df[target].to_numpy()
    x_ood, y_ood = ood_df.drop(columns=[target]), ood_df[target].to_numpy()

    rows: list[dict[str, Any]] = []
    for model_name in models:
        family = MODEL_FAMILY_MAP[model_name]
        pipe = build_preprocessing_pipeline(
            "regression",
            feature_set=feature_set,
            model_family=family,
            random_state=seed,
        )
        xt, xv, xo = fit_transform_splits(pipe, x_tr, x_va, x_ood)
        best_params, _ = load_frozen_params("regression", model_name, root)
        overrides = _params_to_overrides(
            model_name, best_params, (fixed_overrides_by_model or {}).get(model_name)
        )
        _seed_for_model(model_name, seed)
        model = _instantiate_model(
            model_name,
            "regression",
            random_state=seed,
            overrides=overrides,
            use_gpu=use_gpu,
        )
        _fit_and_eval_validation(model, model_name, "regression", xt, y_tr, xv, y_va)
        in_region = _eval_fitted_model(model, "regression", xv, y_va)
        ood_metrics = _eval_fitted_model(model, "regression", xo, y_ood)
        rows.append(
            {
                "model": model_name,
                "in_region_rmse": in_region["rmse"],
                "in_region_r2": in_region["r2"],
                "spatial_ood_rmse": ood_metrics["rmse"],
                "spatial_ood_r2": ood_metrics["r2"],
                "spatial_ood_price_mae": ood_metrics["price_mae"],
                "rmse_degradation": ood_metrics["rmse"] - in_region["rmse"],
            }
        )
    return pd.DataFrame(rows).sort_values("spatial_ood_rmse").reset_index(drop=True)


def run_component_ablations(
    config: dict[str, Any],
    *,
    models: tuple[str, ...] = ("tabr", "tabm", "tabicl"),
    project_root: str | Path = ".",
    feature_set: FeatureSet = "F0",
    use_gpu: bool | None = None,
    fixed_overrides_by_model: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Run targeted single-factor architectural ablations on validation data only.

    - **TabR:** retrieval ``context_size`` (1, 16, 48, 96) + retrieval disabled
      (``context_dropout=1.0``).
    - **TabM:** ensemble size ``k`` (1, 8, 16, 32) and numerical embeddings
      (``none``, ``periodic``, ``piecewise``).
    - **TabICLv2:** ensemble size ``n_estimators`` (1, 4, 8, 16) and training
      context fraction (0.25, 0.50, 1.00).
    """
    root = Path(project_root)
    task_type: TaskType = config["dataset"]["task_type"]
    target = config["dataset"]["target"]
    seed = int(config["split"]["random_state"])

    df = load_dataset_from_config(config, project_root=root)
    train_df, val_df, test_df = split_dataset(df, target=target, **config["split"])
    x_tr_full = train_df.drop(columns=[target])
    y_tr_full = train_df[target].to_numpy()
    x_va = val_df.drop(columns=[target])
    y_va = val_df[target].to_numpy()
    x_te = test_df.drop(columns=[target])

    ablation_grid: list[tuple[str, str, str, dict[str, Any], float]] = []
    if "tabr" in models:
        for cs in (1, 16, 48, 96):
            ablation_grid.append(
                ("tabr", "context_size", str(cs), {"context_size": cs}, 1.0)
            )
        ablation_grid.append(
            ("tabr", "retrieval", "disabled", {"context_dropout": 1.0}, 1.0)
        )
    if "tabm" in models:
        for k_val in (1, 8, 16, 32):
            ablation_grid.append(("tabm", "ensemble_k", str(k_val), {"k": k_val}, 1.0))
        for emb in ("none", "periodic", "piecewise"):
            ablation_grid.append(
                ("tabm", "num_embeddings", emb, {"embedding_type": emb}, 1.0)
            )
    if "tabicl" in models:
        for n_est in (1, 4, 8, 16):
            ablation_grid.append(
                ("tabicl", "n_estimators", str(n_est), {"n_estimators": n_est}, 1.0)
            )
        for frac in (0.25, 0.50, 1.00):
            ablation_grid.append(
                ("tabicl", "context_fraction", f"{int(frac * 100)}%", {}, frac)
            )

    rows: list[dict[str, Any]] = []
    for model_name, factor, setting, delta_cfg, ctx_frac in ablation_grid:
        family = MODEL_FAMILY_MAP[model_name]
        if ctx_frac < 1.0:
            strat = train_df[target] if task_type == "classification" else None
            sub_tr, _ = train_test_split(
                train_df, train_size=ctx_frac, stratify=strat, random_state=seed
            )
            x_tr, y_tr = sub_tr.drop(columns=[target]), sub_tr[target].to_numpy()
        else:
            x_tr, y_tr = x_tr_full, y_tr_full

        pipe = build_preprocessing_pipeline(
            task_type, feature_set=feature_set, model_family=family, random_state=seed
        )
        xt, xv, _ = fit_transform_splits(pipe, x_tr, x_va, x_te)

        base_fixed = dict((fixed_overrides_by_model or {}).get(model_name, {}))
        base_fixed.update(delta_cfg)
        _seed_for_model(model_name, seed)
        model = _instantiate_model(
            model_name,
            task_type,
            random_state=seed,
            overrides=base_fixed,
            use_gpu=use_gpu,
        )
        metrics, _, fit_s, inf_s, peak_mb = _fit_and_eval_validation(
            model, model_name, task_type, xt, y_tr, xv, y_va
        )
        rows.append(
            {
                "model": model_name,
                "ablation_factor": factor,
                "setting": setting,
                "fit_time_s": fit_s,
                "val_inference_time_s": inf_s,
                "peak_gpu_memory_mb": peak_mb,
                **metrics,
            }
        )
    return pd.DataFrame(rows)
