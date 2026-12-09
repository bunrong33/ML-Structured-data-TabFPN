"""Unit tests for Phase 6 Optuna hyperparameter optimization framework."""

from pathlib import Path

import optuna
import pytest
import yaml

from src.data_loader import load_config
from src.hpo import (
    ALL_HPO_MODELS,
    evaluate_config_stability,
    optimize_model,
    suggest_hyperparameters,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("task_type", ["regression", "classification"])
def test_suggest_hyperparameters_all_models(task_type: str) -> None:
    for model_name in ALL_HPO_MODELS[task_type]:  # type: ignore[index]
        study = optuna.create_study(direction="minimize")
        trial = study.ask()
        params = suggest_hyperparameters(trial, model_name, task_type)  # type: ignore[arg-type]
        assert isinstance(params, dict)
        assert len(params) >= 1


def test_optimize_model_persistence_resumability_and_yaml(tmp_path: Path) -> None:
    reg_cfg = load_config(PROJECT_ROOT / "configs" / "regression.yaml")
    # Point raw_path to the cached parquet via absolute path for tmp_path runs.
    reg_cfg["dataset"]["raw_path"] = str(
        (PROJECT_ROOT / reg_cfg["dataset"]["raw_path"]).resolve()
    )

    res1 = optimize_model(
        reg_cfg,
        "ridge",
        project_root=tmp_path,
        n_trials=3,
        use_gpu=False,
        save_artifacts=True,
    )
    assert res1["n_trials_complete"] == 3
    yaml_path = tmp_path / "configs" / "optimized" / "regression" / "ridge.yaml"
    trials_csv = tmp_path / "results" / "hpo" / "trials" / "regression_ridge_trials.csv"
    db_path = tmp_path / "results" / "hpo" / "optuna_studies.db"

    assert yaml_path.exists()
    assert trials_csv.exists()
    assert db_path.exists()

    exported = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert exported["model"] == "ridge"
    assert "alpha" in exported["best_params"]

    # Resuming with same n_trials=3 must not add extra trials.
    res2 = optimize_model(
        reg_cfg,
        "ridge",
        project_root=tmp_path,
        n_trials=3,
        use_gpu=False,
        save_artifacts=True,
    )
    assert res2["n_trials_complete"] == 3


def test_evaluate_config_stability_returns_mean_and_std() -> None:
    reg_cfg = load_config(PROJECT_ROOT / "configs" / "regression.yaml")
    per_seed_df, agg = evaluate_config_stability(
        reg_cfg,
        "ridge",
        {"alpha": 1.0},
        seeds=(42, 43),
        project_root=PROJECT_ROOT,
        use_gpu=False,
    )
    assert len(per_seed_df) == 2
    assert "rmse_mean" in agg
    assert "rmse_std" in agg
    assert agg["rmse_std"] >= 0.0
