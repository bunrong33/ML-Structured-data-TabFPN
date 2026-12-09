"""Unit tests for Phase 7 evaluation, statistical testing, and robustness modules."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import load_config
from src.evaluate import (
    evaluate_classification_full,
    evaluate_regression_full,
    expected_calibration_error,
)
from src.final_eval import run_final_test_evaluation
from src.robustness import (
    corrupt_numerical_features,
    inject_missing_and_impute,
    make_spatial_split,
)
from src.stats import (
    bootstrap_metric_ci,
    holm_bonferroni_correction,
    paired_significance_table,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_evaluate_regression_and_classification_full() -> None:
    y_log = np.array([12.0, 12.5, 13.0, 13.5])
    y_hat = np.array([12.1, 12.4, 13.1, 13.4])
    reg_m = evaluate_regression_full(y_log, y_hat)
    for k in ("rmse", "mae", "r2", "price_rmse", "price_mae", "price_mape"):
        assert k in reg_m and np.isfinite(reg_m[k])

    y_bin = np.array([0, 0, 1, 1, 0, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7])
    clf_m = evaluate_classification_full(y_bin, y_prob, threshold=0.5)
    assert 0.0 <= clf_m["brier_score"] <= 1.0
    assert 0.0 <= clf_m["ece"] <= 1.0
    assert expected_calibration_error(y_bin, y_bin.astype(float)) == 0.0


def test_holm_bonferroni_and_paired_significance() -> None:
    adj = holm_bonferroni_correction([0.005, 0.02, 0.20])
    assert np.allclose(adj, [0.015, 0.04, 0.20])

    rng = np.random.default_rng(42)
    y = rng.normal(12.0, 0.5, size=200)
    preds = {
        "best": y + rng.normal(0.0, 0.05, size=200),
        "worse": y + rng.normal(0.0, 0.30, size=200),
    }
    ci = bootstrap_metric_ci(
        y,
        preds["best"],
        lambda a, b: float(np.sqrt(np.mean((a - b) ** 2))),
        n_resamples=100,
    )
    assert ci["ci_low"] <= ci["point"] <= ci["ci_high"]

    sig = paired_significance_table(y, preds, "regression", n_resamples=200)
    assert len(sig) == 1
    assert sig.iloc[0]["reference_model"] == "best"
    assert bool(sig.iloc[0]["significant_boot_holm"]) is True


def test_perturbations_preserve_categoricals_and_spatial_split() -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "num": rng.normal(10.0, 2.0, size=100),
            "cat": rng.choice([0, 1], size=100),
            "lat": np.linspace(47.1, 47.8, 100),
        }
    )
    x_tr, x_va = df.iloc[:70], df.iloc[70:]
    miss = inject_missing_and_impute(
        x_tr, x_va, missing_rate=0.3, categorical_cols=["cat"], random_state=42
    )
    assert set(miss["cat"].unique()).issubset({0, 1})
    assert not miss.isna().any().any()

    noisy = corrupt_numerical_features(
        x_tr, x_va, noise_sigma=0.5, numerical_cols=["num"], random_state=42
    )
    assert np.array_equal(noisy["cat"].to_numpy(), x_va["cat"].to_numpy())
    assert not np.allclose(noisy["num"].to_numpy(), x_va["num"].to_numpy())

    s_tr, s_va, s_ood = make_spatial_split(df, lat_quantile=0.80, random_state=42)
    assert s_tr["lat"].max() < s_ood["lat"].min()
    assert s_va["lat"].max() < s_ood["lat"].min()


def test_final_test_evaluation_smoke(tmp_path: Path) -> None:
    reg_cfg = load_config(PROJECT_ROOT / "configs" / "regression.yaml")
    reg_cfg["dataset"]["raw_path"] = str(
        (PROJECT_ROOT / reg_cfg["dataset"]["raw_path"]).resolve()
    )
    metrics_df, preds_df, sig_df = run_final_test_evaluation(
        reg_cfg,
        project_root=tmp_path,
        models=("ridge", "random_forest"),
        use_optimized=False,
        n_bootstrap=50,
        use_gpu=False,
        fixed_overrides_by_model={"random_forest": {"n_estimators": 20}},
        save_outputs=True,
    )
    assert len(metrics_df) == 2
    assert {"rmse", "price_rmse", "ci95_low", "ci95_high"}.issubset(metrics_df.columns)
    assert {"y_test", "ridge", "random_forest"}.issubset(preds_df.columns)
    assert len(sig_df) == 1
    assert (tmp_path / "results" / "final" / "regression_test_metrics.csv").exists()
