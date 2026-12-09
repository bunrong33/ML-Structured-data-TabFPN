"""Unit tests for Phase 1 data quality assessment functions."""

import numpy as np
import pandas as pd
import pytest

from src.data_quality import (
    assess_leakage_indicators,
    assess_target_distribution,
    check_duplicates_and_conflicts,
    classify_variables,
    compute_descriptive_stats,
    detect_constant_and_near_constant,
    detect_missing_and_infinite,
    inspect_schema,
    run_logical_consistency_checks,
)


def test_inspect_schema_flags_integer_valued_floats() -> None:
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [1.5, 2.0, 3.0], "c": [1, 2, 3]})
    schema = inspect_schema(df)
    assert bool(schema.loc["a", "float_is_integer_valued"]) is True
    assert bool(schema.loc["b", "float_is_integer_valued"]) is False
    assert bool(schema.loc["c", "float_is_integer_valued"]) is False


def test_classify_variables_validates_complete_coverage() -> None:
    df = pd.DataFrame({"f1": [1, 2], "f2": [0, 1], "y": [0, 1]})
    result = classify_variables(
        df,
        target="y",
        feature_groups={"numerical_continuous": ["f1"], "categorical": ["f2"]},
    )
    assert result.loc["y", "role"] == "target"
    assert result.loc["f1", "role"] == "numerical_continuous"

    with pytest.raises(ValueError, match="Schema mismatch"):
        classify_variables(
            df, target="y", feature_groups={"numerical_continuous": ["f1"]}
        )


def test_detect_missing_and_infinite() -> None:
    df = pd.DataFrame({"x": [1.0, np.nan, np.inf, -np.inf], "y": [1, 2, 3, 4]})
    res = detect_missing_and_infinite(df)
    assert res.loc["x", "nan_count"] == 1
    assert res.loc["x", "pos_inf_count"] == 1
    assert res.loc["x", "neg_inf_count"] == 1
    assert res.loc["x", "total_invalid"] == 3
    assert res.loc["y", "total_invalid"] == 0


def test_check_duplicates_and_conflicts() -> None:
    df = pd.DataFrame(
        {
            "f1": [1, 1, 2, 2, 3],
            "f2": [10, 10, 20, 20, 30],
            "y": [0, 0, 0, 1, 1],
        }
    )
    res = check_duplicates_and_conflicts(df, target="y")
    assert res["exact_duplicate_rows_extra"] == 1
    assert res["feature_duplicate_rows_extra"] == 2
    assert res["conflicting_target_groups"] == 1
    assert res["conflicting_target_rows"] == 2


def test_detect_constant_and_near_constant() -> None:
    df = pd.DataFrame(
        {
            "const": [5] * 20,
            "near_const": [0] * 19 + [1],
            "varied": list(range(20)),
        }
    )
    res = detect_constant_and_near_constant(df, dominance_threshold=0.95)
    assert bool(res.loc["const", "is_constant"]) is True
    assert bool(res.loc["near_const", "is_near_constant"]) is True
    assert bool(res.loc["varied", "is_near_constant"]) is False


def test_run_logical_consistency_checks() -> None:
    df = pd.DataFrame({"a": [1, -2, 3], "b": [2, 2, 1]})
    rules = [("neg_a", "a < 0", lambda d: d["a"] < 0)]
    res = run_logical_consistency_checks(df, rules)
    assert res.loc["neg_a", "violations"] == 1
    assert pytest.approx(res.loc["neg_a", "violation_pct"]) == 100.0 / 3.0


def test_assess_target_distribution_and_descriptive_stats() -> None:
    df = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "y": [0, 0, 1, 1]})
    clf_res = assess_target_distribution(df, target="y", task_type="classification")
    assert clf_res["imbalance_ratio"] == 1.0
    assert pytest.approx(clf_res["shannon_entropy_bits"]) == 1.0

    reg_res = assess_target_distribution(df, target="x", task_type="regression")
    assert reg_res["median"] == 1.5

    stats = compute_descriptive_stats(df)
    assert stats.loc["x", "zero_pct"] == 25.0


def test_assess_leakage_indicators_detects_sorted_target_and_collinearity() -> None:
    n = 100
    x1 = np.linspace(0.0, 1.0, n)
    df = pd.DataFrame(
        {
            "x1": x1,
            "x2": x1 * 2.0 + 1.0,
            "y": np.array([0] * 50 + [1] * 50),
        }
    )
    leak = assess_leakage_indicators(df, target="y", task_type="classification")
    assert leak["target_row_index_spearman_rho"] > 0.85
    assert len(leak["high_collinearity_pairs"]) == 1
