"""CLI runner for Phase 6 Optuna hyperparameter optimization."""

import argparse
from pathlib import Path

from src.data_loader import load_config
from src.hpo import (
    ALL_HPO_MODELS,
    CLASSICAL_CPU_MODELS,
    GPU_RECOMMENDED_MODELS,
    TaskType,
    run_hpo_suite,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run Phase 6 Optuna HPO on validation data (test set untouched)."
    )
    parser.add_argument(
        "--task",
        choices=("regression", "classification", "all"),
        default="all",
        help="Downstream task(s) to optimize.",
    )
    parser.add_argument(
        "--group",
        choices=("classical", "gpu", "all"),
        default="classical",
        help="Model group: 'classical' (local CPU), 'gpu' (Colab CUDA), or 'all'.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional explicit subset of models (overrides --group).",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=None,
        help="Override default trial budget (20 for tunable models, 8 for TabICLv2).",
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Force CPU execution even if CUDA is available.",
    )
    return parser.parse_args()


def _resolve_models(
    task: TaskType, group: str, explicit: list[str] | None
) -> tuple[str, ...]:
    """Resolve the ordered tuple of models to optimize for a task."""
    if explicit is not None:
        return tuple(explicit)
    if group == "classical":
        return CLASSICAL_CPU_MODELS[task]
    if group == "gpu":
        return GPU_RECOMMENDED_MODELS
    return ALL_HPO_MODELS[task]


def main() -> None:
    """Execute requested Phase 6 HPO studies."""
    args = parse_args()
    tasks: tuple[TaskType, ...] = (
        ("regression", "classification") if args.task == "all" else (args.task,)
    )
    use_gpu = False if args.cpu_only else None

    for task in tasks:
        cfg = load_config(PROJECT_ROOT / "configs" / f"{task}.yaml")
        models = _resolve_models(task, args.group, args.models)
        summary_df = run_hpo_suite(
            cfg,
            project_root=PROJECT_ROOT,
            models=models,
            feature_set="F0",
            n_trials_override=args.n_trials,
            use_gpu=use_gpu,
            save_artifacts=True,
        )
        print(f"\n=== Phase 6 {task.title()} HPO Summary (F0) ===")
        print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
