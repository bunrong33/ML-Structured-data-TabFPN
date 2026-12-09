"""CLI runner for Phase 5 modern tabular DL and foundation model benchmarks."""

import argparse
from pathlib import Path

from src.data_loader import load_config
from src.train_modern import MODERN_MODELS, ModernModelName, run_modern_suite

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run Phase 5 benchmarks (TabR, TabM, TabICLv2) on validation data."
    )
    parser.add_argument(
        "--task",
        choices=("regression", "classification", "all"),
        default="all",
        help="Downstream task(s) to benchmark.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODERN_MODELS,
        default=list(MODERN_MODELS),
        help="Subset of Phase 5 models to run.",
    )
    parser.add_argument(
        "--feature-sets",
        nargs="+",
        choices=("F0", "F1"),
        default=["F0", "F1"],
        help="Feature sets to evaluate (F0 primary, F1 ablation).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="PyTorch device string ('auto', 'cuda', 'cpu').",
    )
    return parser.parse_args()


def main() -> None:
    """Execute requested Phase 5 validation benchmarks."""
    args = parse_args()
    tasks = ("regression", "classification") if args.task == "all" else (args.task,)
    models: tuple[ModernModelName, ...] = tuple(args.models)
    feature_sets = tuple(args.feature_sets)

    for task in tasks:
        cfg = load_config(PROJECT_ROOT / "configs" / f"{task}.yaml")
        metrics_df, _, _ = run_modern_suite(
            cfg,
            project_root=PROJECT_ROOT,
            feature_sets=feature_sets,
            model_names=models,
            device=args.device,
            save_outputs=True,
        )
        print(f"\n=== Phase 5 {task.title()} Validation Metrics ===")
        print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
