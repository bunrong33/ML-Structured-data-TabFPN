"""CLI runner for Phase 7 final test evaluation, robustness, and ablations."""

import argparse
from pathlib import Path

from src.data_loader import load_config
from src.final_eval import run_final_test_evaluation
from src.hpo import ALL_HPO_MODELS, TaskType
from src.robustness import (
    run_component_ablations,
    run_label_efficiency_study,
    run_spatial_generalization_study,
    run_test_time_perturbation_study,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run Phase 7 final test evaluation, robustness, and ablations."
    )
    parser.add_argument(
        "--stage",
        choices=("final_test", "robustness", "ablations", "all"),
        default="final_test",
        help="Experiment stage to execute.",
    )
    parser.add_argument(
        "--task",
        choices=("regression", "classification", "all"),
        default="all",
        help="Downstream task(s) to evaluate.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional subset of models.",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
        help="Number of bootstrap resamples for 95% CIs and paired tests.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute requested Phase 7 experiments."""
    args = parse_args()
    tasks: tuple[TaskType, ...] = (
        ("regression", "classification") if args.task == "all" else (args.task,)
    )
    out_dir = PROJECT_ROOT / "results" / "final"
    out_dir.mkdir(parents=True, exist_ok=True)

    for task in tasks:
        cfg = load_config(PROJECT_ROOT / "configs" / f"{task}.yaml")
        models = tuple(args.models) if args.models else ALL_HPO_MODELS[task]

        if args.stage in {"final_test", "all"}:
            metrics_df, _, sig_df = run_final_test_evaluation(
                cfg,
                project_root=PROJECT_ROOT,
                models=models,
                n_bootstrap=args.n_bootstrap,
                save_outputs=True,
            )
            print(f"\n=== Phase 7 Final Test Metrics ({task}) ===")
            print(metrics_df.to_string(index=False))
            if not sig_df.empty:
                print(f"\n=== Paired Significance Tests ({task}) ===")
                print(sig_df.to_string(index=False))

        if args.stage in {"robustness", "all"}:
            le_df = run_label_efficiency_study(cfg, models, project_root=PROJECT_ROOT)
            le_df.to_csv(out_dir / f"{task}_label_efficiency.csv", index=False)

            miss_df = run_test_time_perturbation_study(
                cfg,
                models,
                perturbation="missingness",
                levels=(0.0, 0.05, 0.10, 0.20, 0.30),
                project_root=PROJECT_ROOT,
            )
            miss_df.to_csv(out_dir / f"{task}_missingness.csv", index=False)

            noise_df = run_test_time_perturbation_study(
                cfg,
                models,
                perturbation="noise",
                levels=(0.0, 0.1, 0.25, 0.5, 1.0),
                project_root=PROJECT_ROOT,
            )
            noise_df.to_csv(out_dir / f"{task}_noise.csv", index=False)

            if task == "regression":
                sp_df = run_spatial_generalization_study(
                    cfg, models, project_root=PROJECT_ROOT
                )
                sp_df.to_csv(out_dir / "regression_spatial_ood.csv", index=False)

        if args.stage in {"ablations", "all"}:
            abl_models = tuple(m for m in models if m in {"tabr", "tabm", "tabicl"})
            if abl_models:
                abl_df = run_component_ablations(
                    cfg, models=abl_models, project_root=PROJECT_ROOT
                )
                abl_df.to_csv(out_dir / f"{task}_component_ablations.csv", index=False)


if __name__ == "__main__":
    main()
