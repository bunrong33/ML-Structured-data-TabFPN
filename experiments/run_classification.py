"""Reproducible CLI entrypoint for Phase 4 classification baseline experiments."""

from pathlib import Path

from src.data_loader import load_config
from src.train import run_baseline_suite


def main() -> None:
    """Run all classification baselines across F0 and F1 on validation splits."""
    project_root = Path(__file__).resolve().parents[1]
    config = load_config(project_root / "configs" / "classification.yaml")
    metrics_df, _, _ = run_baseline_suite(
        config,
        project_root=project_root,
        feature_sets=("F0", "F1"),
        save_outputs=True,
    )
    print("=== Classification Baselines — Validation Metrics ===")
    print(metrics_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
