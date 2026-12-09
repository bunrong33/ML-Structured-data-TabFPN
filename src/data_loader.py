"""Utilities for loading YAML experiment configs and benchmark datasets."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from datasets import load_dataset
from sklearn.model_selection import train_test_split


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary.
    """
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as file:
        config: dict[str, Any] = yaml.safe_load(file)
    return config


def load_dataset_from_config(
    config: dict[str, Any],
    project_root: str | Path = ".",
    *,
    force_download: bool = False,
) -> pd.DataFrame:
    """Load a tabular benchmark dataset using local Parquet cache or Hugging Face.

    If the raw Parquet file specified in ``config["dataset"]["raw_path"]`` exists
    and ``force_download`` is False, it is loaded directly. Otherwise, the dataset
    is fetched from Hugging Face and cached locally as Parquet.

    Args:
        config: Parsed dataset configuration dictionary.
        project_root: Project root directory used to resolve relative paths.
        force_download: Whether to re-download from Hugging Face even if cached.

    Returns:
        DataFrame containing the raw dataset.
    """
    ds_cfg = config["dataset"]
    raw_path = Path(project_root) / ds_cfg["raw_path"]

    if raw_path.exists() and not force_download:
        return pd.read_parquet(raw_path)

    dataset = load_dataset(
        ds_cfg["hf_repo"],
        data_files=ds_cfg["hf_data_file"],
        split="train",
    )
    df = dataset.to_pandas()

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(raw_path, index=False)
    return df


def split_dataset(
    df: pd.DataFrame,
    target: str,
    *,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    stratify: bool = False,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create reproducible, shuffled train/validation/test splits.

    Always shuffles prior to splitting to guard against target-ordered tables
    (e.g., ``clf_cat_default-of-credit-card-clients``).

    Args:
        df: Full input DataFrame (not modified in place).
        target: Name of the target column.
        train_size: Fraction of rows assigned to training.
        val_size: Fraction of rows assigned to validation.
        test_size: Fraction of rows assigned to testing.
        stratify: Whether to stratify splits on ``target`` (use for classification).
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of ``(train_df, val_df, test_df)`` preserving original row indices.

    Raises:
        ValueError: If split proportions do not sum to 1.0 or are non-positive.
    """
    if not np.isclose(train_size + val_size + test_size, 1.0):
        raise ValueError("train_size + val_size + test_size must equal 1.0.")
    if min(train_size, val_size, test_size) <= 0.0:
        raise ValueError("All split sizes must be strictly positive.")

    strat_full = df[target] if stratify else None
    train_df, temp_df = train_test_split(
        df,
        train_size=train_size,
        shuffle=True,
        stratify=strat_full,
        random_state=random_state,
    )

    val_fraction_of_temp = val_size / (val_size + test_size)
    strat_temp = temp_df[target] if stratify else None
    val_df, test_df = train_test_split(
        temp_df,
        train_size=val_fraction_of_temp,
        shuffle=True,
        stratify=strat_temp,
        random_state=random_state,
    )

    return train_df, val_df, test_df
