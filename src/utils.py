"""Shared reproducibility, hardware detection, and serialization utilities."""

import json
import random
from pathlib import Path
from typing import Any

import numpy as np


def is_cuda_available() -> bool:
    """Return True if a CUDA-capable GPU (e.g., Colab T4) is available."""
    import torch

    return bool(torch.cuda.is_available())


def get_device(preferred: str = "auto") -> Any:
    """Resolve PyTorch execution device, preferring CUDA when available.

    Args:
        preferred: ``"auto"`` (selects ``cuda`` if available, else ``cpu``),
            or an explicit PyTorch device string (e.g., ``"cuda"``, ``"cpu"``).

    Returns:
        Resolved ``torch.device`` instance.
    """
    import torch

    if preferred == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preferred)


def get_device_summary() -> str:
    """Return a concise human-readable description of the active compute device."""
    import torch

    if torch.cuda.is_available():
        return f"cuda ({torch.cuda.get_device_name(0)})"
    return "cpu"


def sync_if_cuda() -> None:
    """Synchronize CUDA streams for accurate wall-clock timing."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def reset_peak_gpu_memory() -> None:
    """Reset PyTorch peak CUDA memory statistics when a GPU is active."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def get_peak_gpu_memory_mb() -> float:
    """Return peak allocated CUDA memory in megabytes (0.0 on CPU)."""
    import torch

    if torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated() / (1024**2))
    return 0.0


def set_global_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility.

    Args:
        seed: Integer random seed.
    """
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def save_json(payload: Any, path: str | Path) -> None:
    """Serialize a JSON-compatible object to disk with readable indentation.

    Args:
        payload: JSON-serializable object.
        path: Destination file path.
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, sort_keys=True)


def load_json(path: str | Path) -> Any:
    """Load a JSON file from disk.

    Args:
        path: Source JSON file path.

    Returns:
        Parsed JSON content.
    """
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)
