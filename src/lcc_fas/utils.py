"""Reproducibility and file helpers."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Fix Python, NumPy and PyTorch random seeds.

    With ``deterministic=True`` cuDNN autotuning is disabled and deterministic
    kernels are preferred. Some GPU operations have no deterministic version, so
    results can still differ slightly between GPU models and library versions.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def seed_worker(worker_id: int) -> None:
    """``DataLoader`` worker initialiser that derives NumPy/random seeds from torch."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def _to_builtin(value: Any) -> Any:
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialise {type(value).__name__}")


def save_json(path: str | Path, obj: Any) -> None:
    """Write ``obj`` as indented JSON, converting NumPy scalars and paths."""
    Path(path).write_text(json.dumps(obj, indent=2, default=_to_builtin))


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
