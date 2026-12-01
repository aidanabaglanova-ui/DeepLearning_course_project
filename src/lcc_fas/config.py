"""Experiment configuration loaded from ``configs/*.yaml``."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

ARCHITECTURES = ("custom_cnn", "resnet18", "efficientnet_b0", "mobilenet_v3_large", "deit_tiny")


@dataclass
class Config:
    """All settings of one LCC-FASD experiment.

    Defaults match the configuration used for the reported results.
    """

    data_root: str = "data/LCC_FASD"
    results_dir: str = "runs/lcc_fasd"
    models: list[str] = field(default_factory=lambda: list(ARCHITECTURES))
    epochs: int = 15
    batch_size: int = 32
    image_size: int = 224
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    patience: int = 5
    loss: str = "focal"
    focal_gamma: float = 2.0
    num_workers: int = 2
    seed: int = 42
    pretrained: bool = True
    deterministic: bool = True

    def __post_init__(self) -> None:
        unknown = set(self.models) - set(ARCHITECTURES)
        if unknown:
            raise ValueError(f"Unknown architectures: {sorted(unknown)}")
        if self.loss not in {"focal", "bce"}:
            raise ValueError("loss must be 'focal' or 'bce'")

    def config_id(self) -> str:
        """Short hash of the settings that affect training results.

        Paths, worker count and the model list are excluded so that the same
        experiment can be resumed from another machine.
        """
        keys = (
            "epochs batch_size image_size learning_rate weight_decay patience "
            "loss focal_gamma seed pretrained"
        ).split()
        payload = {k: getattr(self, k) for k in keys}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path | None = None, **overrides: Any) -> Config:
    """Read a YAML config and apply command-line overrides that are not ``None``."""
    values: dict[str, Any] = {}
    if path is not None:
        values = yaml.safe_load(Path(path).read_text()) or {}
    values.update({k: v for k, v in overrides.items() if v is not None})
    return Config(**values)
