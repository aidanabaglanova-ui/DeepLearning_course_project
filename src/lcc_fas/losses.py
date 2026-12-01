"""Loss functions for imbalanced binary anti-spoofing."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class BinaryFocalLoss(nn.Module):
    """Class-weighted binary focal loss (Lin et al., 2017).

    ``loss = w_y * (1 - p_t) ** gamma * BCE``, where ``w_y = pos_weight`` for
    spoof samples (label 1) and 1 for real samples. With
    ``pos_weight = n_real / n_spoof`` the majority spoof class is down-weighted.
    """

    def __init__(self, pos_weight: float, gamma: float = 2.0):
        super().__init__()
        self.pos_weight = float(pos_weight)
        self.gamma = gamma

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = torch.exp(-bce)
        weight = torch.where(
            targets > 0.5, torch.full_like(targets, self.pos_weight), torch.ones_like(targets)
        )
        return (weight * (1 - p_t).pow(self.gamma) * bce).mean()


def make_loss(
    name: str, pos_weight: float, gamma: float = 2.0, device: torch.device | None = None
) -> nn.Module:
    """Return the focal loss or a class-weighted BCE loss."""
    if name == "focal":
        return BinaryFocalLoss(pos_weight, gamma)
    if name == "bce":
        return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    raise ValueError("loss must be 'focal' or 'bce'")
