"""Loss and optimiser (design S2, plan step 6)."""
from __future__ import annotations

from typing import Any

import torch
from segmentation_models_pytorch.losses import DiceLoss


class DiceBCELoss(torch.nn.Module):
    """w_dice * soft Dice loss + w_bce * BCE, both on logits (Kutlu 2026 p.8 Eq. 6)."""

    def __init__(self, dice_weight: float = 0.5, bce_weight: float = 0.5):
        super().__init__()
        self.dice = DiceLoss(mode="binary", from_logits=True)
        self.bce = torch.nn.BCEWithLogitsLoss()
        self.wd, self.wb = dice_weight, bce_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.wd * self.dice(logits, target) + self.wb * self.bce(logits, target)


def build_optimizer(params, cfg: dict[str, Any]) -> torch.optim.Optimizer:
    """Adam with coupled L2 weight decay (D14 option A)."""
    t = cfg["train"]
    if t["optimizer"] != "adam":
        raise ValueError(f"unsupported optimizer {t['optimizer']!r}")
    return torch.optim.Adam(params, lr=t["lr"], weight_decay=t["weight_decay"])
