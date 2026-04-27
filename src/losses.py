"""Losses used across weeks.

Week 1 (per final_approach.md §Week 1):  BCE + Dice.
Week 2 swap-in:                          0.5 * BCE + 0.5 * Lovász-Hinge.

Both `bce_dice` and `bce_lovasz` consume raw logits + binary float masks.
"""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    """Week 1 default. Equal-weight BCE-with-logits + soft Dice."""

    def __init__(self, pos_weight: float | None = None) -> None:
        super().__init__()
        # pos_weight handles the ~1–5% road density imbalance.
        # None = vanilla BCE (matches Karnik's setup for the Week 1
        # reproduction step). Set to 10–20 in Week 2.
        self.pos_weight = (
            torch.tensor([pos_weight], dtype=torch.float32)
            if pos_weight is not None
            else None
        )
        self.dice = smp.losses.DiceLoss(mode="binary", from_logits=True)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pw = self.pos_weight.to(logits.device) if self.pos_weight is not None else None
        bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw)
        return 0.5 * bce + 0.5 * self.dice(logits, target)


class BCELovaszLoss(nn.Module):
    """Week 2 swap-in.  w_bce * BCE-with-pos-weight  +  w_lovasz * Lovász-Hinge.

    BCE supplies a strong gradient early in training (Lovász has near-zero
    gradient when predictions are far from the optimum). Lovász is a smooth
    surrogate for IoU itself.

    pos_weight=20 is calibrated for the Karnik full-dataset density of
    ~0.65% (mean), per the Week 2 plan. Theoretical optimum at that
    density is ~152 but causes collapse to "predict positive everywhere".
    """

    def __init__(
        self,
        w_bce: float = 0.5,
        w_lovasz: float = 0.5,
        pos_weight: float = 5.0,
    ) -> None:
        super().__init__()
        self.w_bce = w_bce
        self.w_lovasz = w_lovasz
        # register_buffer so the tensor moves with .to(device) automatically.
        self.register_buffer("pos_weight", torch.tensor([pos_weight], dtype=torch.float32))
        self.lovasz = smp.losses.LovaszLoss(mode="binary", from_logits=True)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=self.pos_weight)
        lov = self.lovasz(logits, target)
        return self.w_bce * bce + self.w_lovasz * lov
