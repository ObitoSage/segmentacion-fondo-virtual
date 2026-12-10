"""Pérdida BCE + Dice y métricas IoU / Dice."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    def __init__(self, dice_weight: float = 1.0):
        super().__init__()
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target)
        p = logits.sigmoid()
        inter = (p * target).sum((1, 2, 3))
        dice = (2 * inter + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
        return bce + self.dice_weight * (1 - dice.mean())


@torch.no_grad()
def iou_dice(logits: torch.Tensor, target: torch.Tensor, thr: float = 0.5) -> tuple[float, float]:
    pred = (logits.sigmoid() > thr).float()
    inter = (pred * target).sum()
    union = pred.sum() + target.sum() - inter
    iou = (inter + 1e-6) / (union + 1e-6)
    dice = (2 * inter + 1e-6) / (pred.sum() + target.sum() + 1e-6)
    return iou.item(), dice.item()
