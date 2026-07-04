"""
Segmentation losses: soft Dice (differentiable) to combine with CrossEntropy.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Soft Dice loss averaged over classes (including background).

    Expects logits ``[B, C, H, W]`` and integer labels ``[B, H, W]``.
    Minimizing this pushes Dice coefficient toward 1.
    """

    def __init__(self, smooth: float = 1e-5) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)
        one_hot = F.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()

        dice_sum = logits.new_tensor(0.0)
        for c in range(num_classes):
            p = probs[:, c].contiguous().view(-1)
            t = one_hot[:, c].contiguous().view(-1)
            inter = (p * t).sum()
            denom = p.sum() + t.sum()
            dice_c = (2.0 * inter + self.smooth) / (denom + self.smooth)
            dice_sum = dice_sum + dice_c

        mean_dice = dice_sum / num_classes
        return 1.0 - mean_dice


class CombinedSegLoss(nn.Module):
    """``w_ce * CrossEntropy + w_dice * DiceLoss``."""

    def __init__(
        self,
        w_ce: float = 1.0,
        w_dice: float = 1.0,
        ce_weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.w_ce = w_ce
        self.w_dice = w_dice
        self.ce = nn.CrossEntropyLoss(weight=ce_weight)
        self.dice = DiceLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns ``(total, ce_term, dice_term)`` for logging.
        """
        ce_loss = self.ce(logits, targets)
        dice_loss = self.dice(logits, targets)
        total = self.w_ce * ce_loss + self.w_dice * dice_loss
        return total, ce_loss, dice_loss
