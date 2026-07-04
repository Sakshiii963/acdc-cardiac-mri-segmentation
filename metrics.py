"""
Batch-level segmentation metrics (Dice); extend later with HD95 / ASD.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def mean_dice_coefficient(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int | None = None,
    smooth: float = 1e-5,
) -> torch.Tensor:
    """
    Mean Dice over classes using argmax predictions (evaluation-style).

    ``logits``: ``[B, C, H, W]``; ``targets``: ``[B, H, W]`` long.
    Returns a scalar tensor on the same device.
    """
    if num_classes is None:
        num_classes = logits.shape[1]
    preds = logits.argmax(dim=1)
    dice_sum = logits.new_tensor(0.0)
    for c in range(num_classes):
        p = (preds == c).float()
        t = (targets == c).float()
        inter = (p * t).sum()
        denom = p.sum() + t.sum()
        dice_c = (2.0 * inter + smooth) / (denom + smooth)
        dice_sum = dice_sum + dice_c
    return dice_sum / num_classes
