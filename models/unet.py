"""
Baseline U-Net for multi-class semantic segmentation (Ronneberger et al., 2015).

Typical use with ACDC dataset:
  - in_channels = 1 (grayscale MRI)
  - num_classes = 4 (background + 3 structures)

Output logits shape: [B, num_classes, H, W]
(Apply softmax outside if needed)
"""

from __future__ import annotations
from typing import List, Tuple

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Two 3x3 convolutions + BatchNorm + ReLU (+ optional Dropout)."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),

            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNet(nn.Module):
    """
    U-Net architecture with encoder-decoder and skip connections.

    Encoder:
        DoubleConv → MaxPool

    Bottleneck:
        DoubleConv (deepest layer)

    Decoder:
        ConvTranspose → Concatenate skip → DoubleConv

    Final:
        1x1 Conv → num_classes
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 4,
        features: Tuple[int, ...] = (64, 128, 256, 512),
    ) -> None:
        super().__init__()

        if len(features) < 1:
            raise ValueError("features must contain at least one value.")

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder
        self.downs = nn.ModuleList()
        ch = in_channels
        for feature in features:
            self.downs.append(DoubleConv(ch, feature))
            ch = feature

        # Bottleneck
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        # Decoder
        self.ups = nn.ModuleList()
        rev_features = list(reversed(features))
        ch = features[-1] * 2

        for feature in rev_features:
            self.ups.append(
                nn.ConvTranspose2d(ch, feature, kernel_size=2, stride=2)
            )
            self.ups.append(
                DoubleConv(feature * 2, feature)
            )
            ch = feature

        # Final output layer
        self.final_conv = nn.Conv2d(features[0], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: List[torch.Tensor] = []

        # Encoder
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder
        for idx in range(0, len(self.ups), 2):
            up = self.ups[idx]
            merge = self.ups[idx + 1]

            skip = skips.pop()
            x = up(x)

            # Handle size mismatch
            if x.shape[2:] != skip.shape[2:]:
                skip = self._crop(skip, x.shape[2:])

            x = torch.cat((skip, x), dim=1)
            x = merge(x)

        return self.final_conv(x)

    @staticmethod
    def _crop(src: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        """Center crop to match target height & width."""
        _, _, h, w = src.shape
        th, tw = target_hw

        dh, dw = h - th, w - tw
        top, left = dh // 2, dw // 2

        return src[:, :, top:top + th, left:left + tw]


# ✅ Quick test
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = UNet(in_channels=1, num_classes=4).to(device)

    dummy = torch.randn(2, 1, 256, 256).to(device)

    with torch.no_grad():
        out = model(dummy)

    print("UNet test successful ✅")
    print("Input shape :", dummy.shape)
    print("Output shape:", out.shape)