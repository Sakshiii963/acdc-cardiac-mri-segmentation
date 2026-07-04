"""
Ret-UNet: U-Net encoder–decoder with Ret blocks in bottleneck + deep supervision
"""

from __future__ import annotations
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ret_block import RetBlock
from .unet import DoubleConv


class RetUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 4,  # ✅ FIXED (ACDC)
        features: Tuple[int, ...] = (64, 128, 256, 512),
        img_size: int = 256,
        ret_max_hw: int = 32,
        ret_dim: Optional[int] = None,
        ret_heads: int = 4,
        ret_gamma: float = 0.9,
        ret_distance: str = "euclidean",
        max_ret_tokens: int = 1024,
        deep_supervision: bool = False,
    ) -> None:
        super().__init__()

        self.features = features
        self.depth = len(features)
        self.num_classes = num_classes
        self.ret_max_hw = ret_max_hw
        self.deep_supervision = deep_supervision

        # ---------------- ENCODER ----------------
        self.downs = nn.ModuleList()
        ch = in_channels
        for out_ch in features:
            self.downs.append(DoubleConv(ch, out_ch))
            ch = out_ch

        # ---------------- BOTTLENECK ----------------
        bot_in = features[-1]
        bot_out = bot_in * 2

        self.bottleneck_conv = DoubleConv(bot_in, bot_out)

        # ✅ OPTIONAL DROPOUT
        self.dropout = nn.Dropout2d(0.3)

        spatial_bot = img_size // (2**self.depth)
        use_ret_bot = spatial_bot <= ret_max_hw and spatial_bot * spatial_bot <= max_ret_tokens

        self.bottleneck_rets = nn.ModuleList(
            [
                rb
                for rb in (
                    _maybe_ret(bot_out, ret_dim, ret_heads, ret_gamma, ret_distance, max_ret_tokens, use_ret_bot),
                    _maybe_ret(bot_out, ret_dim, ret_heads, ret_gamma, ret_distance, max_ret_tokens, use_ret_bot),
                )
                if rb is not None
            ]
        )

        # ---------------- DECODER ----------------
        self.ups = nn.ModuleList()
        rev = list(reversed(features))
        dec_ch = bot_out

        for skip_ch in rev:
            self.ups.append(nn.ConvTranspose2d(dec_ch, skip_ch, kernel_size=2, stride=2))
            self.ups.append(DoubleConv(skip_ch * 2, skip_ch))
            dec_ch = skip_ch

        self.final_conv = nn.Conv2d(features[0], num_classes, kernel_size=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # ---------------- DEEP SUPERVISION ----------------
        if deep_supervision:
            self.aux_heads = nn.ModuleList(
                [nn.Conv2d(c, num_classes, kernel_size=1) for c in rev[:-1]]
            )
        else:
            self.aux_heads = None

        # ✅ Weight Initialization
        self._init_weights()

    # ---------------- FORWARD ----------------
    def forward(
        self, x: torch.Tensor, deep_supervision: Optional[bool] = None
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:

        ds = self.deep_supervision if deep_supervision is None else deep_supervision

        skips: List[torch.Tensor] = []

        # Encoder
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)

        # Bottleneck
        x = self.bottleneck_conv(x)
        x = self.dropout(x)

        h, w = x.shape[2], x.shape[3]

        # ✅ SAFE RetBlock execution
        for rb in self.bottleneck_rets:
            if rb is not None and max(h, w) <= self.ret_max_hw and h * w <= rb.max_tokens:
                x = rb(x)

        # Decoder
        aux_logits: List[torch.Tensor] = []
        dec_idx = 0

        for idx in range(0, len(self.ups), 2):
            up = self.ups[idx]
            merge = self.ups[idx + 1]

            skip = skips.pop()
            x = up(x)

            if x.shape[2:] != skip.shape[2:]:
                skip = self._crop(skip, x.shape[2:])

            x = torch.cat((skip, x), dim=1)
            x = merge(x)

            # ✅ SAFE deep supervision
            if ds and self.aux_heads is not None:
                if dec_idx < len(self.aux_heads):
                    aux_logits.append(self.aux_heads[dec_idx](x))

            dec_idx += 1

        main = self.final_conv(x)

        if ds:
            return main, aux_logits

        return main

    # ---------------- CROP ----------------
    @staticmethod
    def _crop(src: torch.Tensor, target_hw: Tuple[int, ...]) -> torch.Tensor:
        _, _, h, w = src.shape
        th, tw = target_hw

        dh, dw = h - th, w - tw
        top, left = dh // 2, dw // 2

        return src[:, :, top : top + th, left : left + tw]

    # ---------------- INIT ----------------
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)


# ---------------- HELPER ----------------
def _maybe_ret(
    channels,
    ret_dim,
    heads,
    gamma,
    distance,
    max_tokens,
    enabled,
):
    if not enabled:
        return None

    dim = ret_dim if ret_dim is not None else min(channels, 256)

    return RetBlock(
        channels=channels,
        dim=dim,
        num_heads=heads,
        gamma=gamma,
        max_tokens=max_tokens,
        distance=distance,
    )


# ---------------- DEEP SUP LOSS ----------------
def deep_supervision_loss(
    main_logits,
    aux_logits,
    target,
    loss_fn,
    weights=None,
):
    if weights is None:
        weights = [1.0] * (len(aux_logits) + 1)

    total = weights[0] * loss_fn(main_logits, target)

    for i, ax in enumerate(aux_logits):
        up = F.interpolate(ax, size=target.shape[-2:], mode="bilinear", align_corners=False)
        total += weights[i + 1] * loss_fn(up, target)

    return total


# ---------------- TEST ----------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = RetUNet(in_channels=1, num_classes=4, deep_supervision=True).to(device)

    x = torch.randn(1, 1, 256, 256).to(device)

    with torch.no_grad():
        main, aux = model(x, deep_supervision=True)

    print("Main:", main.shape)
    print("Aux:", [a.shape for a in aux])