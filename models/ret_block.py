"""
Ret-style blocks: depthwise local context + 2D self-retention with Euclidean distance decay.

Inspired by RetNet-style self-retention: attention weights are computed from
QK^T, normalized with softmax, and modulated by an explicit 2D distance prior.

Self-retention is intended for **small** H×W (e.g. ≤32×32) to keep O(N²) memory manageable.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_distance_decay(
    height: int,
    width: int,
    gamma: float,
    device: torch.device,
    dtype: torch.dtype,
    metric: str = "euclidean",
) -> torch.Tensor:
    """
    D[i, j] = γ ** distance(x_i, x_j) for row-major flattened indices.
    Shape [N, N] with N = H * W.
    """
    ys = torch.arange(height, device=device, dtype=torch.float32)
    xs = torch.arange(width, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    flat_y = grid_y.reshape(-1)
    flat_x = grid_x.reshape(-1)
    if metric == "manhattan":
        dist = (flat_y.unsqueeze(0) - flat_y.unsqueeze(1)).abs() + (flat_x.unsqueeze(0) - flat_x.unsqueeze(1)).abs()
    elif metric == "euclidean":
        dy = flat_y.unsqueeze(0) - flat_y.unsqueeze(1)
        dx = flat_x.unsqueeze(0) - flat_x.unsqueeze(1)
        dist = torch.sqrt(dy * dy + dx * dx)
    else:
        raise ValueError(f"Unsupported distance metric: {metric}")
    d = (gamma ** dist).to(dtype=dtype)
    return d


class DepthwiseLocal(nn.Module):
    """Depthwise 3×3 conv + pointwise 1×1 (local context before global mixing)."""

    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.dw = nn.Conv2d(channels, channels, kernel_size, padding=pad, groups=channels, bias=False)
        self.pw = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.pw(self.dw(x))))


class SelfRetention2D(nn.Module):
    """
    Multi-head parallel retention on a 2D token grid.

    Q, K, V are linear projections of per-token features; attention weights are
    normalized with softmax and then modulated by a fixed 2D distance prior.
    Output is projected back to ``dim`` and residual-friendly.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        gamma: float = 0.9,
        dropout: float = 0.0,
        distance: str = "euclidean",
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.gamma = gamma
        self.distance = distance

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

        self._cached: Optional[Tuple[int, int, str, torch.device, torch.dtype, torch.Tensor]] = None

    def _get_decay(
        self, h: int, w: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        key = (h, w, self.distance, device, dtype)
        if self._cached is not None and self._cached[:5] == key[:5]:
            return self._cached[5]
        d = _build_distance_decay(h, w, self.gamma, device, dtype, metric=self.distance)
        self._cached = (h, w, self.distance, device, dtype, d)
        return d

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """
        x: [B, N, dim] with N = H * W; h, w recover 2D decay.
        """
        b, n, d = x.shape
        if n != h * w:
            raise ValueError("Sequence length must equal h * w")

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # [B, heads, N, head_dim]
        q = q.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)

        # R: [B, heads, N, N]
        r = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        r = F.softmax(r, dim=-1)
        decay = self._get_decay(h, w, device=x.device, dtype=x.dtype)
        r = r * decay.unsqueeze(0).unsqueeze(0)

        out = torch.matmul(r, v)
        out = out.transpose(1, 2).contiguous().view(b, n, d)
        out = self.out_proj(out)
        return self.dropout(out)


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_mult: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        hid = dim * hidden_mult
        self.net = nn.Sequential(
            nn.Linear(dim, hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RetBlock(nn.Module):
    """
    One Ret block:
      1) Depthwise local enhancement + residual
      2) Project channels -> dim, flatten, Self-Retention + LayerNorm + FFN + LayerNorm
      3) Project dim -> channels, reshape, add residual to input

    Use only when H * W is modest (see ``max_tokens``).
    """

    def __init__(
        self,
        channels: int,
        dim: int,
        num_heads: int = 4,
        gamma: float = 0.9,
        max_tokens: int = 1024,
        dropout: float = 0.0,
        distance: str = "euclidean",
    ) -> None:
        super().__init__()
        self.channels = channels
        self.dim = dim
        self.max_tokens = max_tokens

        self.local = DepthwiseLocal(channels)
        self.in_proj = nn.Conv2d(channels, dim, kernel_size=1, bias=False)
        self.norm1 = nn.LayerNorm(dim)
        self.retention = SelfRetention2D(
            dim,
            num_heads=num_heads,
            gamma=gamma,
            dropout=dropout,
            distance=distance,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, hidden_mult=4, dropout=dropout)
        self.out_proj = nn.Conv2d(dim, channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        if n > self.max_tokens:
            raise ValueError(
                f"RetBlock: H*W={n} exceeds max_tokens={self.max_tokens}. "
                "Apply this block only on downsampled feature maps."
            )

        x0 = x
        x_loc = self.local(x0) + x0

        t = self.in_proj(x_loc)
        t = t.flatten(2).transpose(1, 2)

        t = t + self.retention(self.norm1(t), h, w)
        t = t + self.ffn(self.norm2(t))

        t = t.transpose(1, 2).view(b, self.dim, h, w)
        out = self.out_proj(t)
        return out + x_loc
