# -*- coding: utf-8 -*-
"""
Shared deploy-exact primitives and GPU-cached `AIFI` for `rtdetr_neck_v7` (`NeckN1` - `NeckN4`).
Preserves exact RNG state (`fork_rng`) so `Backbone`, shared `CCFM`, and `RTDETRDecoder`
start from bit-for-bit identical initial weights as `Baseline_R18` and `Imp1_Backbone_HRNetStarFast`.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn

__all__ = [
    "_fuse_conv_bn_tensors",
    "_fuse_conv_bn_to_conv",
    "ConvBNAct",
    "CachedDeviceAIFI",
]


def _autopad(k: Union[int, Tuple[int, int]], p: Optional[Union[int, Tuple[int, int]]] = None):
    if p is not None:
        return p
    return k // 2 if isinstance(k, int) else (k[0] // 2, k[1] // 2)


def _fuse_conv_bn_tensors(
    weight: torch.Tensor,
    bn: nn.BatchNorm2d,
    conv_bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fuse arbitrary conv weight tensor `[C_out, C_in_g, kH, kW]` + `BatchNorm2d` in float64."""
    with torch.no_grad():
        dtype = weight.dtype
        device = weight.device
        w64 = weight.to(torch.float64)
        b64 = (
            conv_bias.to(torch.float64)
            if conv_bias is not None
            else torch.zeros(weight.shape[0], dtype=torch.float64, device=device)
        )
        mean = bn.running_mean.to(torch.float64)
        var = bn.running_var.to(torch.float64)
        gamma = bn.weight.to(torch.float64)
        beta = bn.bias.to(torch.float64)

        scale = gamma / torch.sqrt(var + float(bn.eps))
        w_fused = (w64 * scale.reshape(-1, 1, 1, 1)).to(dtype)
        b_fused = ((b64 - mean) * scale + beta).to(dtype)
        return w_fused, b_fused


def _fuse_conv_bn_to_conv(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    w_f, b_f = _fuse_conv_bn_tensors(conv.weight, bn, conv.bias)
    fused = nn.Conv2d(
        in_channels=conv.in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
        padding_mode=conv.padding_mode,
    ).to(device=w_f.device, dtype=w_f.dtype)
    with torch.no_grad():
        fused.weight.copy_(w_f)
        fused.bias.copy_(b_f)
    return fused.requires_grad_(False)


class ConvBNAct(nn.Module):
    """Single-branch `Conv2d + BatchNorm2d + SiLU/Identity` with optional `zero_bn`."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: Union[int, Tuple[int, int]] = 1,
        s: int = 1,
        p: Optional[Union[int, Tuple[int, int]]] = None,
        g: int = 1,
        act: bool = True,
        zero_bn: bool = False,
    ):
        super().__init__()
        c1, c2, g = int(c1), int(c2), int(g)
        groups = g if (c1 % g == 0 and c2 % g == 0) else 1
        self.conv = nn.Conv2d(
            c1,
            c2,
            kernel_size=k,
            stride=int(s),
            padding=_autopad(k, p),
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(c2)
        if zero_bn:
            nn.init.zeros_(self.bn.weight)
            nn.init.zeros_(self.bn.bias)
        self.act = nn.SiLU(inplace=False) if act else nn.Identity()
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        if hasattr(self, "bn") and isinstance(self.bn, nn.BatchNorm2d):
            self.conv = _fuse_conv_bn_to_conv(self.conv, self.bn)
            delattr(self, "bn")
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "fused", False):
            return self.act(self.conv(x))
        return self.act(self.bn(self.conv(x)))


class CachedDeviceAIFI(nn.Module):
    """
    Bit-exact drop-in replacement for Ultralytics `AIFI`:
      - Identical RNG draw sequence (`ma`, `fc1`, `fc2`, `norm1`, `norm2`) and parameter names;
      - Eliminates per-frame CPU `meshgrid/sin/cos` + synchronous `.to(device)` H2D copy by caching
        2D sin-cos embeddings directly on the target device (`0` extra params, `0` extra GFLOPs, faster `FP32 b1`).
    """

    def __init__(
        self,
        c1: int,
        cm: int = 1024,
        num_heads: int = 8,
        dropout: float = 0.0,
        act: nn.Module = nn.GELU(),
        normalize_before: bool = False,
    ):
        super().__init__()
        self.c1 = int(c1)
        self.ma = nn.MultiheadAttention(self.c1, int(num_heads), dropout=dropout, batch_first=True)
        self.fc1 = nn.Linear(self.c1, int(cm))
        self.fc2 = nn.Linear(int(cm), self.c1)
        self.norm1 = nn.LayerNorm(self.c1)
        self.norm2 = nn.LayerNorm(self.c1)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.act = act
        self.normalize_before = bool(normalize_before)
        self.register_buffer("_pos_cache", torch.empty(0), persistent=False)
        self._cached_hw: Tuple[int, int] = (-1, -1)

    @staticmethod
    def _build_device_2d_sincos(
        w: int, h: int, embed_dim: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        grid_w = torch.arange(int(w), device=device, dtype=torch.float32)
        grid_h = torch.arange(int(h), device=device, dtype=torch.float32)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing="ij")
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, device=device, dtype=torch.float32) / float(pos_dim)
        omega = 1.0 / (10000.0 ** omega)
        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]
        pos = torch.cat([torch.sin(out_w), torch.cos(out_w), torch.sin(out_h), torch.cos(out_h)], dim=1)[None]
        return pos.to(dtype=dtype)

    def _get_pos(self, w: int, h: int, c: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if (
            self._pos_cache.numel() == 0
            or self._cached_hw != (w, h)
            or self._pos_cache.device != device
            or self._pos_cache.dtype != dtype
        ):
            self._pos_cache = self._build_device_2d_sincos(w, h, c, device, dtype)
            self._cached_hw = (w, h)
        return self._pos_cache

    def switch_to_deploy(self):
        self._pos_cache = torch.empty(0, device=self._pos_cache.device, dtype=self._pos_cache.dtype)
        self._cached_hw = (-1, -1)
        return self

    def forward_post(self, src: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        q = k = src + pos
        src2 = self.ma(q, k, value=src)[0]
        src = self.norm1(src + self.dropout1(src2))
        src2 = self.fc2(self.dropout(self.act(self.fc1(src))))
        return self.norm2(src + self.dropout2(src2))

    def forward_pre(self, src: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        src2 = self.norm1(src)
        q = k = src2 + pos
        src2 = self.ma(q, k, value=src2)[0]
        src = src + self.dropout1(src2)
        src2 = self.fc2(self.dropout(self.act(self.fc1(self.norm2(src)))))
        return src + self.dropout2(src2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c, h, w = x.shape[1:]
        pos = self._get_pos(w, h, c, x.device, x.dtype)
        tokens = x.flatten(2).permute(0, 2, 1)
        out = self.forward_pre(tokens, pos) if self.normalize_before else self.forward_post(tokens, pos)
        return out.permute(0, 2, 1).view(-1, c, h, w).contiguous()
