# -*- coding: utf-8 -*-
"""Shared deploy-exact building blocks and cached AIFI for Neck v3 (NeckK-NeckN)."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from rtdetr_neck_v2.common import (
    ConvBNAct,
    RepAntiAliasDown,
    _fuse_conv_bn_tensors,
    _fuse_conv_bn_to_conv,
)

__all__ = [
    "ConvBNAct",
    "RepAntiAliasDown",
    "_fuse_conv_bn_tensors",
    "_fuse_conv_bn_to_conv",
    "FastCachedAIFI",
    "IdRepConv",
    "IdRepC3",
]


class FastCachedAIFI(nn.Module):
    """
    Drop-in replacement for Ultralytics `AIFI` preserving exact parameter names/topology while
    building & caching 2D sin-cos position embeddings directly on `x.device` (no CPU H2D sync stall).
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
        self.fused = False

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
        if getattr(self, "fused", False):
            return self
        self._pos_cache = torch.empty(0, device=self._pos_cache.device, dtype=self._pos_cache.dtype)
        self._cached_hw = (-1, -1)
        self.fused = True
        return self

    @staticmethod
    def with_pos_embed(tensor: torch.Tensor, pos: torch.Tensor | None = None) -> torch.Tensor:
        return tensor if pos is None else tensor + pos

    def forward_post(self, src: torch.Tensor, pos: torch.Tensor | None = None) -> torch.Tensor:
        q = k = self.with_pos_embed(src, pos)
        src2 = self.ma(q, k, value=src)[0]
        src = self.norm1(src + self.dropout1(src2))
        src2 = self.fc2(self.dropout(self.act(self.fc1(src))))
        return self.norm2(src + self.dropout2(src2))

    def forward_pre(self, src: torch.Tensor, pos: torch.Tensor | None = None) -> torch.Tensor:
        src2 = self.norm1(src)
        q = k = self.with_pos_embed(src2, pos)
        src2 = self.ma(q, k, value=src2)[0]
        src = src + self.dropout1(src2)
        src2 = self.fc2(self.dropout(self.act(self.fc1(self.norm2(src)))))
        return src + self.dropout2(src2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c, h, w = x.shape[1:]
        pos = self._get_pos(w, h, c, x.device, x.dtype)
        tokens = x.flatten(2).permute(0, 2, 1)
        out = self.forward_pre(tokens, pos=pos) if self.normalize_before else self.forward_post(tokens, pos=pos)
        return out.permute(0, 2, 1).view(-1, c, h, w).contiguous()


class IdRepConv(nn.Module):
    """
    3-branch RepVGG block (`Conv3x3+BN + Conv1x1+BN + Identity_BN -> SiLU`) fixing
    Ultralytics `RepConv`'s `bn=False` omission, collapsing into 1 bias-enabled Conv3x3.
    """

    def __init__(self, c: int, act: bool = True):
        super().__init__()
        self.c = int(c)
        self.conv3x3 = nn.Conv2d(self.c, self.c, 3, 1, 1, bias=False)
        self.bn3x3 = nn.BatchNorm2d(self.c)
        self.conv1x1 = nn.Conv2d(self.c, self.c, 1, 1, 0, bias=False)
        self.bn1x1 = nn.BatchNorm2d(self.c)
        self.bn_id = nn.BatchNorm2d(self.c)
        self.act = nn.SiLU(inplace=False) if act else nn.Identity()
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        with torch.no_grad():
            k3, b3 = _fuse_conv_bn_tensors(self.conv3x3, self.bn3x3)
            k1, b1 = _fuse_conv_bn_tensors(self.conv1x1, self.bn1x1)
            k_eq = k3 + F.pad(k1, [1, 1, 1, 1])

            kid = torch.zeros_like(k3)
            idx = torch.arange(self.c, device=k3.device)
            kid[idx, idx, 1, 1] = 1.0
            std_id = torch.sqrt(self.bn_id.running_var + self.bn_id.eps)
            t_id = (self.bn_id.weight / std_id).reshape(-1, 1, 1, 1)
            b_id = self.bn_id.bias - self.bn_id.running_mean * (self.bn_id.weight / std_id)

            k_eq = k_eq + kid * t_id
            b_eq = b3 + b1 + b_id

            fused = nn.Conv2d(self.c, self.c, 3, 1, 1, bias=True).to(device=k_eq.device, dtype=k_eq.dtype)
            fused.weight.copy_(k_eq)
            fused.bias.copy_(b_eq)
            self.conv3x3 = fused.requires_grad_(False)
            for attr in ("bn3x3", "conv1x1", "bn1x1", "bn_id"):
                if hasattr(self, attr):
                    delattr(self, attr)
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "fused", False):
            return self.act(self.conv3x3(x))
        return self.act(self.bn3x3(self.conv3x3(x)) + self.bn1x1(self.conv1x1(x)) + self.bn_id(x))


class IdRepC3(nn.Module):
    """CSP bottleneck preserving exact native `RepC3` width/depth using `IdRepConv`."""

    def __init__(self, c1: int, c2: int, n: int = 3, e: float = 0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = ConvBNAct(c1, c_, k=1, s=1, act=True)
        self.cv2 = ConvBNAct(c1, c_, k=1, s=1, act=True)
        self.m = nn.Sequential(*[IdRepConv(c_, act=True) for _ in range(int(n))])
        self.cv3 = ConvBNAct(c_, c2, k=1, s=1, act=True) if c_ != c2 else nn.Identity()

    def switch_to_deploy(self):
        self.cv1.switch_to_deploy()
        self.cv2.switch_to_deploy()
        for blk in self.m:
            blk.switch_to_deploy()
        if hasattr(self.cv3, "switch_to_deploy"):
            self.cv3.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))
