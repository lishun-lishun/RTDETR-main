# -*- coding: utf-8 -*-
"""Shared deploy-exact operators and position-cached AIFI for Neck v2 (NeckF-NeckJ)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "_fuse_conv_bn_tensors",
    "_fuse_conv_bn_to_conv",
    "ConvBNAct",
    "CachedFlashAIFI",
    "RepAntiAliasDown",
    "RepIdentityBlock",
    "RepIdentityStage",
]


def _fuse_conv_bn_tensors(
    conv: nn.Conv2d, bn: nn.BatchNorm2d, extra_scale: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact fused (weight, bias) for Conv2d + BatchNorm2d, with optional static per-channel scale."""
    std = torch.sqrt(bn.running_var + bn.eps)
    t = (bn.weight / std).reshape(-1, 1, 1, 1)
    if extra_scale is not None:
        t = t * extra_scale.reshape(-1, 1, 1, 1)
    b_conv = torch.zeros_like(bn.running_mean) if conv.bias is None else conv.bias
    bias = (b_conv - bn.running_mean) * (bn.weight / std) + bn.bias
    if extra_scale is not None:
        bias = bias * extra_scale.reshape(-1)
    return conv.weight * t, bias


def _fuse_conv_bn_to_conv(
    conv: nn.Conv2d, bn: nn.BatchNorm2d, extra_scale: Optional[torch.Tensor] = None
) -> nn.Conv2d:
    """Fold Conv2d + BatchNorm2d into a bias-enabled Conv2d with exact numerical equivalence."""
    fused = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    ).to(device=conv.weight.device, dtype=conv.weight.dtype)
    with torch.no_grad():
        w, b = _fuse_conv_bn_tensors(conv, bn, extra_scale=extra_scale)
        fused.weight.copy_(w)
        fused.bias.copy_(b)
    return fused.requires_grad_(False)


class ConvBNAct(nn.Module):
    """Idempotent Conv2d + BatchNorm2d + SiLU with exact BN-deletion deploy fusion."""

    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1, p: Optional[int] = None, g: int = 1, act: bool = True):
        super().__init__()
        p = k // 2 if p is None else p
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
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
        if getattr(self, "fused", False) or not hasattr(self, "bn"):
            return self.act(self.conv(x))
        return self.act(self.bn(self.conv(x)))


class CachedFlashAIFI(nn.Module):
    """
    Fixes native AIFI's per-forward CPU sin-cos position embedding construction + H2D sync stall.
    Stores the 2D sin-cos embedding in a non-persistent buffer keyed by `(w, h, device, dtype)`
    so `.to()`, `.half()`, `copy.deepcopy()` (`ModelEMA`), and `pickle` (`save_model`) remain safe.
    """

    def __init__(self, c1: int, cm: int = 384, num_heads: int = 4):
        super().__init__()
        self.c1 = int(c1)
        self.cm = int(cm)
        self.num_heads = int(num_heads)
        assert self.c1 % self.num_heads == 0 and self.c1 % 4 == 0
        self.qkv = nn.Linear(self.c1, 3 * self.c1)
        self.proj = nn.Linear(self.c1, self.c1)
        self.norm1 = nn.LayerNorm(self.c1)
        self.fc1 = nn.Linear(self.c1, self.cm)
        self.fc2 = nn.Linear(self.cm, self.c1)
        self.norm2 = nn.LayerNorm(self.c1)
        self.act = nn.GELU()
        self.register_buffer("_pos_buf", torch.empty(0), persistent=False)
        self._cached_hw: Tuple[int, int] = (-1, -1)
        self.fused = False

    @staticmethod
    def _build_2d_sincos(w: int, h: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        gw = torch.arange(w, device=device, dtype=torch.float32)
        gh = torch.arange(h, device=device, dtype=torch.float32)
        gw, gh = torch.meshgrid(gw, gh, indexing="ij")
        pos_dim = dim // 4
        omega = torch.arange(pos_dim, device=device, dtype=torch.float32) / pos_dim
        omega = 1.0 / (10000.0 ** omega)
        out_w = gw.flatten()[..., None] @ omega[None]
        out_h = gh.flatten()[..., None] @ omega[None]
        pos = torch.cat([torch.sin(out_w), torch.cos(out_w), torch.sin(out_h), torch.cos(out_h)], dim=1)[None]
        return pos.to(dtype=dtype)

    def _get_pos(self, w: int, h: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if (
            self._pos_buf.numel() == 0
            or self._cached_hw != (w, h)
            or self._pos_buf.device != device
            or self._pos_buf.dtype != dtype
        ):
            self._pos_buf = self._build_2d_sincos(w, h, self.c1, device, dtype)
            self._cached_hw = (w, h)
        return self._pos_buf

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        self._pos_buf = torch.empty(0, device=self._pos_buf.device, dtype=self._pos_buf.dtype)
        self._cached_hw = (-1, -1)
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        src = x.flatten(2).transpose(1, 2)
        pos = self._get_pos(w, h, x.device, x.dtype)
        qkv = self.qkv(src).view(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        pos_qk = F.linear(pos, self.qkv.weight[: 2 * c], None).view(1, n, 2, self.num_heads, c // self.num_heads)
        q = q + pos_qk[:, :, 0].transpose(1, 2)
        k = k + pos_qk[:, :, 1].transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).reshape(b, n, c)
        src = self.norm1(src + self.proj(attn_out))
        src = self.norm2(src + self.fc2(self.act(self.fc1(src))))
        return src.transpose(1, 2).reshape(b, c, h, w).contiguous()


class RepAntiAliasDown(nn.Module):
    """
    3-branch anti-aliased downsampler during training:
      1) Conv3x3(s=2, p=1) + BN
      2) AvgPool2d(2, 2) -> Conv1x1 + BN  (maps to 2x2 sub-kernel (1:3, 1:3) of 3x3 p=1 s=2)
      3) Conv1x1(s=2, p=0) + BN           (maps to center (1, 1) of 3x3 p=1 s=2)
    Collapses with FP64 equivalence into one nn.Conv2d(c1, c2, 3, 2, 1, groups=g, bias=True).
    """

    def __init__(self, c1: int, c2: int, groups: int = 1, act: bool = True):
        super().__init__()
        self.c1 = int(c1)
        self.c2 = int(c2)
        g = int(groups)
        self.groups = g if (self.c1 % g == 0 and self.c2 % g == 0) else 1
        self.conv3x3 = nn.Conv2d(self.c1, self.c2, 3, stride=2, padding=1, groups=self.groups, bias=False)
        self.bn3x3 = nn.BatchNorm2d(self.c2)
        self.pool_conv1x1 = nn.Conv2d(self.c1, self.c2, 1, stride=1, padding=0, groups=self.groups, bias=False)
        self.pool_bn = nn.BatchNorm2d(self.c2)
        self.conv1x1 = nn.Conv2d(self.c1, self.c2, 1, stride=2, padding=0, groups=self.groups, bias=False)
        self.bn1x1 = nn.BatchNorm2d(self.c2)
        self.act = nn.SiLU(inplace=False) if act else nn.Identity()
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        with torch.no_grad():
            k3, b3 = _fuse_conv_bn_tensors(self.conv3x3, self.bn3x3)
            kp, bp = _fuse_conv_bn_tensors(self.pool_conv1x1, self.pool_bn)
            k1, b1 = _fuse_conv_bn_tensors(self.conv1x1, self.bn1x1)

            k_eq = k3.clone()
            k_eq[:, :, 1:3, 1:3] += 0.25 * kp
            k_eq[:, :, 1:2, 1:2] += k1
            b_eq = b3 + bp + b1

            fused = nn.Conv2d(
                self.c1, self.c2, kernel_size=3, stride=2, padding=1, groups=self.groups, bias=True
            ).to(device=k_eq.device, dtype=k_eq.dtype)
            fused.weight.copy_(k_eq)
            fused.bias.copy_(b_eq)
            self.conv3x3 = fused.requires_grad_(False)
            for attr in ("bn3x3", "pool_conv1x1", "pool_bn", "conv1x1", "bn1x1"):
                if hasattr(self, attr):
                    delattr(self, attr)
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "fused", False):
            return self.act(self.conv3x3(x))
        y3 = self.bn3x3(self.conv3x3(x))
        yp = self.pool_bn(self.pool_conv1x1(F.avg_pool2d(x, kernel_size=2, stride=2)))
        y1 = self.bn1x1(self.conv1x1(x))
        return self.act(y3 + yp + y1)


class RepIdentityBlock(nn.Module):
    """
    Training: Conv3x3(g)+BN + Conv1x1(g)+BN + Identity_BN -> SiLU (or Identity).
    Deploy  : Single nn.Conv2d(c, c, 3, 1, 1, groups=g, bias=True) -> SiLU (or Identity).
    """

    def __init__(self, c: int, groups: int = 1, act: bool = True):
        super().__init__()
        self.c = int(c)
        g = int(groups)
        self.groups = g if (self.c % g == 0) else 1
        self.conv3x3 = nn.Conv2d(self.c, self.c, 3, 1, 1, groups=self.groups, bias=False)
        self.bn3x3 = nn.BatchNorm2d(self.c)
        self.conv1x1 = nn.Conv2d(self.c, self.c, 1, 1, 0, groups=self.groups, bias=False)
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

            c_in_g = self.c // self.groups
            kid = torch.zeros_like(k3)
            for i in range(self.c):
                kid[i, i % c_in_g, 1, 1] = 1.0
            std_id = torch.sqrt(self.bn_id.running_var + self.bn_id.eps)
            t_id = (self.bn_id.weight / std_id).reshape(-1, 1, 1, 1)
            k_eq = k_eq + kid * t_id
            b_id = self.bn_id.bias - self.bn_id.running_mean * self.bn_id.weight / std_id
            b_eq = b3 + b1 + b_id

            fused = nn.Conv2d(self.c, self.c, 3, 1, 1, groups=self.groups, bias=True).to(
                device=k_eq.device, dtype=k_eq.dtype
            )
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


class RepIdentityStage(nn.Module):
    """RepIdentityBlock(c1, groups) followed by ConvBNAct(c1, c2, 1) for channel projection/group mixing."""

    def __init__(self, c1: int, c2: int, groups: int = 1):
        super().__init__()
        self.rep = RepIdentityBlock(c1, groups=groups, act=True)
        self.pw = ConvBNAct(c1, c2, k=1, act=True) if (c1 != c2 or groups > 1) else nn.Identity()

    def switch_to_deploy(self):
        self.rep.switch_to_deploy()
        if hasattr(self.pw, "switch_to_deploy"):
            self.pw.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.rep(x))
