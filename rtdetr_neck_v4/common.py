# -*- coding: utf-8 -*-
"""Shared deploy-fusible single-branch building blocks for Neck v4 (NeckO-NeckR)."""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn

__all__ = ["_fuse_conv_bn_to_conv", "ConvBNAct"]


def _autopad(k: Union[int, Tuple[int, int]], p: Optional[Union[int, Tuple[int, int]]] = None):
    if p is not None:
        return p
    return k // 2 if isinstance(k, int) else (k[0] // 2, k[1] // 2)


def _fuse_conv_bn_to_conv(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Losslessly fuse `Conv2d + BatchNorm2d` in float64 precision into a single bias-enabled `Conv2d`."""
    with torch.no_grad():
        device = conv.weight.device
        dtype = conv.weight.dtype

        w = conv.weight.to(torch.float64)
        b_conv = (
            conv.bias.to(torch.float64)
            if conv.bias is not None
            else torch.zeros(conv.out_channels, dtype=torch.float64, device=device)
        )
        mean = bn.running_mean.to(torch.float64)
        var = bn.running_var.to(torch.float64)
        gamma = bn.weight.to(torch.float64)
        beta = bn.bias.to(torch.float64)

        scale = gamma / torch.sqrt(var + float(bn.eps))
        w_fused = w * scale.reshape(-1, 1, 1, 1)
        b_fused = (b_conv - mean) * scale + beta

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
        ).to(device=device, dtype=dtype)
        fused.weight.copy_(w_fused.to(dtype))
        fused.bias.copy_(b_fused.to(dtype))
        fused.requires_grad_(False)
        return fused


class ConvBNAct(nn.Module):
    """
    Hardware-friendly single-branch `Conv2d + BatchNorm2d + SiLU/Identity` with optional
    `zero_bn=True` (`bn.weight=0, bn.bias=0`) for exact t=0 residual identity initialization.
    Collapses into a single `nn.Conv2d(bias=True)` during `switch_to_deploy()`.
    """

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
