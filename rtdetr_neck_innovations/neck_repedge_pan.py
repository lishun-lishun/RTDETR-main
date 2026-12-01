# -*- coding: utf-8 -*-
"""
RepEdgePAN: Hardware-friendly, edge-preserving & anti-aliased PAN Neck for tiny UAV detection.
Strictly avoids PConv slicing, MaxPool downsampling, grid_sample, and Haar transforms.
During `model.fuse()` (`switch_to_deploy()`), `RepEdgeBlock` (5-branch) and
`RepEdgeAntiAliasDown` (2-branch) collapse into standard `nn.Conv2d` layers.
The semantic gate remains active at inference and its cost must be measured.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ConvNormAct, fuse_conv_bn

__all__ = ["RepEdgeBlock", "RepEdgeC3", "RepEdgeAntiAliasDown", "SemGateFuse"]


def _fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d):
    return fuse_conv_bn(conv, bn)


def _fuse_identity_bn(channels: int, bn: nn.BatchNorm2d, device, dtype):
    w = torch.zeros((channels, channels, 3, 3), device=device, dtype=dtype)
    idx = torch.arange(channels, device=device)
    w[idx, idx, 1, 1] = 1.0
    std = (bn.running_var + bn.eps).sqrt()
    t = (bn.weight / std).reshape(-1, 1, 1, 1)
    return w * t, bn.bias - bn.running_mean * bn.weight / std


class RepEdgeBlock(nn.Module):
    """5-branch edge-aware RepVGG block (3x3 + 1x1 + 1x3 + 3x1 + Identity) -> single 3x3 Conv at deploy."""

    def __init__(self, c1: int, c2: int, act=True):
        super().__init__()
        self.c1, self.c2 = int(c1), int(c2)
        self.act = nn.SiLU(inplace=False) if act is True else (act if isinstance(act, nn.Module) else nn.Identity())
        self.conv3x3 = nn.Sequential(nn.Conv2d(self.c1, self.c2, 3, 1, 1, bias=False), nn.BatchNorm2d(self.c2))
        self.conv1x1 = nn.Sequential(nn.Conv2d(self.c1, self.c2, 1, 1, 0, bias=False), nn.BatchNorm2d(self.c2))
        self.conv1x3 = nn.Sequential(nn.Conv2d(self.c1, self.c2, (1, 3), 1, (0, 1), bias=False), nn.BatchNorm2d(self.c2))
        self.conv3x1 = nn.Sequential(nn.Conv2d(self.c1, self.c2, (3, 1), 1, (1, 0), bias=False), nn.BatchNorm2d(self.c2))
        self.bn_id = nn.BatchNorm2d(self.c1) if self.c1 == self.c2 else None
        self.deploy_conv = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy_conv is not None:
            return self.act(self.deploy_conv(x))
        out = self.conv3x3(x) + self.conv1x1(x) + self.conv1x3(x) + self.conv3x1(x)
        if self.bn_id is not None:
            out = out + self.bn_id(x)
        return self.act(out)

    def convert_to_deploy(self):
        if self.deploy_conv is not None:
            return self
        with torch.no_grad():
            w3, b3 = _fuse_conv_bn(self.conv3x3[0], self.conv3x3[1])
            w1, b1 = _fuse_conv_bn(self.conv1x1[0], self.conv1x1[1])
            w13, b13 = _fuse_conv_bn(self.conv1x3[0], self.conv1x3[1])
            w31, b31 = _fuse_conv_bn(self.conv3x1[0], self.conv3x1[1])

            w = w3 + F.pad(w1, [1, 1, 1, 1]) + F.pad(w13, [0, 0, 1, 1]) + F.pad(w31, [1, 1, 0, 0])
            b = b3 + b1 + b13 + b31
            if self.bn_id is not None:
                wid, bid = _fuse_identity_bn(self.c1, self.bn_id, w.device, w.dtype)
                w = w + wid
                b = b + bid

            deployed = nn.Conv2d(self.c1, self.c2, 3, 1, 1, bias=True).to(device=w.device, dtype=w.dtype)
            deployed.weight.copy_(w)
            deployed.bias.copy_(b)
            self.deploy_conv = deployed.requires_grad_(False)
            for attr in ("conv3x3", "conv1x1", "conv1x3", "conv3x1", "bn_id"):
                if hasattr(self, attr):
                    self.__delattr__(attr)
        return self

    switch_to_deploy = convert_to_deploy
    fuse_convs = convert_to_deploy


class RepEdgeC3(nn.Module):
    """Drop-in replacement for RT-DETR RepC3 using RepEdgeBlock (0 extra deploy cost)."""

    def __init__(self, c1: int, c2: int, n: int = 3, e: float = 1.0):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = ConvNormAct(c1, c_, k=1, s=1, act=True)
        self.cv2 = ConvNormAct(c1, c_, k=1, s=1, act=True)
        self.m = nn.Sequential(*[RepEdgeBlock(c_, c_) for _ in range(int(n))])
        self.cv3 = ConvNormAct(c_, c2, k=1, s=1, act=True) if c_ != c2 else nn.Identity()

    def convert_to_deploy(self):
        self.cv1.convert_to_deploy()
        self.cv2.convert_to_deploy()
        for blk in self.m:
            blk.convert_to_deploy()
        if hasattr(self.cv3, "convert_to_deploy"):
            self.cv3.convert_to_deploy()
        return self

    switch_to_deploy = convert_to_deploy
    fuse_convs = convert_to_deploy

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))


class RepEdgeAntiAliasDown(nn.Module):
    """Anti-aliased stride-2 downsample: 3x3 s=2 + AvgPool(2x2,s=2)->1x1 -> single 3x3 s=2 Conv at deploy."""

    def __init__(self, c1: int, c2: int, groups: int = 1, act=True):
        super().__init__()
        self.c1, self.c2 = int(c1), int(c2)
        g = int(groups)
        self.groups = g if (self.c1 % g == 0 and self.c2 % g == 0) else 1
        self.act = nn.SiLU(inplace=False) if act is True else (act if isinstance(act, nn.Module) else nn.Identity())
        self.conv3x3 = nn.Sequential(
            nn.Conv2d(self.c1, self.c2, 3, stride=2, padding=1, groups=self.groups, bias=False),
            nn.BatchNorm2d(self.c2),
        )
        self.avg_branch = nn.Sequential(
            nn.AvgPool2d(kernel_size=2, stride=2, padding=0),
            nn.Conv2d(self.c1, self.c2, 1, stride=1, padding=0, groups=self.groups, bias=False),
            nn.BatchNorm2d(self.c2),
        )
        self.deploy_conv = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pad odd feature maps once for both branches. Without this, stride-2
        # convolution produces ceil(H/2) while AvgPool2d produces floor(H/2).
        h, w = x.shape[-2:]
        if h % 2 or w % 2:
            x = F.pad(x, (0, w % 2, 0, h % 2))
        if self.deploy_conv is not None:
            return self.act(self.deploy_conv(x))
        return self.act(self.conv3x3(x) + self.avg_branch(x))

    def convert_to_deploy(self):
        if self.deploy_conv is not None:
            return self
        with torch.no_grad():
            w3, b3 = _fuse_conv_bn(self.conv3x3[0], self.conv3x3[1])
            w1, b1 = _fuse_conv_bn(self.avg_branch[1], self.avg_branch[2])
            # Exact linear folding of AvgPool2d(2, 2, pad=0) into 3x3(s=2, pad=1) kernel positions [1:3, 1:3]
            w_avg = torch.zeros_like(w3)
            w_avg[:, :, 1:3, 1:3] = w1 * 0.25

            deployed = nn.Conv2d(
                self.c1, self.c2, 3, stride=2, padding=1, groups=self.groups, bias=True
            ).to(device=w3.device, dtype=w3.dtype)
            deployed.weight.copy_(w3 + w_avg)
            deployed.bias.copy_(b3 + b1)
            self.deploy_conv = deployed.requires_grad_(False)
            for attr in ("conv3x3", "avg_branch"):
                if hasattr(self, attr):
                    self.__delattr__(attr)
        return self

    switch_to_deploy = convert_to_deploy
    fuse_convs = convert_to_deploy


# Checkpoints made before this class was renamed still reference this symbol.
RepAntiAliasDown = RepEdgeAntiAliasDown


class SemGateFuse(nn.Module):
    """
    Zero-initialized semantic-gated cross-scale fusion replacing top-down Concat (no grid_sample).
    `alpha` starts at 0 so t=0 output matches `torch.cat([x_high, x_low], dim=1)` bit-for-bit,
    while keeping standard Kaiming weights on `self.gate` so `alpha.grad != 0` immediately on step 0.
    """

    def __init__(self, c_high: int, c_low: int):
        super().__init__()
        self.gate = nn.Conv2d(int(c_high), int(c_low), 1, 1, 0, bias=True)
        nn.init.zeros_(self.gate.bias)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        x_high, x_low = x[0], x[1]
        g = torch.tanh(self.gate(x_high))
        alpha = self.alpha.to(dtype=x_low.dtype)
        x_low_mod = x_low * (1.0 + alpha * g)
        return torch.cat([x_high, x_low_mod], dim=1)
