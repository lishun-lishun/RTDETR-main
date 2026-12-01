# -*- coding: utf-8 -*-
"""NeckL: Lossless Space-to-Depth Peak Downsampling + PKI Strip RepC3 (`SPDPeakPAN`)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ConvBNAct, _fuse_conv_bn_tensors

__all__ = ["SPDPeakDown", "PKIRepBlock", "PKIAsymRepC3"]


class SPDPeakDown(nn.Module):
    """
    Lossless Space-to-Depth + Mixed Peak/Average Dual-Path Downsampler (`s=2`):
      - SPD path retains every spatial pixel without strided aliasing (`c_spd = max(c2//4, 16)`)
      - Peak+Avg path preserves single-pixel tiny UAV peak responses alongside anti-aliased smoothing.
    """

    def __init__(self, c1: int, c2: int):
        super().__init__()
        c_spd = max(int(c2) // 4, 16)
        c_half = int(c2) // 2
        self.pre_spd = ConvBNAct(int(c1), c_spd, k=1, act=True)
        self.post_spd = ConvBNAct(c_spd * 4, c_half, k=1, act=True)
        self.post_peak = ConvBNAct(int(c1), int(c2) - c_half, k=1, act=True)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        self.pre_spd.switch_to_deploy()
        self.post_spd.switch_to_deploy()
        self.post_peak.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pre_spd(x)
        z_spd = torch.cat(
            [z[..., 0::2, 0::2], z[..., 0::2, 1::2], z[..., 1::2, 0::2], z[..., 1::2, 1::2]],
            dim=1,
        )
        y_spd = self.post_spd(z_spd)
        p = 0.5 * (F.max_pool2d(x, kernel_size=2, stride=2) + F.avg_pool2d(x, kernel_size=2, stride=2))
        y_peak = self.post_peak(p)
        return torch.cat([y_spd, y_peak], dim=1)


class PKIRepBlock(nn.Module):
    """
    Poly-Kernel Inception Reparameterized Block:
      Train : 5-branch dense 3x3 Rep core (3x3 + 1x3 + 3x1 + 1x1 + id)
            + zero-init gamma_dw * 3-branch DW 5x5 strip context (5x5 + 1x5 + 5x1, groups=c)
      Deploy: Single dense Conv3x3 + Single depthwise Conv5x5 -> SiLU.
    """

    def __init__(self, c: int):
        super().__init__()
        self.c = int(c)
        # 5-branch dense 3x3 core
        self.conv3x3 = nn.Conv2d(self.c, self.c, 3, 1, 1, bias=False)
        self.bn3x3 = nn.BatchNorm2d(self.c)
        self.conv1x3 = nn.Conv2d(self.c, self.c, (1, 3), 1, (0, 1), bias=False)
        self.bn1x3 = nn.BatchNorm2d(self.c)
        self.conv3x1 = nn.Conv2d(self.c, self.c, (3, 1), 1, (1, 0), bias=False)
        self.bn3x1 = nn.BatchNorm2d(self.c)
        self.conv1x1 = nn.Conv2d(self.c, self.c, 1, 1, 0, bias=False)
        self.bn1x1 = nn.BatchNorm2d(self.c)
        self.bn_id = nn.BatchNorm2d(self.c)

        # 3-branch depthwise strip context (zero-initialized gate so t=0 matches dense 3x3 core)
        self.dw5x5 = nn.Conv2d(self.c, self.c, 5, 1, 2, groups=self.c, bias=False)
        self.bn_dw55 = nn.BatchNorm2d(self.c)
        self.dw1x5 = nn.Conv2d(self.c, self.c, (1, 5), 1, (0, 2), groups=self.c, bias=False)
        self.bn_dw15 = nn.BatchNorm2d(self.c)
        self.dw5x1 = nn.Conv2d(self.c, self.c, (5, 1), 1, (2, 0), groups=self.c, bias=False)
        self.bn_dw51 = nn.BatchNorm2d(self.c)
        self.gamma_dw = nn.Parameter(torch.zeros(1, self.c, 1, 1))

        self.act = nn.SiLU(inplace=False)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        with torch.no_grad():
            # 1. Collapse 5-branch dense 3x3 core
            k33, b33 = _fuse_conv_bn_tensors(self.conv3x3, self.bn3x3)
            k13, b13 = _fuse_conv_bn_tensors(self.conv1x3, self.bn1x3)
            k31, b31 = _fuse_conv_bn_tensors(self.conv3x1, self.bn3x1)
            k11, b11 = _fuse_conv_bn_tensors(self.conv1x1, self.bn1x1)

            kid = torch.zeros_like(k33)
            idx = torch.arange(self.c, device=k33.device)
            kid[idx, idx, 1, 1] = 1.0
            std_id = torch.sqrt(self.bn_id.running_var + self.bn_id.eps)
            t_id = (self.bn_id.weight / std_id).reshape(-1, 1, 1, 1)
            b_id = self.bn_id.bias - self.bn_id.running_mean * (self.bn_id.weight / std_id)

            k_dense = (
                k33
                + F.pad(k13, [0, 0, 1, 1])
                + F.pad(k31, [1, 1, 0, 0])
                + F.pad(k11, [1, 1, 1, 1])
                + kid * t_id
            )
            b_dense = b33 + b13 + b31 + b11 + b_id

            fused_dense = nn.Conv2d(self.c, self.c, 3, 1, 1, bias=True).to(
                device=k_dense.device, dtype=k_dense.dtype
            )
            fused_dense.weight.copy_(k_dense)
            fused_dense.bias.copy_(b_dense)
            self.conv3x3 = fused_dense.requires_grad_(False)

            # 2. Collapse 3-branch depthwise 5x5 strip context with gamma_dw absorbed
            k55, b55 = _fuse_conv_bn_tensors(self.dw5x5, self.bn_dw55, extra_scale=self.gamma_dw)
            k15, b15 = _fuse_conv_bn_tensors(self.dw1x5, self.bn_dw15, extra_scale=self.gamma_dw)
            k51, b51 = _fuse_conv_bn_tensors(self.dw5x1, self.bn_dw51, extra_scale=self.gamma_dw)

            k_dw = k55 + F.pad(k15, [0, 0, 2, 2]) + F.pad(k51, [2, 2, 0, 0])
            b_dw = b55 + b15 + b51
            fused_dw = nn.Conv2d(self.c, self.c, 5, 1, 2, groups=self.c, bias=True).to(
                device=k_dw.device, dtype=k_dw.dtype
            )
            fused_dw.weight.copy_(k_dw)
            fused_dw.bias.copy_(b_dw)
            self.dw5x5 = fused_dw.requires_grad_(False)

            for attr in (
                "bn3x3",
                "conv1x3",
                "bn1x3",
                "conv3x1",
                "bn3x1",
                "conv1x1",
                "bn1x1",
                "bn_id",
                "bn_dw55",
                "dw1x5",
                "bn_dw15",
                "dw5x1",
                "bn_dw51",
                "gamma_dw",
            ):
                if hasattr(self, attr):
                    delattr(self, attr)
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "fused", False):
            return self.act(self.conv3x3(x) + self.dw5x5(x))
        dense_out = (
            self.bn3x3(self.conv3x3(x))
            + self.bn1x3(self.conv1x3(x))
            + self.bn3x1(self.conv3x1(x))
            + self.bn1x1(self.conv1x1(x))
            + self.bn_id(x)
        )
        dw_out = self.gamma_dw * (
            self.bn_dw55(self.dw5x5(x))
            + self.bn_dw15(self.dw1x5(x))
            + self.bn_dw51(self.dw5x1(x))
        )
        return self.act(dense_out + dw_out)


class PKIAsymRepC3(nn.Module):
    """CSP bottleneck stacking `PKIRepBlock` at full native width and depth."""

    def __init__(self, c1: int, c2: int, n: int = 3, e: float = 0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = ConvBNAct(c1, c_, k=1, s=1, act=True)
        self.cv2 = ConvBNAct(c1, c_, k=1, s=1, act=True)
        self.m = nn.Sequential(*[PKIRepBlock(c_) for _ in range(int(n))])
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
