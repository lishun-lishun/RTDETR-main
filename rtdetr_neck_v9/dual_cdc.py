# -*- coding: utf-8 -*-
"""
Scale-Selective Dual-Band Central Difference Convolution (`DualBandCDCRepC3`) for `F3` (`P3`).

Design Motivation from DUT-Anti-UAV Empirical Results:
  - `NeckN2` (`CDCRepCCFM` across all 4 stages with `theta=0.88` on 100% of channels) achieved
    `AP75 = 0.8019 (+0.91%)` and `AP50:95 = 0.7072 (+0.47%)`, winning 9/10 IoU bins (`0.55..0.95`),
    but lost `-0.07%` on `AP50` (`0.9633` vs `0.9640`) and `-0.60%` on `Precision` due to
    suppressing low-frequency foreground energy across all 4 CCFM scales.
  - `DualBandCDCRepConv` is applied ONLY at `F3` (`P3`) and splits output channels into two bands:
      1. Low-pass / full-spectrum band (`c // 2` channels, `theta = 0` fixed): preserves DC object
         energy for faint tiny UAVs to protect `AP50` & `Recall`.
      2. High-pass anisotropic central-difference band (`c - c // 2` channels, `theta = sigmoid(logit)`):
         sharpens sub-pixel boundaries and suppresses uniform sky/cloud background for `AP75 - AP95`.
  - Initialized inside `torch.random.fork_rng` + `ZeroBN` (`t=0` bit-identical to native `RepC3`)
    and collapses 100% losslessly into the single native `3x3 Conv2d` at `switch_to_deploy()`.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from rtdetr_neck_v7.common import _fuse_conv_bn_tensors, _fuse_conv_bn_to_conv

__all__ = ["DualBandCDCRepConv", "DualBandCDCRepC3"]


class DualBandCDCRepConv(nn.Module):
    """
    Native `RepConv(bn=False)` + `ZeroBN` dual-band `3x3` residual branch (`50%` full-spectrum `theta=0`,
    `50%` learnable anisotropic central difference `theta=sigmoid(logit)`).
    Collapses into a single `nn.Conv2d(c, c, 3, 1, 1, bias=True)` at deployment.
    """

    def __init__(self, c: int, init_logit: float = 1.0):
        super().__init__()
        from ultralytics.nn.modules.conv import RepConv

        self.c = int(c)
        self.low_c = self.c // 2
        self.high_c = self.c - self.low_c

        base = RepConv(self.c, self.c, k=3, s=1, p=1, bn=False)
        self.conv1 = base.conv1
        self.conv2 = base.conv2
        self.act = base.act

        center_mask = torch.zeros((1, 1, 3, 3), dtype=torch.float32)
        center_mask[0, 0, 1, 1] = 1.0
        self.register_buffer("center_mask", center_mask, persistent=False)

        with torch.random.fork_rng(devices=[]):
            self.dual_weight = nn.Parameter(torch.empty(self.c, self.c, 3, 3))
            nn.init.kaiming_uniform_(self.dual_weight, a=math.sqrt(5))
            self.cdc_logit = nn.Parameter(torch.full((self.high_c, 1, 1, 1), float(init_logit)))
            self.dual_bn = nn.BatchNorm2d(self.c)
            nn.init.zeros_(self.dual_bn.weight)
            nn.init.zeros_(self.dual_bn.bias)
        self.fused = False

    def _effective_dual_weight(self) -> torch.Tensor:
        if self.high_c == 0:
            return self.dual_weight
        w_low = self.dual_weight[: self.low_c]
        w_high = self.dual_weight[self.low_c :]
        theta = torch.sigmoid(self.cdc_logit.to(dtype=w_high.dtype))
        w_sum = w_high.sum(dim=(2, 3), keepdim=True)
        mask = self.center_mask.to(device=w_high.device, dtype=w_high.dtype)
        w_high_eff = w_high - (theta * w_sum) * mask
        return torch.cat((w_low, w_high_eff), dim=0)

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        with torch.no_grad():
            device = self.conv1.conv.weight.device
            dtype = self.conv1.conv.weight.dtype

            k3, b3 = _fuse_conv_bn_tensors(self.conv1.conv.weight, self.conv1.bn, self.conv1.conv.bias)
            k1, b1 = _fuse_conv_bn_tensors(self.conv2.conv.weight, self.conv2.bn, self.conv2.conv.bias)
            w_dual_eff = self._effective_dual_weight()
            k_dual, b_dual = _fuse_conv_bn_tensors(w_dual_eff, self.dual_bn, None)

            k_eq = k3 + F.pad(k1, [1, 1, 1, 1]) + k_dual
            b_eq = b3 + b1 + b_dual

            deployed = nn.Conv2d(self.c, self.c, kernel_size=3, stride=1, padding=1, bias=True).to(
                device=device, dtype=dtype
            )
            deployed.weight.copy_(k_eq)
            deployed.bias.copy_(b_eq)
            self.conv = deployed.requires_grad_(False)
            for attr in ("conv1", "conv2", "dual_weight", "cdc_logit", "dual_bn", "center_mask"):
                if hasattr(self, attr):
                    delattr(self, attr)
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    convert_to_deploy = switch_to_deploy

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "fused", False):
            return self.act(self.conv(x))
        w_eff = self._effective_dual_weight()
        y_dual = self.dual_bn(F.conv2d(x, w_eff, stride=1, padding=1))
        return self.act(self.conv1(x) + self.conv2(x) + y_dual)


class DualBandCDCRepC3(nn.Module):
    """Drop-in `RepC3` with exact RNG parity and zero-deploy-cost `DualBandCDCRepConv` inner blocks."""

    def __init__(self, c1: int, c2: int, n: int = 3, e: float = 0.5):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv

        c1, c2, n = int(c1), int(c2), int(n)
        c_ = int(c2 * float(e))
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.m = nn.Sequential(*[DualBandCDCRepConv(c_) for _ in range(n)])
        self.cv3 = Conv(c_, c2, 1, 1) if c_ != c2 else nn.Identity()
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        for proj in (self.cv1, self.cv2, self.cv3):
            if hasattr(proj, "bn") and isinstance(proj.bn, nn.BatchNorm2d):
                proj.conv = _fuse_conv_bn_to_conv(proj.conv, proj.bn)
                delattr(proj, "bn")
                proj.forward = proj.forward_fuse
        for blk in self.m:
            blk.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    convert_to_deploy = switch_to_deploy

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))
