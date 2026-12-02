# -*- coding: utf-8 -*-
"""
NeckN2 (`CDCRepCCFM`): Zero-Deploy-Cost Anisotropic Central Difference Convolution Reparameterized CCFM.
  - Fixes `NeckP` (`DoGStarCCFM`), where cascaded `5x5` isotropic box-pooling caused boundary halo
    ringing (`mAP75 -0.29%`, Val `AP80 -1.98%`) and +9.2% inference latency:
      1. Strictly `3x3` compact support (zero `5x5` Mexican-hat side-lobe bloat!).
      2. Learns full directional/anisotropic `3x3` small-target edge/spot kernels with automatic
         per-channel DC background subtraction at center tap `(1, 1)` (`theta = sigmoid(logit)`),
         suppressing uniform cloud/sky clutter to protect `Precision`.
      3. Initialized inside `fork_rng` + `ZeroBN` (`t=0` bit-identical to `Baseline_R18`) and folds
         100% into the single native `RepConv` `3x3` weight at deploy (`+0.00M / +0.00G / +0.00ms`).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import _fuse_conv_bn_tensors, _fuse_conv_bn_to_conv

__all__ = ["CDCRepConv", "CDCRepC3"]


class CDCRepConv(nn.Module):
    """
    Native `RepConv(bn=False)` + `ZeroBN`-gated learnable `3x3` Central Difference Convolution branch.
    Collapses into a single `nn.Conv2d(c, c, 3, 1, 1, bias=True)` at `switch_to_deploy()`.
    """

    def __init__(self, c: int):
        super().__init__()
        from ultralytics.nn.modules.conv import RepConv

        self.c = int(c)
        base = RepConv(self.c, self.c, k=3, s=1, p=1, bn=False)
        self.conv1 = base.conv1
        self.conv2 = base.conv2
        self.act = base.act

        center_mask = torch.zeros((1, 1, 3, 3), dtype=torch.float32)
        center_mask[0, 0, 1, 1] = 1.0
        self.register_buffer("center_mask", center_mask, persistent=False)

        with torch.random.fork_rng(devices=[]):
            self.cdc_weight = nn.Parameter(torch.empty(self.c, self.c, 3, 3))
            nn.init.kaiming_uniform_(self.cdc_weight, a=math.sqrt(5))
            self.cdc_logit = nn.Parameter(torch.full((self.c, 1, 1, 1), 2.0))
            self.cdc_bn = nn.BatchNorm2d(self.c)
            nn.init.zeros_(self.cdc_bn.weight)
            nn.init.zeros_(self.cdc_bn.bias)
        self.fused = False

    def _effective_cdc_weight(self) -> torch.Tensor:
        theta = torch.sigmoid(self.cdc_logit.to(dtype=self.cdc_weight.dtype))
        w_sum = self.cdc_weight.sum(dim=(2, 3), keepdim=True)
        mask = self.center_mask.to(device=self.cdc_weight.device, dtype=self.cdc_weight.dtype)
        return self.cdc_weight - (theta * w_sum) * mask

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        with torch.no_grad():
            device = self.conv1.conv.weight.device
            dtype = self.conv1.conv.weight.dtype

            k3, b3 = _fuse_conv_bn_tensors(self.conv1.conv.weight, self.conv1.bn, self.conv1.conv.bias)
            k1, b1 = _fuse_conv_bn_tensors(self.conv2.conv.weight, self.conv2.bn, self.conv2.conv.bias)
            w_cdc_eff = self._effective_cdc_weight()
            k_cdc, b_cdc = _fuse_conv_bn_tensors(w_cdc_eff, self.cdc_bn, None)

            k_eq = k3 + F.pad(k1, [1, 1, 1, 1]) + k_cdc
            b_eq = b3 + b1 + b_cdc

            deployed = nn.Conv2d(self.c, self.c, kernel_size=3, stride=1, padding=1, bias=True).to(
                device=device, dtype=dtype
            )
            deployed.weight.copy_(k_eq)
            deployed.bias.copy_(b_eq)
            self.conv = deployed.requires_grad_(False)
            for attr in ("conv1", "conv2", "cdc_weight", "cdc_logit", "cdc_bn", "center_mask"):
                if hasattr(self, attr):
                    delattr(self, attr)
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "fused", False):
            return self.act(self.conv(x))
        w_eff = self._effective_cdc_weight()
        y_cdc = self.cdc_bn(F.conv2d(x, w_eff, stride=1, padding=1))
        return self.act(self.conv1(x) + self.conv2(x) + y_cdc)


class CDCRepC3(nn.Module):
    """Drop-in `RepC3` with exact RNG parity and zero-deploy-cost `CDCRepConv` blocks."""

    def __init__(self, c1: int, c2: int, n: int = 3, e: float = 0.5):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv

        c1, c2, n = int(c1), int(c2), int(n)
        c_ = int(c2 * float(e))
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.m = nn.Sequential(*[CDCRepConv(c_) for _ in range(n)])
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))
