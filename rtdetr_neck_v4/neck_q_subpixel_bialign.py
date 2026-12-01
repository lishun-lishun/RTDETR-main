# -*- coding: utf-8 -*-
"""
NeckQ: Peak-Preserving Sub-Pixel Quadrant Upsampling & Lossless SPD Bidirectional Alignment (`SubPixelBiAlign`).
  - Keeps all native `RepC3`, `Conv(3,2)`, `Concat`, and `AIFI` blocks 100% intact.
  - `NearestSubPixelUpsample`: Preserves 100% isolated tiny-UAV peak amplitude via `nearest` 2x base
    while learning low-res -> `PixelShuffle(2)` sub-pixel quadrant phase corrections (zero `grid_sample`,
    exact `nearest` at `t=0`).
  - `LosslessSPDFuseDown` & `SubPixelRefineP3`: Post-CCFM bidirectional sub-pixel coordinate transfer
    using lossless `F.pixel_unshuffle(2)` (`F3 -> F4`, `F4 -> F5`) and `F.pixel_shuffle(2)` (`F4 -> F3`).
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ConvBNAct

__all__ = ["NearestSubPixelUpsample", "LosslessSPDFuseDown", "SubPixelRefineP3"]


class NearestSubPixelUpsample(nn.Module):
    """
    Peak-preserving 2x upsampler: `Nearest2x(x) + PixelShuffle2x(ZeroBN(Conv1x1(SiLU(GConv3x3(x)))))`.
    Exact `Nearest2x` at `t=0`; resolves `2x2` block-quantization phase error during training without `grid_sample`.
    """

    def __init__(self, c1: int, mid: int = 64):
        super().__init__()
        self.c = int(c1)
        mid = int(mid)
        self.compress = ConvBNAct(self.c, mid, k=3, g=4, act=True)
        self.subpix = ConvBNAct(mid, self.c * 4, k=1, g=4, act=False, zero_bn=True)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        self.compress.switch_to_deploy()
        self.subpix.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.interpolate(x, scale_factor=2.0, mode="nearest")
        delta = F.pixel_shuffle(self.subpix(self.compress(x)), upscale_factor=2)
        return base + delta


class LosslessSPDFuseDown(nn.Module):
    """
    Post-CCFM lossless sub-pixel coordinate transfer `[F_coarse, F_fine]` (`F3 -> F4` and `F4 -> F5`).
    Uses `F.pixel_unshuffle(2)` to preserve all 4 odd/even sub-pixel positions without pooling blur.
    """

    def __init__(self, c_list: List[int], c_out: int = 256, c_spd: int = 32):
        super().__init__()
        if len(c_list) != 2:
            raise ValueError(f"LosslessSPDFuseDown expects [F_coarse, F_fine], got {c_list}")
        self.c_out = int(c_out)
        c_spd = int(c_spd)
        self.pre = ConvBNAct(c_list[1], c_spd, k=1, act=True)
        self.post = ConvBNAct(c_spd * 4, self.c_out, k=1, act=False, zero_bn=True)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        self.pre.switch_to_deploy()
        self.post.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        f_coarse, f_fine = inputs[0], inputs[1]
        z = self.pre(f_fine)
        if z.shape[-2] == 2 * f_coarse.shape[-2] and z.shape[-1] == 2 * f_coarse.shape[-1]:
            z_spd = F.pixel_unshuffle(z, downscale_factor=2)
        else:
            z = F.interpolate(z, size=(f_coarse.shape[-2] * 2, f_coarse.shape[-1] * 2), mode="nearest")
            z_spd = F.pixel_unshuffle(z, downscale_factor=2)
        return f_coarse + self.post(z_spd)


class SubPixelRefineP3(nn.Module):
    """
    Post-CCFM sub-pixel semantic feedback `[F3, F4]` (`F4 -> F3`) via `PixelShuffle(2)` + grouped `3x3`.
    """

    def __init__(self, c_list: List[int], c_out: int = 256, mid: int = 32):
        super().__init__()
        if len(c_list) != 2:
            raise ValueError(f"SubPixelRefineP3 expects [F3, F4], got {c_list}")
        self.c_out = int(c_out)
        mid = int(mid)
        self.up_pre = ConvBNAct(c_list[1], mid * 4, k=1, act=True)
        self.up_dw = ConvBNAct(mid, mid, k=3, g=4, act=True)
        self.up_post = ConvBNAct(mid, self.c_out, k=1, act=False, zero_bn=True)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        self.up_pre.switch_to_deploy()
        self.up_dw.switch_to_deploy()
        self.up_post.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        f3, f4 = inputs[0], inputs[1]
        u = F.pixel_shuffle(self.up_pre(f4), upscale_factor=2)
        if u.shape[-2:] != f3.shape[-2:]:
            u = F.interpolate(u, size=f3.shape[-2:], mode="nearest")
        return f3 + self.up_post(self.up_dw(u))
