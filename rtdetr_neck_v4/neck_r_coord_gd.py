# -*- coding: utf-8 -*-
"""
NeckR: Orthogonal Coordinate Cross-Hair & Peak Gather-Distribute CCFM (`CoordAxialGD`).
  - Keeps 100% of native CCFM untouched.
  - Addresses `RTDETRDecoder`'s complete lack of 2D positional encoding on `P3 (80x80)` and `P4 (40x40)`:
      1. `PeakGlobalGatherHub`: Aligns `[F3, F4, F5]` onto `40x40` FIRST using peak-preserving `0.5*(Max+Avg)`
         on `F3` and `Nearest` on `F5`, then fuses in 1 single `1x1` conv + `1x7 -> 7x1` axial strip convs
         (4 convs total at `40x40`, minimal kernel launches).
      2. `CoordCrossHairInject`: Extracts `O(H + W)` row/column `0.5*(amax + mean)` 1D orthogonal profiles
         with direct `H x 1 + 1 x W -> H x W` broadcast gate (zero `permute/cat/split` fragmentation),
         fused with global strip context via `ZeroBN` residual injection.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ConvBNAct

__all__ = ["PeakGlobalGatherHub", "CoordCrossHairInject"]


def _align_peak_avg(x: torch.Tensor, th: int, tw: int) -> torch.Tensor:
    h, w = x.shape[-2:]
    if (h, w) == (th, tw):
        return x
    if h == 2 * th and w == 2 * tw:
        return 0.5 * (F.max_pool2d(x, kernel_size=2, stride=2) + F.avg_pool2d(x, kernel_size=2, stride=2))
    if h > th and w > tw:
        return 0.5 * (F.adaptive_max_pool2d(x, (th, tw)) + F.adaptive_avg_pool2d(x, (th, tw)))
    return F.interpolate(x, size=(th, tw), mode="nearest")


class PeakGlobalGatherHub(nn.Module):
    """
    Low-launch tri-scale peak-preserving gather hub at `40x40` (`[F3, F4, F5] -> G_40`) with
    single-branch `1x7 -> 7x1` axial strip context (only 4 fused convs total).
    """

    def __init__(self, c_list: List[int], c_out: int = 128):
        super().__init__()
        if len(c_list) != 3:
            raise ValueError(f"PeakGlobalGatherHub expects [F3, F4, F5], got {c_list}")
        self.c_out = int(c_out)
        self.fuse = ConvBNAct(sum(int(c) for c in c_list), self.c_out, k=1, act=True)
        self.strip_h = ConvBNAct(self.c_out, self.c_out, k=(1, 7), p=(0, 3), g=self.c_out, act=True)
        self.strip_v = ConvBNAct(self.c_out, self.c_out, k=(7, 1), p=(3, 0), g=self.c_out, act=True)
        self.pw = ConvBNAct(self.c_out, self.c_out, k=1, act=True)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        for m in (self.fuse, self.strip_h, self.strip_v, self.pw):
            m.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        f3, f4, f5 = inputs[0], inputs[1], inputs[2]
        th, tw = f4.shape[-2:]
        g3 = _align_peak_avg(f3, th, tw)
        g5 = _align_peak_avg(f5, th, tw)
        u = self.fuse(torch.cat([g3, f4, g5], dim=1))
        return u + self.pw(self.strip_v(self.strip_h(u)))


class CoordCrossHairInject(nn.Module):
    """
    Zero-fragmentation orthogonal row/column peak-avg cross-hair coordinate attention + global context
    injection (`[F_l, G_40]`). Uses direct `(H,1) + (1,W)` broadcast gating with `zero_bn=True` on `out_proj`.
    """

    def __init__(self, c_list: List[int], c_out: int = 256, mid: int = 48):
        super().__init__()
        if len(c_list) != 2:
            raise ValueError(f"CoordCrossHairInject expects [F_l, G_40], got {c_list}")
        self.c_out = int(c_out)
        mid = int(mid)
        self.local_reduce = ConvBNAct(c_list[0], mid, k=1, act=True)
        self.conv_h = ConvBNAct(mid, mid, k=1, act=False)
        self.conv_w = ConvBNAct(mid, mid, k=1, act=False)
        self.ctx_proj = ConvBNAct(c_list[1], mid, k=1, act=True)
        self.out_proj = ConvBNAct(mid, self.c_out, k=1, act=False, zero_bn=True)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        for m in (self.local_reduce, self.conv_h, self.conv_w, self.ctx_proj, self.out_proj):
            m.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        fl, g = inputs[0], inputs[1]
        h, w = fl.shape[-2:]
        z = self.local_reduce(fl)

        # Orthogonal 1D peak+mean profiles: (B, mid, H, 1) and (B, mid, 1, W)
        zh = 0.5 * (z.amax(dim=3, keepdim=True) + z.mean(dim=3, keepdim=True))
        zw = 0.5 * (z.amax(dim=2, keepdim=True) + z.mean(dim=2, keepdim=True))
        gate_2d = torch.sigmoid(self.conv_h(zh) + self.conv_w(zw))

        ctx = self.ctx_proj(_align_peak_avg(g, h, w))
        return fl + self.out_proj(z * gate_2d + ctx)
