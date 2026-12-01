# -*- coding: utf-8 -*-
"""
NeckO: High-Resolution Peak-Guided AIFI & Direct P3 Boundary-Preserving CCFM (`HiResPeakAIFI`).
  - Keeps 100% of native CCFM (`AIFI`, `Upsample(nearest)`, `Concat`, `RepC3`, `Conv(3,2)`) intact.
  - `HiResPeakTokenInjector`: Condenses high-resolution tiny-UAV local peaks (`MaxPool - AvgPool`,
    automatically cancelling flat sky/cloud DC clutter) from `P3/8` & `P4/16` into `P5_proj (20x20)`
    right BEFORE native `AIFI` (`0` extra attention tokens, `t=0` exact identity).
  - `DirectP3BoundaryResidual`: Injects pre-RepC3 high-frequency boundary residuals (`x - AvgPool3x3(x)`)
    directly into `F3` to counteract 3-block `3x3` boundary rounding for `mAP75`.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ConvBNAct

__all__ = ["HiResPeakTokenInjector", "DirectP3BoundaryResidual"]


def _peak_contrast_pool(x: torch.Tensor, th: int, tw: int) -> torch.Tensor:
    """Computes `MaxPool - AvgPool` onto `(th, tw)`: 0 on uniform sky, sharp positive spike on tiny UAV peaks."""
    h, w = x.shape[-2:]
    if (h, w) == (th, tw):
        return x - F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
    if h % th == 0 and w % tw == 0:
        kh, kw = h // th, w // tw
        return F.max_pool2d(x, kernel_size=(kh, kw), stride=(kh, kw)) - F.avg_pool2d(
            x, kernel_size=(kh, kw), stride=(kh, kw)
        )
    return F.adaptive_max_pool2d(x, (th, tw)) - F.adaptive_avg_pool2d(x, (th, tw))


class HiResPeakTokenInjector(nn.Module):
    """
    Pre-AIFI high-resolution peak-contrast condenser taking `[P5_proj, P3, P4]`.
    Pools `P3` and `P4` onto `20x20` FIRST (`0` conv FLOPs on `80x80`/`40x40`!), then projects & mixes at `20x20`.
    Exact identity (`p5_proj`) at `t=0` via `zero_bn=True` on `out_proj`.
    """

    def __init__(self, c_list: List[int], c_out: int = 256, mid: int = 96):
        super().__init__()
        if len(c_list) != 3:
            raise ValueError(f"HiResPeakTokenInjector expects [P5_proj, P3, P4], got {c_list}")
        self.c_out = int(c_out)
        mid = int(mid)
        self.fuse_in = ConvBNAct(int(c_list[1]) + int(c_list[2]), mid, k=1, act=True)
        self.spatial_mix = ConvBNAct(mid, mid, k=3, g=4, act=True)
        self.out_proj = ConvBNAct(mid, self.c_out, k=1, act=False, zero_bn=True)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        self.fuse_in.switch_to_deploy()
        self.spatial_mix.switch_to_deploy()
        self.out_proj.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        p5_proj, p3, p4 = inputs[0], inputs[1], inputs[2]
        th, tw = p5_proj.shape[-2:]
        peak3 = _peak_contrast_pool(p3, th, tw)
        peak4 = _peak_contrast_pool(p4, th, tw)
        ctx = self.spatial_mix(self.fuse_in(torch.cat([peak3, peak4], dim=1)))
        return p5_proj + self.out_proj(ctx)


class DirectP3BoundaryResidual(nn.Module):
    """
    Direct high-frequency boundary skip from pre-RepC3 `P3_proj` into post-RepC3 `F3` (`[F3, P3_proj]`).
    Restores sub-pixel edge sharpness smoothed by sequential `3x3` blocks (`mAP75` target).
    """

    def __init__(self, c_list: List[int], c_out: int = 256, mid: int = 48):
        super().__init__()
        if len(c_list) != 2:
            raise ValueError(f"DirectP3BoundaryResidual expects [F3, P3_proj], got {c_list}")
        self.c_out = int(c_out)
        mid = int(mid)
        self.edge_reduce = ConvBNAct(c_list[1], mid, k=1, act=True)
        self.edge_conv = ConvBNAct(mid, mid, k=3, g=4, act=True)
        self.edge_out = ConvBNAct(mid, self.c_out, k=1, act=False, zero_bn=True)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        self.edge_reduce.switch_to_deploy()
        self.edge_conv.switch_to_deploy()
        self.edge_out.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        f3, p3_proj = inputs[0], inputs[1]
        hf = p3_proj - F.avg_pool2d(p3_proj, kernel_size=3, stride=1, padding=1)
        return f3 + self.edge_out(self.edge_conv(self.edge_reduce(hf)))
