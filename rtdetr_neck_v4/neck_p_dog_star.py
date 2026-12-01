# -*- coding: utf-8 -*-
"""
NeckP: Multi-Scale Center-Surround DoG & Quadratic Star Subspace CCFM (`DoGStarCCFM`).
  - Keeps 100% of native CCFM untouched.
  - Appends `DoGStarRefiner` on `[F3, F4, F5]`:
      1. Parameter-free cascaded Difference-of-Boxes (`d_fine = x - Avg3(x)`, `d_mid = Avg3(x) - Avg3(Avg3(x))`)
         separating tiny point-target peaks & edges from low-frequency sky/cloud clutter.
      2. Reduce-first compact `3x3` grouped spatial filter + quadratic Star interaction (`ReLU6(a) * b`)
         projecting small-UAV responses into an orthogonal feature direction that survives
         `RTDETRDecoder`'s `LayerNorm(256)` with `<0.7 GFLOPs` total overhead across all 3 scales.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ConvBNAct

__all__ = ["DoGStarRefiner"]


class DoGStarRefiner(nn.Module):
    """
    Post-CCFM quadratic Star matched-filter refiner driven by multi-scale center-surround DoG contrast.
    Reduces channels BEFORE `3x3` spatial filtering for ultra-fast GPU execution; exact identity at `t=0`.
    """

    def __init__(self, c1: int, c2: int = 256, hidden: int = 48, groups: int = 4):
        super().__init__()
        if int(c1) != int(c2):
            raise ValueError(f"DoGStarRefiner expects c1 == c2, got {c1} vs {c2}")
        self.c = int(c2)
        hidden = int(hidden)
        self.proj_hf = ConvBNAct(self.c, hidden, k=1, act=True)
        self.dog_spatial = ConvBNAct(hidden, hidden, k=3, g=int(groups), act=False)
        self.proj_sem = ConvBNAct(self.c, hidden, k=1, act=False)
        self.out_proj = ConvBNAct(hidden, self.c, k=1, act=False, zero_bn=True)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        self.proj_hf.switch_to_deploy()
        self.dog_spatial.switch_to_deploy()
        self.proj_sem.switch_to_deploy()
        self.out_proj.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lp1 = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        lp2 = F.avg_pool2d(lp1, kernel_size=3, stride=1, padding=1)
        u_dog = (x - lp1) + 0.5 * (lp1 - lp2)
        a = F.relu6(self.dog_spatial(self.proj_hf(u_dog)), inplace=False)
        b = self.proj_sem(x)
        return x + self.out_proj(a * b)
