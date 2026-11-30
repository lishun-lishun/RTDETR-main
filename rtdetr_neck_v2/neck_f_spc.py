# -*- coding: utf-8 -*-
"""NeckF: Single-Pass Complementary DAG Hybrid Encoder (SPC-Neck)."""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ConvBNAct, RepAntiAliasDown

__all__ = ["SPCFuseP3", "SPCFuseP4", "SPCFuseP5"]


class SPCFuseP3(nn.Module):
    """Receives [Z3, Z4, Z5] -> 1-hop complementary fusion onto P3 (80x80)."""

    def __init__(self, c_list: List[int], c_out: int = 128):
        super().__init__()
        assert len(c_list) == 3
        self.p4_to_3 = ConvBNAct(c_list[1], c_out, k=1, act=False)
        self.p5_to_3 = ConvBNAct(c_list[2], c_out, k=1, act=False)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        self.p4_to_3.switch_to_deploy()
        self.p5_to_3.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        z3, z4, z5 = inputs[0], inputs[1], inputs[2]
        u4 = F.interpolate(self.p4_to_3(z4), size=z3.shape[-2:], mode="bilinear", align_corners=False)
        u5 = F.interpolate(self.p5_to_3(z5), size=z3.shape[-2:], mode="bilinear", align_corners=False)
        return z3 + u4 + u5


class SPCFuseP4(nn.Module):
    """Receives [Z4, Z3, Z5] -> 1-hop complementary fusion onto P4 (40x40)."""

    def __init__(self, c_list: List[int], c_out: int = 128, down_groups: int = 2):
        super().__init__()
        assert len(c_list) == 3
        self.p3_to_4 = RepAntiAliasDown(c_list[1], c_out, groups=down_groups, act=False)
        self.p5_to_4 = ConvBNAct(c_list[2], c_out, k=1, act=False)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        self.p3_to_4.switch_to_deploy()
        self.p5_to_4.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        z4, z3, z5 = inputs[0], inputs[1], inputs[2]
        d3 = self.p3_to_4(z3)
        u5 = F.interpolate(self.p5_to_4(z5), size=z4.shape[-2:], mode="bilinear", align_corners=False)
        return z4 + d3 + u5


class SPCFuseP5(nn.Module):
    """Receives [Z5, Z4, Z3] -> 1-hop complementary fusion onto P5 (20x20)."""

    def __init__(self, c_list: List[int], c_out: int = 128, down_groups: int = 1):
        super().__init__()
        assert len(c_list) == 3
        self.p4_to_5 = RepAntiAliasDown(c_list[1], c_out, groups=down_groups, act=False)
        self.p3_to_5 = ConvBNAct(c_list[2], c_out, k=1, act=False)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        self.p4_to_5.switch_to_deploy()
        self.p3_to_5.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        z5, z4, z3 = inputs[0], inputs[1], inputs[2]
        d4 = self.p4_to_5(z4)
        d3 = self.p3_to_5(F.adaptive_avg_pool2d(z3, z5.shape[-2:]))
        return z5 + d4 + d3
