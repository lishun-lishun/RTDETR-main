# -*- coding: utf-8 -*-
"""NeckM: Residual Global Gather-and-Distribute CCFM (`GlobalGDCCFM`)."""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ConvBNAct, _fuse_conv_bn_tensors, _fuse_conv_bn_to_conv

__all__ = ["RepDWConv5x5", "GlobalGatherEncoder", "GDDistributeInject"]


class RepDWConv5x5(nn.Module):
    """Deploy-collapsible depthwise `5x5 + 1x5 + 5x1 + Identity_BN -> SiLU`."""

    def __init__(self, c: int, act: bool = True):
        super().__init__()
        self.c = int(c)
        self.dw5x5 = nn.Conv2d(self.c, self.c, 5, 1, 2, groups=self.c, bias=False)
        self.bn5x5 = nn.BatchNorm2d(self.c)
        self.dw1x5 = nn.Conv2d(self.c, self.c, (1, 5), 1, (0, 2), groups=self.c, bias=False)
        self.bn1x5 = nn.BatchNorm2d(self.c)
        self.dw5x1 = nn.Conv2d(self.c, self.c, (5, 1), 1, (2, 0), groups=self.c, bias=False)
        self.bn5x1 = nn.BatchNorm2d(self.c)
        self.bn_id = nn.BatchNorm2d(self.c)
        self.act = nn.SiLU(inplace=False) if act else nn.Identity()
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        with torch.no_grad():
            k55, b55 = _fuse_conv_bn_tensors(self.dw5x5, self.bn5x5)
            k15, b15 = _fuse_conv_bn_tensors(self.dw1x5, self.bn1x5)
            k51, b51 = _fuse_conv_bn_tensors(self.dw5x1, self.bn5x1)

            kid = torch.zeros_like(k55)
            idx = torch.arange(self.c, device=k55.device)
            kid[idx, 0, 2, 2] = 1.0
            std_id = torch.sqrt(self.bn_id.running_var + self.bn_id.eps)
            t_id = (self.bn_id.weight / std_id).reshape(-1, 1, 1, 1)
            b_id = self.bn_id.bias - self.bn_id.running_mean * (self.bn_id.weight / std_id)

            k_eq = k55 + F.pad(k15, [0, 0, 2, 2]) + F.pad(k51, [2, 2, 0, 0]) + kid * t_id
            b_eq = b55 + b15 + b51 + b_id

            fused = nn.Conv2d(self.c, self.c, 5, 1, 2, groups=self.c, bias=True).to(
                device=k_eq.device, dtype=k_eq.dtype
            )
            fused.weight.copy_(k_eq)
            fused.bias.copy_(b_eq)
            self.dw5x5 = fused.requires_grad_(False)
            for attr in ("bn5x5", "dw1x5", "bn1x5", "dw5x1", "bn5x1", "bn_id"):
                if hasattr(self, attr):
                    delattr(self, attr)
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "fused", False):
            return self.act(self.dw5x5(x))
        return self.act(
            self.bn5x5(self.dw5x5(x))
            + self.bn1x5(self.dw1x5(x))
            + self.bn5x1(self.dw5x1(x))
            + self.bn_id(x)
        )


class GlobalGatherEncoder(nn.Module):
    """
    Gathers `[P3_proj (80x80), Y4 (40x40), Y5 (20x20)]` onto `P4` resolution (`40x40`)
    to build a shared multi-scale global context map without replacing Native CCFM paths.
    """

    def __init__(self, c_list: List[int], c_out: int = 256):
        super().__init__()
        assert len(c_list) == 3
        self.c_out = int(c_out)
        self.reduce = ConvBNAct(sum(c_list), self.c_out, k=1, act=True)
        self.dw_ctx = RepDWConv5x5(self.c_out, act=True)
        self.pw_ctx = ConvBNAct(self.c_out, self.c_out, k=1, act=False)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        self.reduce.switch_to_deploy()
        self.dw_ctx.switch_to_deploy()
        self.pw_ctx.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        p3, y4, y5 = inputs[0], inputs[1], inputs[2]
        th, tw = y4.shape[-2:]
        if p3.shape[-2] == 2 * th and p3.shape[-1] == 2 * tw:
            g3 = 0.5 * (F.avg_pool2d(p3, kernel_size=2, stride=2) + F.max_pool2d(p3, kernel_size=2, stride=2))
        elif p3.shape[-2:] != (th, tw):
            g3 = 0.5 * (F.adaptive_avg_pool2d(p3, (th, tw)) + F.adaptive_max_pool2d(p3, (th, tw)))
        else:
            g3 = p3
        g5 = F.interpolate(y5, size=(th, tw), mode="bilinear", align_corners=False) if y5.shape[-2:] != (th, tw) else y5
        g = self.reduce(torch.cat([g3, y4, g5], dim=1))
        return g + self.pw_ctx(self.dw_ctx(g))


class GDDistributeInject(nn.Module):
    """
    Zero-initialized residual gated distribution of shared global context `G` into each pyramid output `[F_l, G]`.
    """

    def __init__(self, c_list: List[int], c_out: int = 256):
        super().__init__()
        assert len(c_list) == 2
        self.c_out = int(c_out)
        self.val_proj = ConvBNAct(c_list[1], self.c_out, k=1, act=False)
        self.gate_proj = ConvBNAct(c_list[1], self.c_out, k=1, act=False)
        self.gamma = nn.Parameter(torch.zeros(1, self.c_out, 1, 1))
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        with torch.no_grad():
            if hasattr(self.val_proj, "bn") and isinstance(self.val_proj.bn, nn.BatchNorm2d):
                self.val_proj.conv = _fuse_conv_bn_to_conv(
                    self.val_proj.conv, self.val_proj.bn, extra_scale=self.gamma
                )
                delattr(self.val_proj, "bn")
                self.val_proj.fused = True
            else:
                self.val_proj.conv.weight.mul_(self.gamma.reshape(-1, 1, 1, 1))
                if self.val_proj.conv.bias is not None:
                    self.val_proj.conv.bias.mul_(self.gamma.reshape(-1))
            if hasattr(self, "gamma"):
                delattr(self, "gamma")
        self.gate_proj.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        fl, g = inputs[0], inputs[1]
        if fl.shape[-2:] != g.shape[-2:]:
            if g.shape[-2] == 2 * fl.shape[-2] and g.shape[-1] == 2 * fl.shape[-1]:
                g = F.avg_pool2d(g, kernel_size=2, stride=2)
            else:
                g = F.interpolate(g, size=fl.shape[-2:], mode="bilinear", align_corners=False)
        gate = torch.sigmoid(self.gate_proj(g))
        val = self.val_proj(g) * gate
        if getattr(self, "fused", False):
            return fl + val
        return fl + self.gamma * val
