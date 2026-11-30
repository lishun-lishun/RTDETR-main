# -*- coding: utf-8 -*-
"""NeckH: Polyphase Sub-Pixel & Laplacian Detail-Preserving Pyramid (PALP-Neck)."""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ConvBNAct, RepIdentityBlock, _fuse_conv_bn_to_conv

__all__ = ["PolyphaseTransposeUpsample", "LaplacianDetailPreservingP3", "CoarseBandFuse"]


class PolyphaseTransposeUpsample(nn.Module):
    """
    Deploy-fusible sub-pixel polyphase upsampler without grid_sample:
      Train : Fixed exact 4x4 bilinear transposed kernel + zero-init ConvTranspose2d(4, s=2, p=1, g=G) + BN
      Deploy: Single nn.ConvTranspose2d(c, c, 4, 2, 1, groups=G, bias=True).
    """

    def __init__(self, c: int, groups: int = 4):
        super().__init__()
        self.c = int(c)
        g = int(groups)
        self.groups = g if (self.c % g == 0) else 1
        c_g = self.c // self.groups

        k1d = torch.tensor([0.25, 0.75, 0.75, 0.25], dtype=torch.float32)
        k2d = torch.outer(k1d, k1d)
        w_init = torch.zeros(self.c, c_g, 4, 4, dtype=torch.float32)
        for ch_idx in range(self.c):
            w_init[ch_idx, ch_idx % c_g] = k2d
        self.register_buffer("bilin_kernel", w_init)

        self.res_deconv = nn.ConvTranspose2d(
            self.c, self.c, kernel_size=4, stride=2, padding=1, groups=self.groups, bias=False
        )
        self.res_bn = nn.BatchNorm2d(self.c)
        nn.init.constant_(self.res_bn.weight, 0.0)
        nn.init.constant_(self.res_bn.bias, 0.0)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        with torch.no_grad():
            std = torch.sqrt(self.res_bn.running_var + self.res_bn.eps)
            scale = self.res_bn.weight / std
            c_g = self.c // self.groups
            w_scaled = self.res_deconv.weight.clone()
            for c_in in range(self.c):
                grp = c_in // c_g
                for c_out_local in range(c_g):
                    c_out = grp * c_g + c_out_local
                    w_scaled[c_in, c_out_local] *= scale[c_out]
            b_eq = self.res_bn.bias - self.res_bn.running_mean * scale
            w_eq = self.bilin_kernel.to(dtype=w_scaled.dtype) + w_scaled

            fused = nn.ConvTranspose2d(
                self.c, self.c, kernel_size=4, stride=2, padding=1, groups=self.groups, bias=True
            ).to(device=w_eq.device, dtype=w_eq.dtype)
            fused.weight.copy_(w_eq)
            fused.bias.copy_(b_eq)
            self.res_deconv = fused.requires_grad_(False)
            for attr in ("res_bn", "bilin_kernel"):
                if hasattr(self, attr):
                    delattr(self, attr)
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "fused", False):
            return self.res_deconv(x)
        base = F.conv_transpose2d(
            x, self.bilin_kernel.to(dtype=x.dtype), stride=2, padding=1, groups=self.groups
        )
        res = self.res_bn(self.res_deconv(x))
        return base + res


class LaplacianDetailPreservingP3(nn.Module):
    """
    Exact Burt-Adelson decomposition at P3 (80x80):
      Z3_coarse = AvgPool2x2(Z3) [40x40]
      Z3_low    = DWConvTranspose4x4_bilin(Z3_coarse) [80x80]
      L3        = Z3 - Z3_low [80x80] (intrinsic stride-8 high-freq detail, never 3x3 smoothed)
      U4        = RepIdentityBlock(40x40)(Z3_coarse + Y4)
      F3_sem    = PolyphaseTransposeUpsample(80x80)(U4)
      F3        = Out1x1(F3_sem + (1 + tanh(gamma)) * DetailProj1x1(L3))
    """

    def __init__(self, c_list: List[int], c_out: int = 256, groups: int = 4):
        super().__init__()
        assert len(c_list) == 2
        c = c_list[0]
        assert c_list[1] == c
        k1d = torch.tensor([0.25, 0.75, 0.75, 0.25], dtype=torch.float32)
        k2d = torch.outer(k1d, k1d).view(1, 1, 4, 4).repeat(c, 1, 1, 1)
        self.register_buffer("dw_bilin", k2d)
        self.c = c
        self.coarse_mix = RepIdentityBlock(c, groups=2, act=True)
        self.poly_up = PolyphaseTransposeUpsample(c, groups=groups)
        self.detail_proj = ConvBNAct(c, c, k=1, g=2, act=False)
        self.gamma = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.out_proj = ConvBNAct(c, c_out, k=1, act=True)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        self.coarse_mix.switch_to_deploy()
        self.poly_up.switch_to_deploy()
        with torch.no_grad():
            scale = (1.0 + torch.tanh(self.gamma.float())).to(dtype=self.detail_proj.conv.weight.dtype)
            if hasattr(self.detail_proj, "bn") and isinstance(self.detail_proj.bn, nn.BatchNorm2d):
                self.detail_proj.conv = _fuse_conv_bn_to_conv(self.detail_proj.conv, self.detail_proj.bn)
                delattr(self.detail_proj, "bn")
            self.detail_proj.conv.weight.mul_(scale)
            if self.detail_proj.conv.bias is not None:
                self.detail_proj.conv.bias.mul_(scale)
            self.detail_proj.conv.requires_grad_(False)
            self.detail_proj.fused = True
        self.out_proj.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        z3, y4 = inputs[0], inputs[1]
        z3_coarse = F.avg_pool2d(z3, kernel_size=2, stride=2)
        z3_low = F.conv_transpose2d(
            z3_coarse, self.dw_bilin.to(dtype=z3.dtype), stride=2, padding=1, groups=self.c
        )
        l3 = z3 - z3_low
        u4 = self.coarse_mix(z3_coarse + y4)
        f3_sem = self.poly_up(u4)
        if getattr(self, "fused", False):
            f3_det = self.detail_proj(l3)
        else:
            scale = (1.0 + torch.tanh(self.gamma.float())).to(dtype=z3.dtype)
            f3_det = scale * self.detail_proj(l3)
        return self.out_proj(f3_sem + f3_det)


class CoarseBandFuse(nn.Module):
    """Aligns X_src to X_target via PolyphaseTransposeUpsample (if up) or adds directly, then RepIdentityBlock."""

    def __init__(self, c_list: List[int], c_out: int = 128, up_src: bool = True, up_groups: int = 4, rep_groups: int = 2):
        super().__init__()
        assert len(c_list) == 2 and c_list[0] == c_out and c_list[1] == c_out
        self.up = PolyphaseTransposeUpsample(c_out, groups=up_groups) if up_src else nn.Identity()
        self.refine = RepIdentityBlock(c_out, groups=rep_groups, act=True)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        if hasattr(self.up, "switch_to_deploy"):
            self.up.switch_to_deploy()
        self.refine.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        return self.refine(inputs[0] + self.up(inputs[1]))
