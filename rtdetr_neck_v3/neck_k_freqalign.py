# -*- coding: utf-8 -*-
"""NeckK: Capacity-Preserving Frequency-Aligned CCFM (`FreqAlignCCFM`)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ConvBNAct, IdRepC3, _fuse_conv_bn_to_conv

__all__ = ["SubPixelALPFUpsample", "HighFreqProtectedC3"]


class SubPixelALPFUpsample(nn.Module):
    """
    Deploy-exact learnable sub-pixel upsampler initialized at exact alias-free bilinear:
      Train : Fixed 4x4 bilinear transposed kernel + zero-init ConvTranspose2d(4, s=2, p=1, g=G) + BN
      Deploy: Single bias-enabled ConvTranspose2d(c, c, 4, 2, 1, groups=G).
    """

    def __init__(self, c: int, groups: int = 8):
        super().__init__()
        self.c = int(c)
        g = int(groups)
        self.groups = g if (self.c % g == 0) else 1
        c_g = self.c // self.groups

        k1d = torch.tensor([0.25, 0.75, 0.75, 0.25], dtype=torch.float32)
        k2d = torch.outer(k1d, k1d)
        w_init = torch.zeros(self.c, c_g, 4, 4, dtype=torch.float32)
        ch_idx = torch.arange(self.c)
        w_init[ch_idx, ch_idx % c_g] = k2d
        self.register_buffer("bilin_kernel", w_init)

        self.res_deconv = nn.ConvTranspose2d(
            self.c, self.c, kernel_size=4, stride=2, padding=1, groups=self.groups, bias=False
        )
        self.res_bn = nn.BatchNorm2d(self.c)
        nn.init.zeros_(self.res_bn.weight)
        nn.init.zeros_(self.res_bn.bias)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        with torch.no_grad():
            std = torch.sqrt(self.res_bn.running_var + self.res_bn.eps)
            scale = self.res_bn.weight / std
            c_g = self.c // self.groups
            w_scaled = (
                self.res_deconv.weight.view(self.groups, c_g, c_g, 4, 4)
                * scale.view(self.groups, 1, c_g, 1, 1)
            ).reshape(self.c, c_g, 4, 4)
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


class HighFreqProtectedC3(nn.Module):
    """
    Baseline-superset Top-Down C3 block with zero-initialized channel-gated high-frequency residual
    from the skip-connected finer feature map (`x[:, -c_low:]`).
    """

    def __init__(self, c1: int, c2: int, n: int = 3, e: float = 0.5):
        super().__init__()
        self.c1 = int(c1)
        self.c2 = int(c2)
        c_low = self.c1 - self.c2
        if c_low <= 0:
            raise ValueError(f"HighFreqProtectedC3 expects Concat input c1 > c2, got c1={c1}, c2={c2}")
        self.c_low = c_low

        self.c3 = IdRepC3(self.c1, self.c2, n=int(n), e=e)
        self.hf_proj = ConvBNAct(self.c_low, self.c2, k=1, act=False)
        mid = max(self.c_low // 4, 32)
        self.hf_ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(self.c_low, mid, kernel_size=1, bias=True),
            nn.SiLU(inplace=False),
            nn.Conv2d(mid, self.c2, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.gamma_hf = nn.Parameter(torch.zeros(1, self.c2, 1, 1))
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        self.c3.switch_to_deploy()
        with torch.no_grad():
            if hasattr(self.hf_proj, "bn") and isinstance(self.hf_proj.bn, nn.BatchNorm2d):
                self.hf_proj.conv = _fuse_conv_bn_to_conv(
                    self.hf_proj.conv, self.hf_proj.bn, extra_scale=self.gamma_hf
                )
                delattr(self.hf_proj, "bn")
                self.hf_proj.fused = True
            else:
                self.hf_proj.conv.weight.mul_(self.gamma_hf.reshape(-1, 1, 1, 1))
                if self.hf_proj.conv.bias is not None:
                    self.hf_proj.conv.bias.mul_(self.gamma_hf.reshape(-1))
            if hasattr(self, "gamma_hf"):
                delattr(self, "gamma_hf")
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.c3(x)
        x_low = x[:, -self.c_low :, :, :]
        hf = x_low - F.avg_pool2d(x_low, kernel_size=3, stride=1, padding=1)
        hf_feat = self.hf_proj(hf) * self.hf_ca(x_low)
        if getattr(self, "fused", False):
            return base + hf_feat
        return base + self.gamma_hf * hf_feat
