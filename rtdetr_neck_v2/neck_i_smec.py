# -*- coding: utf-8 -*-
"""NeckI: Star Second-Order Differential Matched Filter & SNR Energy-Calibrated Pyramid (SMEC-Neck)."""

from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ConvBNAct, _fuse_conv_bn_to_conv

__all__ = ["HermiteStarCrossFusion", "RationalL2Downsample", "SoftSNREnergyCalibrator"]


class HermiteStarCrossFusion(nn.Module):
    """
    Cross-scale quadratic matched filter:
      U = Proj_u(X_target),  V = Align(Proj_v(X_src))
      diff_term = SiLU(U - V)
      star_term = ReLU6(U) * (1 + tanh(V))
      Y = X_target + OutProj(diff_term + star_term)
    V is projected BEFORE upsampling when upsample_src=True to cut 4x high-res MACs.
    """

    def __init__(self, c_list: List[int], c_out: int = 128, upsample_src: bool = True, groups_out: int = 1):
        super().__init__()
        assert len(c_list) == 2
        self.upsample_src = bool(upsample_src)
        self.proj_u = ConvBNAct(c_list[0], c_out, k=1, act=False)
        self.proj_v = ConvBNAct(c_list[1], c_out, k=1, act=False)
        self.out_conv = nn.Conv2d(c_out, c_out, kernel_size=1, groups=groups_out, bias=False)
        self.out_bn = nn.BatchNorm2d(c_out)
        nn.init.constant_(self.out_bn.weight, 0.0)
        nn.init.constant_(self.out_bn.bias, 0.0)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        self.proj_u.switch_to_deploy()
        self.proj_v.switch_to_deploy()
        if hasattr(self, "out_bn") and isinstance(self.out_bn, nn.BatchNorm2d):
            self.out_conv = _fuse_conv_bn_to_conv(self.out_conv, self.out_bn)
            delattr(self, "out_bn")
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        xt, xs = inputs[0], inputs[1]
        u = self.proj_u(xt)
        v = self.proj_v(xs)
        if self.upsample_src and v.shape[-2:] != u.shape[-2:]:
            v = F.interpolate(v, size=u.shape[-2:], mode="bilinear", align_corners=False)
        diff_term = F.silu(u - v)
        star_term = F.relu6(u) * (1.0 + torch.tanh(v))
        res = self.out_conv(diff_term + star_term) if getattr(self, "fused", False) else self.out_bn(self.out_conv(diff_term + star_term))
        return xt + res


class RationalL2Downsample(nn.Module):
    """Centroid-preserving rational L2-energy pooling (zero exp() overflow) + DWConv3x3(s=2) -> Conv1x1."""

    def __init__(self, c1: int, c2: int):
        super().__init__()
        self.dw = ConvBNAct(c1, c1, k=3, s=2, g=c1, act=False)
        self.pw = ConvBNAct(c1, c2, k=1, act=True)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        self.dw.switch_to_deploy()
        self.pw.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]
        if x00.shape[-2:] != x11.shape[-2:] or x00.shape[-1] != x01.shape[-1]:
            x_pad = F.pad(x, (0, x.shape[-1] % 2, 0, x.shape[-2] % 2), mode="replicate")
            x00 = x_pad[:, :, 0::2, 0::2]
            x01 = x_pad[:, :, 0::2, 1::2]
            x10 = x_pad[:, :, 1::2, 0::2]
            x11 = x_pad[:, :, 1::2, 1::2]
        w00 = x00 * x00 + 1e-4
        w01 = x01 * x01 + 1e-4
        w10 = x10 * x10 + 1e-4
        w11 = x11 * x11 + 1e-4
        p_l2 = (w00 * x00 + w01 * x01 + w10 * x10 + w11 * x11) / (w00 + w01 + w10 + w11)
        return self.pw(p_l2 + self.dw(x))


class SoftSNREnergyCalibrator(nn.Module):
    """
    Pre-Decoder pixel-wise soft SNR energy shrinkage (protects LayerNorm from amplifying pure-sky noise)
    followed by 1x1 projection to 256ch.
    """

    def __init__(self, c1: int, c2: int = 256, init_tau: float = 0.15):
        super().__init__()
        init_theta = math.log(math.expm1(max(float(init_tau), 1e-3)))
        self.theta = nn.Parameter(torch.tensor(init_theta, dtype=torch.float32))
        self.proj = ConvBNAct(c1, c2, k=1, act=True)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        self.proj.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        xf = x.to(calc_dtype)
        e_sq = (xf * xf).mean(dim=1, keepdim=True) + 1e-6
        tau = F.softplus(self.theta.to(calc_dtype))
        snr_gain = torch.sqrt(e_sq / (e_sq + tau * tau))
        x_cal = (xf * snr_gain).to(x.dtype)
        return self.proj(x_cal)
