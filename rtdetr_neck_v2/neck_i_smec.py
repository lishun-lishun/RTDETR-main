# -*- coding: utf-8 -*-
"""NeckI: Star Second-Order Differential Matched Filter & SNR Energy-Calibrated Pyramid (SMEC-Neck)."""

from __future__ import annotations

import contextlib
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

        calc_dtype = torch.float64 if u.dtype == torch.float64 else torch.float32
        dev_type = u.device.type if u.device.type in ("cuda", "cpu") else "cuda"
        with torch.amp.autocast(dev_type, enabled=False):
            uf = u.to(calc_dtype)
            vf = v.to(calc_dtype)
            fused_term = F.silu(uf - vf) + F.relu6(uf) * (1.0 + torch.tanh(vf))
            if u.dtype == torch.float16:
                fused_term = fused_term.clamp(-65000.0, 65000.0)
        fused_term = fused_term.to(u.dtype)

        res = self.out_conv(fused_term) if getattr(self, "fused", False) else self.out_bn(self.out_conv(fused_term))
        return xt + res


class RationalL2Downsample(nn.Module):
    """
    Centroid-preserving rational L2-energy pooling (zero exp() and FP16-safe in FP32 autocast=off)
    + DWConv3x3(s=2) -> Conv1x1.
    Normalizes convex combination weights w_ij / sum(w) before multiplying x_ij so x^3 is never formed.
    """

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
        dw_out = self.dw(x)
        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        dev_type = x.device.type if x.device.type in ("cuda", "cpu") else "cuda"
        with torch.amp.autocast(dev_type, enabled=False):
            xf = x.to(calc_dtype)
            if xf.shape[-2] % 2 != 0 or xf.shape[-1] % 2 != 0:
                xf = F.pad(xf, (0, xf.shape[-1] % 2, 0, xf.shape[-2] % 2), mode="replicate")
            x00 = xf[:, :, 0::2, 0::2]
            x01 = xf[:, :, 0::2, 1::2]
            x10 = xf[:, :, 1::2, 0::2]
            x11 = xf[:, :, 1::2, 1::2]
            w00 = x00 * x00 + 1e-3
            w01 = x01 * x01 + 1e-3
            w10 = x10 * x10 + 1e-3
            w11 = x11 * x11 + 1e-3
            w_sum = w00 + w01 + w10 + w11
            p_l2 = (w00 / w_sum) * x00 + (w01 / w_sum) * x01 + (w10 / w_sum) * x10 + (w11 / w_sum) * x11
            if dw_out.dtype == torch.float16:
                p_l2 = p_l2.clamp(-65000.0, 65000.0)
        return self.pw(p_l2.to(dw_out.dtype) + dw_out)


class SoftSNREnergyCalibrator(nn.Module):
    """
    Pre-Decoder pixel-wise soft SNR energy shrinkage (protects LayerNorm from amplifying pure-sky noise)
    followed by 1x1 projection to 256ch. Computed strictly in FP32/FP64 with autocast disabled.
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
        dev_type = x.device.type if x.device.type in ("cuda", "cpu") else "cuda"
        with torch.amp.autocast(dev_type, enabled=False):
            xf = x.to(calc_dtype)
            e_sq = (xf * xf).mean(dim=1, keepdim=True) + 1e-5
            tau = F.softplus(self.theta.to(calc_dtype)).clamp(min=1e-3, max=10.0)
            snr_gain = torch.sqrt(e_sq / (e_sq + tau * tau))
            x_cal = xf * snr_gain
            if x.dtype == torch.float16:
                x_cal = x_cal.clamp(-65000.0, 65000.0)
        return self.proj(x_cal.to(x.dtype))
