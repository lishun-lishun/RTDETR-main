# -*- coding: utf-8 -*-
"""
NeckN1 (`HaarFoldPAN`): Zero-Deploy-Cost Orthogonal 2D Haar Sub-Pixel Folding & P3 Laplacian Sharpening.
  - Inspired by `NeckQ` (+0.49% mAP75 via sub-pixel phase preservation), while eliminating `NeckQ`'s
    +0.24M parameter & +6.2% latency overhead:
      1. `HaarFoldDown`: Preserves native `Conv(c1, c2, 3, s=2, p=1)` and adds a `fork_rng` + `ZeroBN`
         low-rank 2D Haar Wavelet `[LL, LH, HL, HH]` sub-pixel branch that folds 100% losslessly into
         kernel positions `[:, :, 1:3, 1:3]` of the single `3x3 s=2` conv at `switch_to_deploy()`.
      2. `LaplacianFoldRepC3`: Adds a `fork_rng` + `ZeroBN` zero-DC `3x3` Laplacian sharpening branch
         inside P3's `RepC3`, collapsing 100% into the existing `3x3` conv at deploy (`+0.00M / +0.00G / +0.00ms`).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import _fuse_conv_bn_tensors, _fuse_conv_bn_to_conv

__all__ = ["HaarFoldDown", "LaplacianFoldRepConv", "LaplacianFoldRepC3"]


class HaarFoldDown(nn.Module):
    """
    Bottom-up stride-2 downsampler folding an orthogonal 2D Haar `[LL, LH, HL, HH]` low-rank
    sub-pixel branch directly into the native `3x3 s=2` convolution at deployment (`0` deploy overhead).
    """

    def __init__(self, c1: int, c2: int, rank: int = 64):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv

        self.c1, self.c2 = int(c1), int(c2)
        base = Conv(self.c1, self.c2, k=3, s=2, p=1)
        self.conv = base.conv
        self.bn = base.bn
        self.act = base.act

        r = min(int(rank), self.c2)
        with torch.random.fork_rng(devices=[]):
            self.haar_down = nn.Conv2d(self.c1 * 4, r, kernel_size=1, stride=1, padding=0, bias=False)
            self.haar_up = nn.Conv2d(r, self.c2, kernel_size=1, stride=1, padding=0, bias=False)
            self.haar_bn = nn.BatchNorm2d(self.c2)
            nn.init.zeros_(self.haar_bn.weight)
            nn.init.zeros_(self.haar_bn.bias)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        with torch.no_grad():
            device = self.conv.weight.device
            dtype = self.conv.weight.dtype

            # 1. Fuse native 3x3 s=2 branch
            k_base, b_base = _fuse_conv_bn_tensors(self.conv.weight, self.bn, self.conv.bias)
            k_eq = k_base.to(torch.float64)
            b_eq = b_base.to(torch.float64)

            # 2. Fold W_up @ W_down @ Haar_2x2 + haar_bn into kernel positions [:, :, 1:3, 1:3]
            w_d = self.haar_down.weight[:, :, 0, 0].to(torch.float64)  # (r, 4*c1)
            w_u = self.haar_up.weight[:, :, 0, 0].to(torch.float64)    # (c2, r)
            m_comp = w_u @ w_d                                         # (c2, 4*c1)
            m_ll, m_lh, m_hl, m_hh = m_comp.chunk(4, dim=1)            # each (c2, c1)

            mean = self.haar_bn.running_mean.to(torch.float64)
            var = self.haar_bn.running_var.to(torch.float64)
            gamma = self.haar_bn.weight.to(torch.float64)
            beta = self.haar_bn.bias.to(torch.float64)
            scale = (gamma / torch.sqrt(var + float(self.haar_bn.eps))).reshape(-1, 1)

            k00 = 0.5 * (m_ll + m_lh + m_hl + m_hh) * scale
            k01 = 0.5 * (m_ll + m_lh - m_hl - m_hh) * scale
            k10 = 0.5 * (m_ll - m_lh + m_hl - m_hh) * scale
            k11 = 0.5 * (m_ll - m_lh - m_hl + m_hh) * scale
            b_haar = -mean * scale.squeeze(-1) + beta

            k_eq[:, :, 1, 1] += k00
            k_eq[:, :, 1, 2] += k01
            k_eq[:, :, 2, 1] += k10
            k_eq[:, :, 2, 2] += k11
            b_eq += b_haar

            deployed = nn.Conv2d(self.c1, self.c2, kernel_size=3, stride=2, padding=1, bias=True).to(
                device=device, dtype=dtype
            )
            deployed.weight.copy_(k_eq.to(dtype))
            deployed.bias.copy_(b_eq.to(dtype))
            self.conv = deployed.requires_grad_(False)
            for attr in ("bn", "haar_down", "haar_up", "haar_bn"):
                if hasattr(self, attr):
                    delattr(self, attr)
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "fused", False):
            return self.act(self.conv(x))
        y_main = self.bn(self.conv(x))
        if x.shape[-2] % 2 != 0 or x.shape[-1] % 2 != 0:
            x = F.pad(x, (0, x.shape[-1] % 2, 0, x.shape[-2] % 2), mode="constant", value=0.0)
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]
        wave = torch.cat(
            [
                0.5 * (x00 + x01 + x10 + x11),
                0.5 * (x00 + x01 - x10 - x11),
                0.5 * (x00 - x01 + x10 - x11),
                0.5 * (x00 - x01 - x10 + x11),
            ],
            dim=1,
        )
        y_haar = self.haar_bn(self.haar_up(self.haar_down(wave)))
        return self.act(y_main + y_haar)


class LaplacianFoldRepConv(nn.Module):
    """
    Native 2-branch `RepConv(bn=False)` augmented with a `fork_rng` + `ZeroBN` zero-DC `3x3`
    Laplacian edge-sharpening branch (`I - 1/9 * J_3x3 -> Conv1x1`), collapsing into 1 `Conv3x3`.
    """

    def __init__(self, c: int):
        super().__init__()
        from ultralytics.nn.modules.conv import RepConv

        self.c = int(c)
        base = RepConv(self.c, self.c, k=3, s=1, p=1, bn=False)
        self.conv1 = base.conv1
        self.conv2 = base.conv2
        self.act = base.act

        lap_3x3 = torch.full((1, 1, 3, 3), -1.0 / 9.0, dtype=torch.float32)
        lap_3x3[0, 0, 1, 1] = 8.0 / 9.0
        self.register_buffer("lap_base", lap_3x3, persistent=False)

        with torch.random.fork_rng(devices=[]):
            self.lap_pw = nn.Conv2d(self.c, self.c, kernel_size=1, stride=1, padding=0, bias=False)
            self.lap_bn = nn.BatchNorm2d(self.c)
            nn.init.zeros_(self.lap_bn.weight)
            nn.init.zeros_(self.lap_bn.bias)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        with torch.no_grad():
            device = self.conv1.conv.weight.device
            dtype = self.conv1.conv.weight.dtype

            k3, b3 = _fuse_conv_bn_tensors(self.conv1.conv.weight, self.conv1.bn, self.conv1.conv.bias)
            k1, b1 = _fuse_conv_bn_tensors(self.conv2.conv.weight, self.conv2.bn, self.conv2.conv.bias)

            w_pw, b_lap = _fuse_conv_bn_tensors(self.lap_pw.weight, self.lap_bn, None)
            lap_mat = self.lap_base.to(device=device, dtype=torch.float64)
            k_lap = (w_pw.to(torch.float64) * lap_mat).to(dtype)

            k_eq = k3 + F.pad(k1, [1, 1, 1, 1]) + k_lap
            b_eq = b3 + b1 + b_lap

            deployed = nn.Conv2d(self.c, self.c, kernel_size=3, stride=1, padding=1, bias=True).to(
                device=device, dtype=dtype
            )
            deployed.weight.copy_(k_eq)
            deployed.bias.copy_(b_eq)
            self.conv = deployed.requires_grad_(False)
            for attr in ("conv1", "conv2", "lap_pw", "lap_bn", "lap_base"):
                if hasattr(self, attr):
                    delattr(self, attr)
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "fused", False):
            return self.act(self.conv(x))
        dw_w = self.lap_base.to(device=x.device, dtype=x.dtype).expand(self.c, 1, 3, 3)
        x_lap = F.conv2d(x, dw_w, stride=1, padding=1, groups=self.c)
        return self.act(self.conv1(x) + self.conv2(x) + self.lap_bn(self.lap_pw(x_lap)))


class LaplacianFoldRepC3(nn.Module):
    """Drop-in `RepC3` with exact RNG parity and zero-cost `LaplacianFoldRepConv` inner blocks."""

    def __init__(self, c1: int, c2: int, n: int = 3, e: float = 0.5):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv

        c1, c2, n = int(c1), int(c2), int(n)
        c_ = int(c2 * float(e))
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.m = nn.Sequential(*[LaplacianFoldRepConv(c_) for _ in range(n)])
        self.cv3 = Conv(c_, c2, 1, 1) if c_ != c2 else nn.Identity()
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        for proj in (self.cv1, self.cv2, self.cv3):
            if hasattr(proj, "bn") and isinstance(proj.bn, nn.BatchNorm2d):
                proj.conv = _fuse_conv_bn_to_conv(proj.conv, proj.bn)
                delattr(proj, "bn")
                proj.forward = proj.forward_fuse
        for blk in self.m:
            blk.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))
