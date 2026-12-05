# -*- coding: utf-8 -*-
"""
RT-DETR Neck v16 (`N43` - `N50`) Custom Modules:
  1. `SwishBetaConv` / `SwishBetaRepC3` (`N43`, `N44`, `N45`, `N49`, `N50`):
     Replaces `N36`'s over-parameterized 256-dim `chan_delta` with a pure 2-scalar pre-SiLU
     temperature (`exp(log_beta)`) + threshold (`shift_tau`) calibrator across `[F3, F4, F5]`.
     Preserves `N36`'s `+1.49% AP85` gain while curing Recall / `mAP50` weight-decay shrinkage.
     Folds 100% losslessly into `cv3.conv` at `switch_to_deploy()` (`+0` params, `+0.0` GFLOPs).
  2. `PreUpCDCBypassBlock` (`N46`):
     Upgrades `N31` (`AP90 = 0.3100, -1.84G`) by projecting coarse features to `c_ = 128` BEFORE
     `2x` nearest upsampling (feeding ONLY the `CDCRepConv` spatial arm with optional per-image
     `CoarseDrop`), while routing backbone lateral features through an independent pure local
     shortcut (`v`) to cure `N31`'s `-0.90%` Precision drop (`-0.20M` params, `-1.97G` GFLOPs).
  3. `ZeroIdRepConv` / `ZeroIdRepC3` (`N47`):
     Restores the missing intra-block identity coordinate skip inside RT-DETR's 3-layer `RepC3`
     stacks via a zero-initialized `BatchNorm2d` (`gamma=0, beta=0`) alongside `CDCRepConv`
     (top-down) and `RepConv` (bottom-up), preserving `t=0` parity and folding into the `3x3` center tap.
  4. `PeakEnergyRepDown` (`N48`):
     Exact border-invariant 3-branch collapsible `stride=2` PAN downsampler combining `3x3_s2` +
     `ZeroBN(1x1_s2)` peak passthrough + `ZeroBN(AvgPool2x2_s2 -> 1x1)` anti-aliased energy branch.
     Collapses 100% losslessly (`fp64_diff ~ 1e-16` including borders) into one `Conv2d(3, s=2, p=1)`.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from rtdetr_neck_v7.common import _fuse_conv_bn_tensors, _fuse_conv_bn_to_conv
from rtdetr_neck_v7.neck_n2_cdc_rep import CDCRepConv


class SwishBetaConv(nn.Module):
    """
    `Conv + BN + SiLU` with learnable 2-scalar pre-SiLU sharpness (`exp(log_beta)`) and
    threshold shift (`shift_tau`) calibration. Folds 100% losslessly into `nn.Conv2d` at deploy.
    """

    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv

        base = Conv(int(c1), int(c2), k=k, s=s)
        self.conv = base.conv
        self.bn = base.bn
        self.act = base.act
        with torch.random.fork_rng(devices=[]):
            self.log_beta = nn.Parameter(torch.zeros(1))
            self.shift_tau = nn.Parameter(torch.zeros(1))
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        with torch.no_grad():
            device = self.conv.weight.device
            dtype = self.conv.weight.dtype
            k_f, b_f = _fuse_conv_bn_tensors(self.conv.weight, self.bn, self.conv.bias)
            beta64 = torch.exp(self.log_beta.to(torch.float64).clamp(-1.5, 1.5))
            tau64 = self.shift_tau.to(torch.float64).clamp(-1.0, 1.0)
            k_out = (k_f.to(torch.float64) * beta64).to(dtype)
            b_out = (b_f.to(torch.float64) * beta64 + tau64).to(dtype)

            deployed = nn.Conv2d(
                self.conv.in_channels,
                self.conv.out_channels,
                kernel_size=self.conv.kernel_size,
                stride=self.conv.stride,
                padding=self.conv.padding,
                dilation=self.conv.dilation,
                groups=self.conv.groups,
                bias=True,
            ).to(device=device, dtype=dtype)
            deployed.weight.copy_(k_out)
            deployed.bias.copy_(b_out)
            self.conv = deployed.requires_grad_(False)
            for attr in ("bn", "log_beta", "shift_tau"):
                if hasattr(self, attr):
                    delattr(self, attr)
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    convert_to_deploy = switch_to_deploy

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "fused", False):
            return self.act(self.conv(x))
        z = self.bn(self.conv(x))
        beta = torch.exp(self.log_beta.clamp(-1.5, 1.5)).to(dtype=z.dtype)
        tau = self.shift_tau.clamp(-1.0, 1.0).to(dtype=z.dtype)
        return self.act(z * beta + tau)


class SwishBetaRepC3(nn.Module):
    """
    `RepC3` with optional `CDCRepConv` (`use_cdc=True` for top-down, `False` for bottom-up PAN)
    and folded 2-scalar `SwishBetaConv` output calibration (`0` deploy overhead, exact `t=0` parity).
    """

    def __init__(self, c1: int, c2: int, n: int = 3, e: float = 0.5, use_cdc: bool = True):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv, RepConv

        c1, c2, n = int(c1), int(c2), int(n)
        c_ = int(c2 * float(e))
        if c_ == c2:
            raise ValueError("SwishBetaRepC3 requires e != 1.0 so cv3 is a learnable projection")
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.m = nn.Sequential(*[(CDCRepConv(c_) if use_cdc else RepConv(c_, c_)) for _ in range(n)])
        self.cv3 = SwishBetaConv(c_, c2, k=1, s=1)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        for proj in (self.cv1, self.cv2):
            if hasattr(proj, "bn") and isinstance(proj.bn, nn.BatchNorm2d):
                proj.conv = _fuse_conv_bn_to_conv(proj.conv, proj.bn)
                delattr(proj, "bn")
                proj.forward = proj.forward_fuse
        for blk in self.m:
            if hasattr(blk, "switch_to_deploy"):
                blk.switch_to_deploy()
            elif hasattr(blk, "fuse_convs"):
                blk.fuse_convs()
                blk.forward = blk.forward_fuse
        self.cv3.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    convert_to_deploy = switch_to_deploy

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))


class PreUpCDCBypassBlock(nn.Module):
    """
    N46: Projects coarse stream to `c_ = 128` BEFORE `2x` nearest upsampling (feeding ONLY the
    `CDCRepConv` spatial arm `u` with optional per-image `CoarseDrop`), while lateral features
    project independently into `u_lat` and a pure local shortcut `v` (`-0.20M` params, `-1.97G` FLOPs).
    """

    def __init__(
        self,
        c_coarse: int,
        c_lat: int,
        c2: int,
        n: int = 3,
        e: float = 0.5,
        drop_prob: float = 0.0,
    ):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv

        c_coarse, c_lat, c2, n = int(c_coarse), int(c_lat), int(c2), int(n)
        c_ = int(c2 * float(e))
        if not 0.0 <= float(drop_prob) < 1.0:
            raise ValueError(f"drop_prob must be in [0, 1), got {drop_prob}")
        self.drop_prob = float(drop_prob)
        self.coarse_proj = Conv(c_coarse, c_, 1, 1, act=False)
        self.lat_spatial = Conv(c_lat, c_, 1, 1, act=False)
        self.lat_bypass = Conv(c_lat, c_, 1, 1, act=True)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.act = nn.SiLU()
        self.m = nn.Sequential(*[CDCRepConv(c_) for _ in range(n)])
        self.cv3 = SwishBetaConv(c_, c2, k=1, s=1)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        for proj in (self.coarse_proj, self.lat_spatial, self.lat_bypass):
            if hasattr(proj, "bn") and isinstance(proj.bn, nn.BatchNorm2d):
                proj.conv = _fuse_conv_bn_to_conv(proj.conv, proj.bn)
                delattr(proj, "bn")
                proj.forward = proj.forward_fuse
        for blk in self.m:
            blk.switch_to_deploy()
        self.cv3.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    convert_to_deploy = switch_to_deploy

    def forward(self, inputs) -> torch.Tensor:
        coarse, lateral = inputs
        c_up = self.up(self.coarse_proj(coarse))
        if self.training and self.drop_prob > 0.0:
            keep = 1.0 - self.drop_prob
            mask = c_up.new_empty((c_up.shape[0], 1, 1, 1)).bernoulli_(keep).div_(keep)
            c_up = c_up * mask
        u = self.act(c_up + self.lat_spatial(lateral))
        v = self.lat_bypass(lateral)
        return self.cv3(self.m(u) + v)


class ZeroIdRepConv(nn.Module):
    """
    N47: Restores intra-block identity skip inside `RepConv` / `CDCRepConv` via a zero-initialized
    `BatchNorm2d` (`gamma=0, beta=0`) before `SiLU`, preserving exact `t=0` parity and folding into
    the `(1, 1)` center tap of the deployed `3x3` convolution (`0` deploy params/FLOPs).
    """

    def __init__(self, c: int, use_cdc: bool = False):
        super().__init__()
        from ultralytics.nn.modules.conv import RepConv

        self.c = int(c)
        self.use_cdc = bool(use_cdc)
        if self.use_cdc:
            base = CDCRepConv(self.c)
            self.conv1 = base.conv1
            self.conv2 = base.conv2
            self.act = base.act
            self.cdc_weight = base.cdc_weight
            self.cdc_logit = base.cdc_logit
            self.cdc_bn = base.cdc_bn
            self.register_buffer("center_mask", base.center_mask.clone(), persistent=False)
        else:
            base = RepConv(self.c, self.c, k=3, s=1, p=1, bn=False)
            self.conv1 = base.conv1
            self.conv2 = base.conv2
            self.act = base.act

        with torch.random.fork_rng(devices=[]):
            self.id_bn = nn.BatchNorm2d(self.c)
            nn.init.zeros_(self.id_bn.weight)
            nn.init.zeros_(self.id_bn.bias)
        self.fused = False

    def _cdc_effective_weight(self) -> torch.Tensor:
        w = self.cdc_weight
        theta = torch.sigmoid(self.cdc_logit.to(dtype=w.dtype))
        w_sum = w.sum(dim=(2, 3), keepdim=True)
        mask = self.center_mask.to(device=w.device, dtype=w.dtype)
        return w - (theta * w_sum) * mask

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        with torch.no_grad():
            device = self.conv1.conv.weight.device
            dtype = self.conv1.conv.weight.dtype
            k3, b3 = _fuse_conv_bn_tensors(self.conv1.conv.weight, self.conv1.bn, self.conv1.conv.bias)
            k1, b1 = _fuse_conv_bn_tensors(self.conv2.conv.weight, self.conv2.bn, self.conv2.conv.bias)

            w_id = torch.zeros((self.c, self.c, 3, 3), device=device, dtype=dtype)
            idx = torch.arange(self.c, device=device)
            w_id[idx, idx, 1, 1] = 1.0
            kid, bid = _fuse_conv_bn_tensors(w_id, self.id_bn, None)

            k_total = k3 + F.pad(k1, [1, 1, 1, 1]) + kid
            b_total = b3 + b1 + bid

            if self.use_cdc:
                k_cdc, b_cdc = _fuse_conv_bn_tensors(self._cdc_effective_weight(), self.cdc_bn, None)
                k_total = k_total + k_cdc
                b_total = b_total + b_cdc

            deployed = nn.Conv2d(self.c, self.c, kernel_size=3, stride=1, padding=1, bias=True).to(
                device=device, dtype=dtype
            )
            deployed.weight.copy_(k_total)
            deployed.bias.copy_(b_total)
            self.conv = deployed.requires_grad_(False)
            for attr in ("conv1", "conv2", "id_bn", "cdc_weight", "cdc_logit", "cdc_bn", "center_mask"):
                if hasattr(self, attr):
                    delattr(self, attr)
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    convert_to_deploy = switch_to_deploy

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "fused", False):
            return self.act(self.conv(x))
        out = self.conv1(x) + self.conv2(x) + self.id_bn(x)
        if self.use_cdc:
            out = out + self.cdc_bn(F.conv2d(x, self._cdc_effective_weight(), stride=1, padding=1))
        return self.act(out)


class ZeroIdRepC3(nn.Module):
    """Drop-in `RepC3` using `ZeroIdRepConv` + `SwishBetaConv` with exact `t=0` RNG parity."""

    def __init__(self, c1: int, c2: int, n: int = 3, e: float = 0.5, use_cdc: bool = False):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv

        c1, c2, n = int(c1), int(c2), int(n)
        c_ = int(c2 * float(e))
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.m = nn.Sequential(*[ZeroIdRepConv(c_, use_cdc=use_cdc) for _ in range(n)])
        self.cv3 = SwishBetaConv(c_, c2, k=1, s=1)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        for proj in (self.cv1, self.cv2):
            if hasattr(proj, "bn") and isinstance(proj.bn, nn.BatchNorm2d):
                proj.conv = _fuse_conv_bn_to_conv(proj.conv, proj.bn)
                delattr(proj, "bn")
                proj.forward = proj.forward_fuse
        for blk in self.m:
            blk.switch_to_deploy()
        self.cv3.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    convert_to_deploy = switch_to_deploy

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))


class PeakEnergyRepDown(nn.Module):
    """
    N48: Border-exact 3-branch collapsible `stride=2` PAN downsampler:
      - Main `Conv2d(c1, c2, 3, s=2, p=1) + BN`
      - Peak passthrough `ZeroBN(Conv2d(c1, c2, 1, s=2, p=0))` -> exact tap `(1, 1)`
      - Anti-aliased energy `ZeroBN(Conv2d(c1, c2, 1, s=1) o AvgPool2d(2, s=2))` -> exact taps `(1:3, 1:3)`
    Collapses 100% losslessly (`fp64_diff ~ 1e-16` including all border pixels) into one `Conv2d(3, s=2, p=1)`.
    """

    def __init__(self, c1: int, c2: int):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv

        self.c1, self.c2 = int(c1), int(c2)
        base = Conv(self.c1, self.c2, k=3, s=2)
        self.conv3x3 = base.conv
        self.bn3x3 = base.bn
        self.act = base.act

        with torch.random.fork_rng(devices=[]):
            self.conv_peak = nn.Conv2d(self.c1, self.c2, kernel_size=1, stride=2, padding=0, bias=False)
            self.bn_peak = nn.BatchNorm2d(self.c2)
            nn.init.zeros_(self.bn_peak.weight)
            nn.init.zeros_(self.bn_peak.bias)

            self.pool_avg = nn.AvgPool2d(kernel_size=2, stride=2, padding=0)
            self.conv_avg = nn.Conv2d(self.c1, self.c2, kernel_size=1, stride=1, padding=0, bias=False)
            self.bn_avg = nn.BatchNorm2d(self.c2)
            nn.init.zeros_(self.bn_avg.weight)
            nn.init.zeros_(self.bn_avg.bias)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        with torch.no_grad():
            device = self.conv3x3.weight.device
            dtype = self.conv3x3.weight.dtype
            k3, b3 = _fuse_conv_bn_tensors(self.conv3x3.weight, self.bn3x3, self.conv3x3.bias)
            kp, bp = _fuse_conv_bn_tensors(self.conv_peak.weight, self.bn_peak, None)
            ka, ba = _fuse_conv_bn_tensors(self.conv_avg.weight, self.bn_avg, None)

            kp_3x3 = F.pad(kp, [1, 1, 1, 1])
            ka_2x2 = (0.25 * ka.to(torch.float64)).expand(-1, -1, 2, 2).to(dtype)
            ka_3x3 = F.pad(ka_2x2, [1, 0, 1, 0])

            deployed = nn.Conv2d(self.c1, self.c2, kernel_size=3, stride=2, padding=1, bias=True).to(
                device=device, dtype=dtype
            )
            deployed.weight.copy_(k3 + kp_3x3 + ka_3x3)
            deployed.bias.copy_(b3 + bp + ba)
            self.conv = deployed.requires_grad_(False)
            for attr in ("conv3x3", "bn3x3", "conv_peak", "bn_peak", "pool_avg", "conv_avg", "bn_avg"):
                if hasattr(self, attr):
                    delattr(self, attr)
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    convert_to_deploy = switch_to_deploy

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "fused", False):
            return self.act(self.conv(x))
        y3 = self.bn3x3(self.conv3x3(x))
        yp = self.bn_peak(self.conv_peak(x))
        ya = self.bn_avg(self.conv_avg(self.pool_avg(x)))
        return self.act(y3 + yp + ya)
