# -*- coding: utf-8 -*-
"""
RT-DETR Neck v14 (`N29` - `N36`) Custom Modules:
  1. `MexicanHatRepConv` / `MexicanHatRepC3` (`N30`):
     Isotropic 2nd-order Laplacian-of-Gaussian (Mexican-Hat) zero-crossing surround-clamp branch
     to eliminate `<16 px` tiny-UAV bounding-box width/height halo bloat (`0` deploy params/FLOPs).
  2. `PreUpScaleNormBlock` (`N31`):
     Pushes coarse `1x1` projection before `2x` nearest upsampling with decoupled per-scale BatchNorms,
     eliminating `512`-channel `Concat` tensors and cutting parameters (`-0.13M`) & FLOPs (`-1.84G`).
  3. `LocalContrastRepConv` / `LocalContrastRepC3` (`N32`):
     Channel-wise `x - sigmoid(alpha)*AvgPool3x3(x)` local background SNR contrast branch that folds
     100% losslessly into the main `3x3` convolution at `switch_to_deploy()` (`0` deploy params/FLOPs).
  4. `AnisoClampRepConv` / `AnisoClampRepC3` (`N33`):
     Decoupled horizontal `1x3` `[-1, 2, -1]` and vertical `3x1` `[[-1], [2], [-1]]` curvature-clamp
     branches tailored for UAV aspect ratios, folding into a single `3x3` conv (`0` deploy params/FLOPs).
  5. `LatentCDCBypassRepC3` (`N34`):
     Spatial `CDCRepConv` arm on `[coarse, lateral]` + pure local `L3` shortcut bypass, outputting
     the `128`-channel latent tensor `H` directly to both PAN downsample and decoder projection (`-0.33M / -1.36G`).
  6. `ScaleTempRepC3` (`N36`):
     Pre-activation learnable scale-level log-temperature + channel affine calibration across `[F3, F4, F5]`
     to balance Top-300 encoder query competition, folding losslessly into `cv3` (`0` deploy params/FLOPs).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from rtdetr_neck_v7.common import _fuse_conv_bn_tensors, _fuse_conv_bn_to_conv
from rtdetr_neck_v7.neck_n2_cdc_rep import CDCRepConv


class MexicanHatRepConv(nn.Module):
    """
    Native `RepConv(bn=False)` + `ZeroBN` 2nd-order Mexican-Hat (LoG) zero-crossing surround-clamp branch.
    Strict zero-sum kernel (`center=+12, axial=-2, corner=-1` normalized + residual zero-mean adaptation)
    collapses 100% losslessly into a single `nn.Conv2d(c, c, 3, 1, 1, bias=True)` at deployment.
    """

    def __init__(self, c: int, init_logit: float = 2.0):
        super().__init__()
        from ultralytics.nn.modules.conv import RepConv

        self.c = int(c)
        base = RepConv(self.c, self.c, k=3, s=1, p=1, bn=False)
        self.conv1 = base.conv1
        self.conv2 = base.conv2
        self.act = base.act

        log_template = torch.tensor(
            [[-1.0, -2.0, -1.0], [-2.0, 12.0, -2.0], [-1.0, -2.0, -1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3) / 12.0
        self.register_buffer("log_template", log_template, persistent=False)

        with torch.random.fork_rng(devices=[]):
            self.mh_amp = nn.Parameter(torch.empty(self.c, self.c, 1, 1))
            nn.init.kaiming_uniform_(self.mh_amp, a=math.sqrt(5))
            self.mh_res = nn.Parameter(torch.empty(self.c, self.c, 3, 3))
            nn.init.kaiming_uniform_(self.mh_res, a=math.sqrt(5))
            self.mh_logit = nn.Parameter(torch.full((self.c, 1, 1, 1), float(init_logit)))
            self.mh_bn = nn.BatchNorm2d(self.c)
            nn.init.zeros_(self.mh_bn.weight)
            nn.init.zeros_(self.mh_bn.bias)
        self.fused = False

    def _effective_mh_weight(self) -> torch.Tensor:
        tmpl = self.log_template.to(device=self.mh_amp.device, dtype=self.mh_amp.dtype)
        theta = torch.sigmoid(self.mh_logit.to(dtype=self.mh_amp.dtype))
        res_zero = self.mh_res - self.mh_res.mean(dim=(2, 3), keepdim=True)
        return self.mh_amp * tmpl + (1.0 - theta) * res_zero

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        with torch.no_grad():
            device = self.conv1.conv.weight.device
            dtype = self.conv1.conv.weight.dtype
            k3, b3 = _fuse_conv_bn_tensors(self.conv1.conv.weight, self.conv1.bn, self.conv1.conv.bias)
            k1, b1 = _fuse_conv_bn_tensors(self.conv2.conv.weight, self.conv2.bn, self.conv2.conv.bias)
            k_mh, b_mh = _fuse_conv_bn_tensors(self._effective_mh_weight(), self.mh_bn, None)

            deployed = nn.Conv2d(self.c, self.c, kernel_size=3, stride=1, padding=1, bias=True).to(
                device=device, dtype=dtype
            )
            deployed.weight.copy_(k3 + F.pad(k1, [1, 1, 1, 1]) + k_mh)
            deployed.bias.copy_(b3 + b1 + b_mh)
            self.conv = deployed.requires_grad_(False)
            for attr in ("conv1", "conv2", "mh_amp", "mh_res", "mh_logit", "mh_bn", "log_template"):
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
        y_mh = self.mh_bn(F.conv2d(x, self._effective_mh_weight(), stride=1, padding=1))
        return self.act(self.conv1(x) + self.conv2(x) + y_mh)


class MexicanHatRepC3(nn.Module):
    """Drop-in `RepC3` using `MexicanHatRepConv` with exact parent RNG parity."""

    def __init__(self, c1: int, c2: int, n: int = 3, e: float = 0.5):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv

        c1, c2, n = int(c1), int(c2), int(n)
        c_ = int(c2 * float(e))
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.m = nn.Sequential(*[MexicanHatRepConv(c_) for _ in range(n)])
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

    convert_to_deploy = switch_to_deploy

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))


class PreUpScaleNormBlock(nn.Module):
    """
    N31: Projects coarse features BEFORE 2x nearest upsampling with scale-independent BatchNorm,
    eliminating 512-channel high-res Concat tensors while balancing coarse/fine variance.
    """

    def __init__(self, c_coarse: int, c_lat: int, c2: int, n: int = 3, e: float = 0.5):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv, RepConv

        c_coarse, c_lat, c2, n = int(c_coarse), int(c_lat), int(c2), int(n)
        c_ = int(c2 * float(e))
        self.coarse_proj = Conv(c_coarse, 2 * c_, 1, 1, act=False)
        self.lateral_proj = Conv(c_lat, 2 * c_, 1, 1, act=False)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.act = nn.SiLU()
        self.m = nn.Sequential(*[RepConv(c_, c_) for _ in range(n)])
        self.cv3 = Conv(c_, c2, 1, 1) if c_ != c2 else nn.Identity()
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        for proj in (self.coarse_proj, self.lateral_proj, self.cv3):
            if hasattr(proj, "bn") and isinstance(proj.bn, nn.BatchNorm2d):
                proj.conv = _fuse_conv_bn_to_conv(proj.conv, proj.bn)
                delattr(proj, "bn")
                proj.forward = proj.forward_fuse
        for blk in self.m:
            if hasattr(blk, "fuse_convs"):
                blk.fuse_convs()
                blk.forward = blk.forward_fuse
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    convert_to_deploy = switch_to_deploy

    def forward(self, inputs) -> torch.Tensor:
        coarse, lateral = inputs
        u, v = self.act(self.up(self.coarse_proj(coarse)) + self.lateral_proj(lateral)).chunk(2, dim=1)
        return self.cv3(self.m(u) + v)


class LocalContrastRepConv(nn.Module):
    """
    N32: Native `RepConv` + `ZeroBN` channel-wise local contrast branch (`x - sigmoid(logit)*AvgPool3x3(x)`).
    Folds 100% losslessly into the single `3x3` dense convolution at deployment.
    """

    def __init__(self, c: int, init_logit: float = 2.0):
        super().__init__()
        from ultralytics.nn.modules.conv import RepConv

        self.c = int(c)
        base = RepConv(self.c, self.c, k=3, s=1, p=1, bn=False)
        self.conv1 = base.conv1
        self.conv2 = base.conv2
        self.act = base.act

        center_mask = torch.zeros((1, 1, 3, 3), dtype=torch.float32)
        center_mask[0, 0, 1, 1] = 1.0
        self.register_buffer("center_mask", center_mask, persistent=False)

        with torch.random.fork_rng(devices=[]):
            self.lc_scale = nn.Parameter(torch.ones(self.c, 1, 1, 1))
            self.lc_logit = nn.Parameter(torch.full((self.c, 1, 1, 1), float(init_logit)))
            self.lc_bn = nn.BatchNorm2d(self.c)
            nn.init.zeros_(self.lc_bn.weight)
            nn.init.zeros_(self.lc_bn.bias)
        self.fused = False

    def _dw_kernel(self) -> torch.Tensor:
        mask = self.center_mask.to(device=self.lc_scale.device, dtype=self.lc_scale.dtype)
        beta = torch.sigmoid(self.lc_logit.to(dtype=self.lc_scale.dtype))
        return self.lc_scale * (mask - (beta / 9.0))

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        with torch.no_grad():
            device = self.conv1.conv.weight.device
            dtype = self.conv1.conv.weight.dtype
            k3, b3 = _fuse_conv_bn_tensors(self.conv1.conv.weight, self.conv1.bn, self.conv1.conv.bias)
            k1, b1 = _fuse_conv_bn_tensors(self.conv2.conv.weight, self.conv2.bn, self.conv2.conv.bias)

            k_dw = self._dw_kernel()  # [c, 1, 3, 3]
            w_dense = torch.zeros((self.c, self.c, 3, 3), device=device, dtype=dtype)
            idx = torch.arange(self.c, device=device)
            w_dense[idx, idx] = k_dw[:, 0]
            k_lc, b_lc = _fuse_conv_bn_tensors(w_dense, self.lc_bn, None)

            deployed = nn.Conv2d(self.c, self.c, kernel_size=3, stride=1, padding=1, bias=True).to(
                device=device, dtype=dtype
            )
            deployed.weight.copy_(k3 + F.pad(k1, [1, 1, 1, 1]) + k_lc)
            deployed.bias.copy_(b3 + b1 + b_lc)
            self.conv = deployed.requires_grad_(False)
            for attr in ("conv1", "conv2", "lc_scale", "lc_logit", "lc_bn", "center_mask"):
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
        y_lc = self.lc_bn(F.conv2d(x, self._dw_kernel(), stride=1, padding=1, groups=self.c))
        return self.act(self.conv1(x) + self.conv2(x) + y_lc)


class LocalContrastRepC3(nn.Module):
    """Drop-in `RepC3` using `LocalContrastRepConv` with exact parent RNG parity."""

    def __init__(self, c1: int, c2: int, n: int = 3, e: float = 0.5):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv

        c1, c2, n = int(c1), int(c2), int(n)
        c_ = int(c2 * float(e))
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.m = nn.Sequential(*[LocalContrastRepConv(c_) for _ in range(n)])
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

    convert_to_deploy = switch_to_deploy

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))


class AnisoClampRepConv(nn.Module):
    """
    N33: Native `RepConv` + `ZeroBN` decoupled 1D horizontal (`1x3` `[-1, 2, -1]`) and vertical
    (`3x1` `[[-1], [2], [-1]]`) curvature-clamp branches for independent width/height boundary tightening.
    Folds 100% losslessly into the single `3x3` convolution at deployment.
    """

    def __init__(self, c: int):
        super().__init__()
        from ultralytics.nn.modules.conv import RepConv

        self.c = int(c)
        base = RepConv(self.c, self.c, k=3, s=1, p=1, bn=False)
        self.conv1 = base.conv1
        self.conv2 = base.conv2
        self.act = base.act

        h_basis = torch.zeros((1, 1, 3, 3), dtype=torch.float32)
        h_basis[0, 0, 1, :] = torch.tensor([-0.5, 1.0, -0.5])
        v_basis = torch.zeros((1, 1, 3, 3), dtype=torch.float32)
        v_basis[0, 0, :, 1] = torch.tensor([-0.5, 1.0, -0.5])
        self.register_buffer("h_basis", h_basis, persistent=False)
        self.register_buffer("v_basis", v_basis, persistent=False)

        with torch.random.fork_rng(devices=[]):
            self.w_horiz = nn.Parameter(torch.empty(self.c, self.c, 1, 1))
            self.w_vert = nn.Parameter(torch.empty(self.c, self.c, 1, 1))
            nn.init.kaiming_uniform_(self.w_horiz, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.w_vert, a=math.sqrt(5))
            self.clamp_bn = nn.BatchNorm2d(self.c)
            nn.init.zeros_(self.clamp_bn.weight)
            nn.init.zeros_(self.clamp_bn.bias)
        self.fused = False

    def _clamp_kernel(self) -> torch.Tensor:
        hb = self.h_basis.to(device=self.w_horiz.device, dtype=self.w_horiz.dtype)
        vb = self.v_basis.to(device=self.w_vert.device, dtype=self.w_vert.dtype)
        return self.w_horiz * hb + self.w_vert * vb

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        with torch.no_grad():
            device = self.conv1.conv.weight.device
            dtype = self.conv1.conv.weight.dtype
            k3, b3 = _fuse_conv_bn_tensors(self.conv1.conv.weight, self.conv1.bn, self.conv1.conv.bias)
            k1, b1 = _fuse_conv_bn_tensors(self.conv2.conv.weight, self.conv2.bn, self.conv2.conv.bias)
            k_cl, b_cl = _fuse_conv_bn_tensors(self._clamp_kernel(), self.clamp_bn, None)

            deployed = nn.Conv2d(self.c, self.c, kernel_size=3, stride=1, padding=1, bias=True).to(
                device=device, dtype=dtype
            )
            deployed.weight.copy_(k3 + F.pad(k1, [1, 1, 1, 1]) + k_cl)
            deployed.bias.copy_(b3 + b1 + b_cl)
            self.conv = deployed.requires_grad_(False)
            for attr in ("conv1", "conv2", "w_horiz", "w_vert", "clamp_bn", "h_basis", "v_basis"):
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
        y_cl = self.clamp_bn(F.conv2d(x, self._clamp_kernel(), stride=1, padding=1))
        return self.act(self.conv1(x) + self.conv2(x) + y_cl)


class AnisoClampRepC3(nn.Module):
    """Drop-in `RepC3` using `AnisoClampRepConv` with exact parent RNG parity."""

    def __init__(self, c1: int, c2: int, n: int = 3, e: float = 0.5):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv

        c1, c2, n = int(c1), int(c2), int(n)
        c_ = int(c2 * float(e))
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.m = nn.Sequential(*[AnisoClampRepConv(c_) for _ in range(n)])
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

    convert_to_deploy = switch_to_deploy

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))


class LatentCDCBypassRepC3(nn.Module):
    """
    N34: Spatial `CDCRepConv` arm reads `[coarse, lateral]`, bypass shortcut reads ONLY local `lateral` (`L3`),
    and outputs the `c2`-channel (`128`) latent representation `H` directly (`-0.33M` params, `-1.36G` FLOPs).
    """

    def __init__(self, c1: int, c2: int, n: int = 3, e: float = 1.0):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv

        c1, c2, n = int(c1), int(c2), int(n)
        c_ = int(c2 * float(e))
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1 // 2, c_, 1, 1)
        self.m = nn.Sequential(*[CDCRepConv(c_) for _ in range(n)])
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

    convert_to_deploy = switch_to_deploy

    def forward(self, inputs) -> torch.Tensor:
        merged, lateral = inputs
        return self.cv3(self.m(self.cv1(merged)) + self.cv2(lateral))


class ScaleTempRepC3(nn.Module):
    """
    N36: Pre-activation learnable scale-level log-temperature + channel affine calibration
    on top of `CDCRepConv` (`use_cdc=True`) or `RepConv` (`use_cdc=False`).
    Folds 100% losslessly into `self.cv3.conv` weight & bias at deployment (`+0` params, `+0.0` GFLOPs).
    """

    def __init__(self, c1: int, c2: int, n: int = 3, e: float = 0.5, use_cdc: bool = True):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv, RepConv

        c1, c2, n = int(c1), int(c2), int(n)
        c_ = int(c2 * float(e))
        if c_ == c2:
            raise ValueError("ScaleTempRepC3 requires a Conv cv3 output projection (e != 1.0)")
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.m = nn.Sequential(*[(CDCRepConv(c_) if use_cdc else RepConv(c_, c_)) for _ in range(n)])
        self.cv3 = Conv(c_, c2, 1, 1)
        with torch.random.fork_rng(devices=[]):
            self.log_temp = nn.Parameter(torch.zeros(1))
            self.chan_delta = nn.Parameter(torch.zeros(1, c2, 1, 1))
        self.fused = False

    def _scale_vector(self) -> torch.Tensor:
        temp = torch.exp(self.log_temp.clamp(-2.0, 2.0))
        return (temp * (1.0 + self.chan_delta)).view(-1)

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        with torch.no_grad():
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

            if hasattr(self.cv3, "bn") and isinstance(self.cv3.bn, nn.BatchNorm2d):
                k_cv3, b_cv3 = _fuse_conv_bn_tensors(self.cv3.conv.weight, self.cv3.bn, self.cv3.conv.bias)
                scale = self._scale_vector().to(device=k_cv3.device, dtype=k_cv3.dtype)
                k_cv3 = k_cv3 * scale.view(-1, 1, 1, 1)
                b_cv3 = b_cv3 * scale
                deployed_cv3 = nn.Conv2d(
                    self.cv3.conv.in_channels,
                    self.cv3.conv.out_channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    bias=True,
                ).to(device=k_cv3.device, dtype=k_cv3.dtype)
                deployed_cv3.weight.copy_(k_cv3)
                deployed_cv3.bias.copy_(b_cv3)
                self.cv3.conv = deployed_cv3.requires_grad_(False)
                delattr(self.cv3, "bn")
                self.cv3.forward = self.cv3.forward_fuse

            for attr in ("log_temp", "chan_delta"):
                if hasattr(self, attr):
                    delattr(self, attr)
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    convert_to_deploy = switch_to_deploy

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.m(self.cv1(x)) + self.cv2(x)
        if getattr(self, "fused", False):
            return self.cv3(h)
        z = self.cv3.bn(self.cv3.conv(h))
        scale = self._scale_vector().to(device=z.device, dtype=z.dtype).view(1, -1, 1, 1)
        return self.cv3.act(z * scale)
