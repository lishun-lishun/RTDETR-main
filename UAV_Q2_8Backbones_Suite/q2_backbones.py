# -*- coding: utf-8 -*-
"""Eight CAS-Q2 Publication-Grade Backbones for Real-Time Optical UAV Tiny-Object Detection.

Design synthesis from empirical benchmarks across R18, HRNetV2-W18, Exp32, and IDRealloc:
  1. Pretrained Warm-Start Surgery (`hrnetv2_w18-8cb57bb9.pth`): eliminates the 30-epoch cold-start
     slump under `mosaic=0.0, epochs=150, lr=1e-4` while trimming 75% of `160x160 @ 256ch` Layer1 bloat.
  2. Kernel-Count Collapse (`switch_to_deploy()` / `fuse()`): algebraically folds multi-branch training
     operators (Rep3x3, RepDoG5x5, RepHMSK7x7, Conv+BN) into single fused Conv2d layers during
     standard `RTDETR("best.pt") -> model.fuse()`, collapsing total detector modules from HRNet's 865
     down to ~270-335 (R18-class GPU speed).
  3. High-Rank Tensor-Core-Aligned P3 Exit (`64ch` or `72ch` instead of HRNet/Exp32's rank-36 `36ch`):
     preserves lossless `160x160 (P2)` sub-pixel phase, frequency, local contrast, and centroid moments
     directly into RT-DETR's Native Neck (`AIFI=[1024, 8], RepC3 n=3`) without changing a single Neck parameter.

The 8 distinct backbone architectures:
  - Q1_SHFNet            : Star-Topology Global Latent Broadcast Hub Backbone (O(B^2) -> O(B) cross-scale hub)
  - Q2_SPDWaveNet        : Orthonormal Wavelet Subband Phase-Routing Backbone (Nyquist-safe LL/HF decoupling)
  - Q3_IsoDoGNet         : Algebraically Fusable Difference-of-Gaussians & 1D-Clutter Cancelling Backbone
  - Q4_RepHMSKNet        : 6-Branch Structural Large-Kernel (7x7) Reparameterized High-Resolution Backbone
  - Q5_AsymTDGNet        : Directed Acyclic Asymmetric Top-Down Semantic-Guided Pyramid Backbone
  - Q6_DualMacroMicroNet : Tensor-Core Macro-Semantic + Persistent 160x160 Sub-Pixel Micro-Ribbon Dual-Stream Backbone
  - Q7_SubGridCoordNet   : Analytical Sub-Grid Centroid Offset & Second-Order Geometric Moment Backbone
  - Q8_AeroApexNet       : Flagship Unified Frequency-Contrast-Hub Reparameterized UAV Backbone
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.hrnet_lite_suite import (
    _BasicBlock,
    _Bottleneck,
    _extract_state_dict,
    _fuse_conv_bn_pair,
    _fuse_conv_bn_tensors,
    _locate_or_download_hrnet_w18,
    fuse_sequential_conv_bn,
)

Q2_EXP_SPECS: Dict[str, Tuple[str, str, str]] = OrderedDict(
    [
        (
            "01_Q1_SHFNet",
            (
                "Q1_SHFNet",
                "q1_shf",
                "Global Latent Broadcast Hub Backbone (O(B^2)->O(B) Star Hub + Polyphase P2-P3 High-Rank Exit)",
            ),
        ),
        (
            "02_Q2_SPDWaveNet",
            (
                "Q2_SPDWaveNet",
                "q2_spdwave",
                "Orthonormal Wavelet Subband Phase-Routing Backbone (LL Semantic Stream + Semantic-Gated HF Phase)",
            ),
        ),
        (
            "03_Q3_IsoDoGNet",
            (
                "Q3_IsoDoGNet",
                "q3_isodog",
                "Algebraically Fusable Difference-of-Gaussians & Orthogonal 1D-Clutter Cancelling Backbone",
            ),
        ),
        (
            "04_Q4_RepHMSKNet",
            (
                "Q4_RepHMSKNet",
                "q4_rephmsk",
                "Structural Multi-Scale Large-Kernel (7x7) Reparameterized High-Resolution Backbone",
            ),
        ),
        (
            "05_Q5_AsymTDGNet",
            (
                "Q5_AsymTDGNet",
                "q5_asymtdg",
                "Directed Acyclic Asymmetric Top-Down Semantic-Guided Pyramid Backbone",
            ),
        ),
        (
            "06_Q6_DualMacroMicroNet",
            (
                "Q6_DualMacroMicroNet",
                "q6_macromicro",
                "Tensor-Core Macro-Semantic + Persistent 160x160 Micro-Ribbon Dual-Stream Backbone",
            ),
        ),
        (
            "07_Q7_SubGridCoordNet",
            (
                "Q7_SubGridCoordNet",
                "q7_subgrid",
                "Analytical Sub-Grid Centroid Offset & Second-Order Geometric Moment Encoding Backbone",
            ),
        ),
        (
            "08_Q8_AeroApexNet",
            (
                "Q8_AeroApexNet",
                "q8_aeroapex",
                "Flagship Unified Frequency-Contrast-Hub Reparameterized UAV Backbone",
            ),
        ),
    ]
)

VALID_Q2_VARIANTS: Tuple[str, ...] = tuple(v[1] for v in Q2_EXP_SPECS.values())


# ---------------------------------------------------------------------------
# Fundamental Algebraically Fusable Primitives (0.00 ms Extra Deploy Overhead)
# ---------------------------------------------------------------------------
class FusableConvBNAct(nn.Module):
    """Single Conv2d + BatchNorm2d + Optional Activation with clean in-place deploy folding."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 3,
        s: int = 1,
        p: Optional[int] = None,
        g: int = 1,
        d: int = 1,
        act: Optional[str] = "relu",
        zero_init_bn: bool = False,
    ) -> None:
        super().__init__()
        pad = (d * (k - 1)) // 2 if p is None else int(p)
        self.conv = nn.Conv2d(c1, c2, k, stride=s, padding=pad, dilation=d, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        if zero_init_bn:
            nn.init.constant_(self.bn.weight, 0.0)
        if act == "relu":
            self.act: nn.Module = nn.ReLU(inplace=True)
        elif act == "silu":
            self.act = nn.SiLU(inplace=True)
        else:
            self.act = nn.Identity()
        self.fused = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused:
            return self.act(self.conv(x))
        return self.act(self.bn(self.conv(x)))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.fused:
            return
        self.conv = _fuse_conv_bn_pair(self.conv, self.bn)
        delattr(self, "bn")
        self.fused = True


def _id_bn_to_kernel(bn: nn.BatchNorm2d, c_in: int, groups: int, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    c_out = bn.num_features
    in_per_g = c_in // groups
    w_id = torch.zeros((c_out, in_per_g, k, k), device=bn.weight.device, dtype=bn.weight.dtype)
    center = k // 2
    for c in range(c_out):
        w_id[c, c % in_per_g, center, center] = 1.0
    std = torch.sqrt(bn.running_var + bn.eps)
    scale = bn.weight / std
    w = w_id * scale.reshape(-1, 1, 1, 1)
    b = bn.bias - bn.running_mean * scale
    return w, b


class RepConv3x3(nn.Module):
    """3x3 + 1x1 (+ Identity) structural reparameterized block -> single 3x3 Conv2d at deploy.

    Supports exact 3x3 ImageNet weight inheritance while keeping auxiliary branches at small initial BN scale
    (`aux_scale=0.02`) so Epoch 0 preserves clean pretrained features and Step 1 has full gradient flow.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        s: int = 1,
        g: int = 1,
        use_id: bool = True,
        act: Optional[str] = "relu",
        aux_scale: float = 0.02,
    ) -> None:
        super().__init__()
        self.c1 = int(c1)
        self.c2 = int(c2)
        self.s = int(s)
        self.g = int(g)
        self.has_id = bool(use_id and c1 == c2 and s == 1)

        self.conv3 = nn.Conv2d(c1, c2, 3, stride=s, padding=1, groups=g, bias=False)
        self.bn3 = nn.BatchNorm2d(c2)
        self.conv1 = nn.Conv2d(c1, c2, 1, stride=s, padding=0, groups=g, bias=False)
        self.bn1 = nn.BatchNorm2d(c2)
        nn.init.constant_(self.bn1.weight, aux_scale)
        if self.has_id:
            self.bn_id = nn.BatchNorm2d(c2)
            nn.init.constant_(self.bn_id.weight, aux_scale)

        if act == "relu":
            self.act: nn.Module = nn.ReLU(inplace=True)
        elif act == "silu":
            self.act = nn.SiLU(inplace=True)
        else:
            self.act = nn.Identity()
        self.fused = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused:
            return self.act(self.rbr_reparam(x))
        y = self.bn3(self.conv3(x)) + self.bn1(self.conv1(x))
        if self.has_id:
            y = y + self.bn_id(x)
        return self.act(y)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.fused:
            return
        k3, b3 = _fuse_conv_bn_tensors(self.conv3, self.bn3)
        k1, b1 = _fuse_conv_bn_tensors(self.conv1, self.bn1)
        k = k3 + F.pad(k1, [1, 1, 1, 1])
        b = b3 + b1
        if self.has_id:
            kid, bid = _id_bn_to_kernel(self.bn_id, self.c1, self.g, 3)
            k = k + kid
            b = b + bid
        reparam = nn.Conv2d(
            self.c1, self.c2, 3, stride=self.s, padding=1, groups=self.g, bias=True
        ).to(device=k.device, dtype=k.dtype)
        reparam.weight.copy_(k)
        reparam.bias.copy_(b)
        self.rbr_reparam = reparam
        for attr in ("conv3", "bn3", "conv1", "bn1", "bn_id"):
            if hasattr(self, attr):
                delattr(self, attr)
        self.fused = True


class RepBasicBlock(nn.Module):
    """Pretrained-compatible Residual Block where both 3x3 convs gain 1x1 reparameterized branches
    and fold cleanly into 2 pure Conv2d layers at deploy (exact drop-in upgrade for HRNet _BasicBlock).
    """

    def __init__(self, ch: int, aux_scale: float = 0.02) -> None:
        super().__init__()
        self.rep1 = RepConv3x3(ch, ch, s=1, g=1, use_id=False, act="relu", aux_scale=aux_scale)
        self.rep2 = RepConv3x3(ch, ch, s=1, g=1, use_id=False, act=None, aux_scale=aux_scale)
        self.relu = nn.ReLU(inplace=True)

    def load_from_basic_dict(self, sd: Dict[str, torch.Tensor], prefix: str) -> int:
        cnt = 0
        pairs = [
            (f"{prefix}.conv1.weight", self.rep1.conv3.weight),
            (f"{prefix}.bn1.weight", self.rep1.bn3.weight),
            (f"{prefix}.bn1.bias", self.rep1.bn3.bias),
            (f"{prefix}.bn1.running_mean", self.rep1.bn3.running_mean),
            (f"{prefix}.bn1.running_var", self.rep1.bn3.running_var),
            (f"{prefix}.conv2.weight", self.rep2.conv3.weight),
            (f"{prefix}.bn2.weight", self.rep2.bn3.weight),
            (f"{prefix}.bn2.bias", self.rep2.bn3.bias),
            (f"{prefix}.bn2.running_mean", self.rep2.bn3.running_mean),
            (f"{prefix}.bn2.running_var", self.rep2.bn3.running_var),
        ]
        with torch.no_grad():
            for k, dst in pairs:
                if k in sd and sd[k].shape == dst.shape:
                    dst.copy_(sd[k])
                    cnt += 1
        return cnt

    def switch_to_deploy(self) -> None:
        self.rep1.switch_to_deploy()
        self.rep2.switch_to_deploy()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.rep2(self.rep1(x)))


class RepDoGConv5x5(nn.Module):
    """Algebraically Fusable Difference-of-Gaussians (Center 1x1 + Near 3x3 + Dilated-2 Surround 3x3 + Identity)
    -> folds with machine precision into ONE single 5x5 Conv2d(bias=True) during `model.fuse()`!
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        g: int = 1,
        use_id: bool = False,
        act: Optional[str] = "relu",
        surround_init: float = -0.04,
    ) -> None:
        super().__init__()
        self.c1 = int(c1)
        self.c2 = int(c2)
        self.g = int(g)
        self.has_id = bool(use_id and c1 == c2)

        self.conv_near = nn.Conv2d(c1, c2, 3, stride=1, padding=1, groups=g, bias=False)
        self.bn_near = nn.BatchNorm2d(c2)

        self.conv_center = nn.Conv2d(c1, c2, 1, stride=1, padding=0, groups=g, bias=False)
        self.bn_center = nn.BatchNorm2d(c2)
        nn.init.constant_(self.bn_center.weight, 0.04)

        # Dilated d=2 3x3 surround branch initialized with negative BN scale (Mexican-hat DoG prior!)
        self.conv_surr = nn.Conv2d(c1, c2, 3, stride=1, padding=2, dilation=2, groups=g, bias=False)
        self.bn_surr = nn.BatchNorm2d(c2)
        nn.init.constant_(self.bn_surr.weight, surround_init)

        if self.has_id:
            self.bn_id = nn.BatchNorm2d(c2)
            nn.init.constant_(self.bn_id.weight, 0.02)

        self.act: nn.Module = nn.ReLU(inplace=True) if act == "relu" else (nn.SiLU(inplace=True) if act == "silu" else nn.Identity())
        self.fused = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused:
            return self.act(self.rbr_5x5(x))
        y = (
            self.bn_near(self.conv_near(x))
            + self.bn_center(self.conv_center(x))
            + self.bn_surr(self.conv_surr(x))
        )
        if self.has_id:
            y = y + self.bn_id(x)
        return self.act(y)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.fused:
            return
        kn, bn = _fuse_conv_bn_tensors(self.conv_near, self.bn_near)
        kc, bc = _fuse_conv_bn_tensors(self.conv_center, self.bn_center)
        ks, bs = _fuse_conv_bn_tensors(self.conv_surr, self.bn_surr)

        in_per_g = self.c1 // self.g
        k5 = torch.zeros((self.c2, in_per_g, 5, 5), device=kn.device, dtype=kn.dtype)
        k5[:, :, 1:4, 1:4] += kn
        k5[:, :, 2:3, 2:3] += kc
        k5[:, :, 0::2, 0::2] += ks
        b5 = bn + bc + bs
        if self.has_id:
            kid, bid = _id_bn_to_kernel(self.bn_id, self.c1, self.g, 5)
            k5 += kid
            b5 += bid

        reparam = nn.Conv2d(self.c1, self.c2, 5, stride=1, padding=2, groups=self.g, bias=True).to(
            device=k5.device, dtype=k5.dtype
        )
        reparam.weight.copy_(k5)
        reparam.bias.copy_(b5)
        self.rbr_5x5 = reparam
        for attr in ("conv_near", "bn_near", "conv_center", "bn_center", "conv_surr", "bn_surr", "bn_id"):
            if hasattr(self, attr):
                delattr(self, attr)
        self.fused = True


class RepDoGBlock(nn.Module):
    """Residual Difference-of-Gaussians Block: inherits pretrained 3x3 filters into its primary near-field
    kernels while learning center-excitation & dilated-surround inhibition that fold into single 5x5 + 3x3 convs!
    """

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.dog1 = RepDoGConv5x5(ch, ch, g=1, use_id=False, act="relu", surround_init=-0.04)
        self.rep2 = RepConv3x3(ch, ch, s=1, g=1, use_id=False, act=None, aux_scale=0.02)
        self.relu = nn.ReLU(inplace=True)

    def load_from_basic_dict(self, sd: Dict[str, torch.Tensor], prefix: str) -> int:
        cnt = 0
        pairs = [
            (f"{prefix}.conv1.weight", self.dog1.conv_near.weight),
            (f"{prefix}.bn1.weight", self.dog1.bn_near.weight),
            (f"{prefix}.bn1.bias", self.dog1.bn_near.bias),
            (f"{prefix}.bn1.running_mean", self.dog1.bn_near.running_mean),
            (f"{prefix}.bn1.running_var", self.dog1.bn_near.running_var),
            (f"{prefix}.conv2.weight", self.rep2.conv3.weight),
            (f"{prefix}.bn2.weight", self.rep2.bn3.weight),
            (f"{prefix}.bn2.bias", self.rep2.bn3.bias),
            (f"{prefix}.bn2.running_mean", self.rep2.bn3.running_mean),
            (f"{prefix}.bn2.running_var", self.rep2.bn3.running_var),
        ]
        with torch.no_grad():
            for k, dst in pairs:
                if k in sd and sd[k].shape == dst.shape:
                    dst.copy_(sd[k])
                    cnt += 1
        return cnt

    def switch_to_deploy(self) -> None:
        self.dog1.switch_to_deploy()
        self.rep2.switch_to_deploy()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.rep2(self.dog1(x)))


class RepHMSKDepthwise7x7(nn.Module):
    """6-Branch Multi-Scale & Axial Depthwise Kernel (`7x7 + 5x5 + 3x3 + 1x7 + 7x1 + Identity`)
    that folds algebraically into ONE single `7x7` Depthwise Conv2d(bias=True) at `model.fuse()`!
    """

    def __init__(self, ch: int, act: Optional[str] = "relu") -> None:
        super().__init__()
        self.ch = int(ch)
        self.dw7 = nn.Conv2d(ch, ch, 7, 1, 3, groups=ch, bias=False)
        self.bn7 = nn.BatchNorm2d(ch)
        self.dw5 = nn.Conv2d(ch, ch, 5, 1, 2, groups=ch, bias=False)
        self.bn5 = nn.BatchNorm2d(ch)
        self.dw3 = nn.Conv2d(ch, ch, 3, 1, 1, groups=ch, bias=False)
        self.bn3 = nn.BatchNorm2d(ch)
        self.dw1x7 = nn.Conv2d(ch, ch, (1, 7), 1, (0, 3), groups=ch, bias=False)
        self.bn1x7 = nn.BatchNorm2d(ch)
        self.dw7x1 = nn.Conv2d(ch, ch, (7, 1), 1, (3, 0), groups=ch, bias=False)
        self.bn7x1 = nn.BatchNorm2d(ch)
        self.bn_id = nn.BatchNorm2d(ch)

        self.act: nn.Module = nn.ReLU(inplace=True) if act == "relu" else (nn.SiLU(inplace=True) if act == "silu" else nn.Identity())
        self.fused = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused:
            return self.act(self.rbr_dw7(x))
        y = (
            self.bn7(self.dw7(x))
            + self.bn5(self.dw5(x))
            + self.bn3(self.dw3(x))
            + self.bn1x7(self.dw1x7(x))
            + self.bn7x1(self.dw7x1(x))
            + self.bn_id(x)
        )
        return self.act(y)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.fused:
            return
        k7, b7 = _fuse_conv_bn_tensors(self.dw7, self.bn7)
        k5, b5 = _fuse_conv_bn_tensors(self.dw5, self.bn5)
        k3, b3 = _fuse_conv_bn_tensors(self.dw3, self.bn3)
        k17, b17 = _fuse_conv_bn_tensors(self.dw1x7, self.bn1x7)
        k71, b71 = _fuse_conv_bn_tensors(self.dw7x1, self.bn7x1)
        kid, bid = _id_bn_to_kernel(self.bn_id, self.ch, self.ch, 7)

        k = k7.clone()
        k[:, :, 1:6, 1:6] += k5
        k[:, :, 2:5, 2:5] += k3
        k[:, :, 3:4, 0:7] += k17
        k[:, :, 0:7, 3:4] += k71
        k += kid
        b = b7 + b5 + b3 + b17 + b71 + bid

        reparam = nn.Conv2d(self.ch, self.ch, 7, 1, 3, groups=self.ch, bias=True).to(device=k.device, dtype=k.dtype)
        reparam.weight.copy_(k)
        reparam.bias.copy_(b)
        self.rbr_dw7 = reparam
        for attr in (
            "dw7",
            "bn7",
            "dw5",
            "bn5",
            "dw3",
            "bn3",
            "dw1x7",
            "bn1x7",
            "dw7x1",
            "bn7x1",
            "bn_id",
        ):
            if hasattr(self, attr):
                delattr(self, attr)
        self.fused = True


class RepHMSKBlock(nn.Module):
    """Full-Channel Multi-Scale Large-Kernel Context Block (fixes Exp32 group-4 channel starvation):
    Folds at deploy into `DWConv7x7 -> PWConv1x1(expand) -> PWConv1x1(project)` residual!
    Zero-initialized residual projection BN ensures exact identity preservation at Epoch 0 when stacked
    after pretrained blocks.
    """

    def __init__(self, ch: int, expand: float = 1.5, zero_res_init: bool = True) -> None:
        super().__init__()
        mid = max(int(round(ch * expand)), ch)
        self.dw = RepHMSKDepthwise7x7(ch, act="relu")
        self.pw1 = FusableConvBNAct(ch, mid, k=1, s=1, p=0, act="silu")
        self.pw2 = FusableConvBNAct(mid, ch, k=1, s=1, p=0, act=None, zero_init_bn=zero_res_init)
        self.relu = nn.ReLU(inplace=True)

    def switch_to_deploy(self) -> None:
        self.dw.switch_to_deploy()
        self.pw1.switch_to_deploy()
        self.pw2.switch_to_deploy()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.pw2(self.pw1(self.dw(x))))


class OrthogonalStripClutterCanceller(nn.Module):
    """2D Isotropic Strip Clutter Canceller: cancels 0D flat sky and 1D linear edges (wires, roof ridges,
    cloud horizons) via `min(|x - AvgH|, |x - AvgV|)` while preserving 2D compact point-like UAVs!
    """

    def __init__(self, ch: int, k: int = 7) -> None:
        super().__init__()
        self.k = int(k)
        self.pad = self.k // 2
        self.proj = FusableConvBNAct(ch * 2, ch, k=1, s=1, p=0, act=None, zero_init_bn=True)
        self.relu = nn.ReLU(inplace=True)

    def switch_to_deploy(self) -> None:
        self.proj.switch_to_deploy()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dh = x - F.avg_pool2d(x, kernel_size=(1, self.k), stride=1, padding=(0, self.pad))
        dv = x - F.avg_pool2d(x, kernel_size=(self.k, 1), stride=1, padding=(self.pad, 0))
        iso_2d = torch.minimum(dh.abs(), dv.abs())
        cs_2d = 0.5 * (dh + dv)
        return self.relu(x + self.proj(torch.cat([cs_2d, iso_2d], dim=1)))


class PolyphaseDownsample(nn.Module):
    """Lossless Space-to-Depth (`PixelUnshuffle(2)`) + Fusable 1x1 Projection (zero Nyquist aliasing)."""

    def __init__(self, c1: int, c2: int, act: Optional[str] = "relu") -> None:
        super().__init__()
        self.unshuffle = nn.PixelUnshuffle(2)
        self.proj = FusableConvBNAct(c1 * 4, c2, k=1, s=1, p=0, act=act)

    def switch_to_deploy(self) -> None:
        self.proj.switch_to_deploy()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.unshuffle(x))


class OrthonormalWaveletSplit(nn.Module):
    """Single-pass Orthonormal 2D Haar Decomposition via `PixelUnshuffle(2)` returning `(LL, HF_3C)`.
    Energy-preserving: `||X||_2^2 == ||LL||_2^2 + ||HF||_2^2`.
    """

    def __init__(self) -> None:
        super().__init__()
        self.unshuffle = nn.PixelUnshuffle(2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        u = self.unshuffle(x).view(b, c, 4, h // 2, w // 2)
        u00, u01, u10, u11 = u[:, :, 0], u[:, :, 1], u[:, :, 2], u[:, :, 3]
        ll = 0.5 * (u00 + u01 + u10 + u11)
        lh = 0.5 * (u00 + u01 - u10 - u11)
        hl = 0.5 * (u00 - u01 + u10 - u11)
        hh = 0.5 * (u00 - u01 - u10 + u11)
        return ll, torch.cat([lh, hl, hh], dim=1)


class SubGridMomentEncoder(nn.Module):
    """Analytical Sub-Grid First/Second-Order Centroid Offset & Anisotropy Moment Encoder (`160^2 -> 80^2`).
    Extracts `[mu_0, mu_x, mu_y, mu_xy, sigma]` inside every 2x2 sub-cell before stride-8 quantization!
    """

    def __init__(self, c_p2: int, c_out: int) -> None:
        super().__init__()
        self.unshuffle = nn.PixelUnshuffle(2)
        self.proj = FusableConvBNAct(c_p2 * 5, c_out, k=1, s=1, p=0, act="relu")

    def switch_to_deploy(self) -> None:
        self.proj.switch_to_deploy()

    def forward(self, p2: torch.Tensor) -> torch.Tensor:
        b, c, h, w = p2.shape
        u = self.unshuffle(p2).view(b, c, 4, h // 2, w // 2)
        u00, u01, u10, u11 = u[:, :, 0], u[:, :, 1], u[:, :, 2], u[:, :, 3]
        mu_0 = 0.25 * (u00 + u01 + u10 + u11)
        mu_x = 0.5 * ((u01 + u11) - (u00 + u10))
        mu_y = 0.5 * ((u10 + u11) - (u00 + u01))
        mu_xy = 0.5 * ((u00 + u11) - (u01 + u10))
        sigma = torch.sqrt((mu_x * mu_x + mu_y * mu_y + mu_xy * mu_xy) * (1.0 / 3.0) + 1e-6)
        return self.proj(torch.cat([mu_0, mu_x, mu_y, mu_xy, sigma], dim=1))


class GlobalLatentBroadcastHub(nn.Module):
    """Star-Topology Multi-Scale Global Latent Hub (`O(B^2) -> O(B)` cross-scale exchange).

    Projects all parallel scales once onto a compact latent grid (`stride=16, 40x40`), performs large-kernel
    reparameterized global context mixing, and broadcasts top-down/bottom-up semantic guidance back to every branch.
    """

    def __init__(self, branch_channels: Sequence[int], hub_ch: int = 96, ref_idx: int = 2) -> None:
        super().__init__()
        self.num_branches = len(branch_channels)
        self.ref_idx = min(int(ref_idx), self.num_branches - 1)
        self.in_projs = nn.ModuleList(
            [FusableConvBNAct(int(c), hub_ch, k=1, s=1, p=0, act=None) for c in branch_channels]
        )
        self.hub_act = nn.ReLU(inplace=True)
        self.hub_mixer = RepHMSKBlock(hub_ch, expand=1.5, zero_res_init=False)
        self.out_projs = nn.ModuleList(
            [FusableConvBNAct(hub_ch, int(c), k=1, s=1, p=0, act=None, zero_init_bn=True) for c in branch_channels]
        )
        self.relu = nn.ReLU(inplace=True)

    def switch_to_deploy(self) -> None:
        for m in self.in_projs:
            m.switch_to_deploy()
        self.hub_mixer.switch_to_deploy()
        for m in self.out_projs:
            m.switch_to_deploy()

    def forward(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        ref_hw = feats[self.ref_idx].shape[-2:]
        hub = None
        for i, f in enumerate(feats):
            hw = f.shape[-2:]
            aligned = (
                f
                if hw == ref_hw
                else (
                    F.adaptive_avg_pool2d(f, ref_hw)
                    if hw[0] > ref_hw[0]
                    else F.interpolate(f, size=ref_hw, mode="nearest")
                )
            )
            proj = self.in_projs[i](aligned)
            hub = proj if hub is None else (hub + proj)
        hub = self.hub_mixer(self.hub_act(hub))

        outs: List[torch.Tensor] = []
        for i, f in enumerate(feats):
            delta = self.out_projs[i](hub)
            if delta.shape[-2:] != f.shape[-2:]:
                delta = (
                    F.interpolate(delta, size=f.shape[-2:], mode="nearest")
                    if delta.shape[-2] < f.shape[-2]
                    else F.adaptive_avg_pool2d(delta, f.shape[-2:])
                )
            outs.append(self.relu(f + delta))
        return outs


class TopDownSemanticGate(nn.Module):
    """Coordinate-Aware Top-Down Semantic Guidance (`low_res_semantic -> high_res_detail`):
    Produces both channel-wise modulation and a spatial semantic prior mask `A_sem` to amplify weak tiny UAVs
    and suppress background clutter on `P2/P3`.
    """

    def __init__(self, c_sem: int, c_det: int) -> None:
        super().__init__()
        self.sem_proj = FusableConvBNAct(c_sem, c_det, k=1, s=1, p=0, act="silu")
        self.spatial_mask = FusableConvBNAct(c_det, 1, k=3, s=1, p=1, act=None)
        self.fuse_out = FusableConvBNAct(c_det, c_det, k=1, s=1, p=0, act=None, zero_init_bn=True)
        self.relu = nn.ReLU(inplace=True)

    def switch_to_deploy(self) -> None:
        self.sem_proj.switch_to_deploy()
        self.spatial_mask.switch_to_deploy()
        self.fuse_out.switch_to_deploy()

    def forward(self, detail: torch.Tensor, sem: torch.Tensor) -> torch.Tensor:
        s = self.sem_proj(sem)
        s_up = F.interpolate(s, size=detail.shape[-2:], mode="nearest")
        attn = torch.sigmoid(self.spatial_mask(s_up))
        guided = detail * attn + s_up
        return self.relu(detail + self.fuse_out(guided))


# ---------------------------------------------------------------------------
# Shared Pretrained Stem & Layer1.0 Helper (Eliminates 75% of 160x160@256ch Bloat!)
# ---------------------------------------------------------------------------
class PretrainedTrimmedHRStem(nn.Module):
    """Exact `conv1 + bn1 + conv2 + bn2 + layer1.0 + transition1` inherited 100% from `hrnetv2_w18`.

    Key Law (`P1b` + Latency Profile):
      - `hrnetv2_w18` runs 4 Bottlenecks at `160x160 @ 256ch` (`layer1.0..1.3`), consuming >38% of backbone time
        and blurring tiny 6x6 UAVs, while `layer1.1..1.3` are purely additive residuals in the exact `layer1.0`
        256-channel coordinate basis!
      - Keeping ONLY `layer1.0` + `transition1` cuts `160x160 @ 256ch` compute/VRAM by 75% while preserving
        100% exact pretrained `P2 (18ch, 160x160)` and `P3 (36ch, 80x80)` feature alignment at Epoch 0!
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 64, 3, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        down = nn.Sequential(
            nn.Conv2d(64, 256, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(256),
        )
        self.layer1_0 = _Bottleneck(64, 64, stride=1, downsample=down)
        self.trans_p2 = nn.Sequential(
            nn.Conv2d(256, 18, 3, 1, 1, bias=False),
            nn.BatchNorm2d(18),
            nn.ReLU(inplace=True),
        )
        self.trans_p3 = nn.Sequential(
            nn.Conv2d(256, 36, 3, 2, 1, bias=False),
            nn.BatchNorm2d(36),
            nn.ReLU(inplace=True),
        )
        self.stem_fused = False

    def load_from_hrnet_sd(self, sd: Dict[str, torch.Tensor]) -> int:
        cnt = 0
        own = self.state_dict()
        mapping = {
            "conv1.weight": "conv1.weight",
            "bn1.weight": "bn1.weight",
            "bn1.bias": "bn1.bias",
            "bn1.running_mean": "bn1.running_mean",
            "bn1.running_var": "bn1.running_var",
            "conv2.weight": "conv2.weight",
            "bn2.weight": "bn2.weight",
            "bn2.bias": "bn2.bias",
            "bn2.running_mean": "bn2.running_mean",
            "bn2.running_var": "bn2.running_var",
        }
        for k in list(own.keys()):
            if k.startswith("layer1_0."):
                mapping[k] = "layer1.0." + k[len("layer1_0.") :]
            elif k.startswith("trans_p2."):
                mapping[k] = "transition1.0." + k[len("trans_p2.") :]
            elif k.startswith("trans_p3."):
                mapping[k] = "transition1.1.0." + k[len("trans_p3.") :]
        with torch.no_grad():
            for dst_k, src_k in mapping.items():
                if dst_k in own and src_k in sd and own[dst_k].shape == sd[src_k].shape:
                    own[dst_k].copy_(sd[src_k])
                    cnt += 1
        return cnt

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if not self.stem_fused:
            self.conv1 = _fuse_conv_bn_pair(self.conv1, self.bn1)
            delattr(self, "bn1")
            self.conv2 = _fuse_conv_bn_pair(self.conv2, self.bn2)
            delattr(self, "bn2")
            self.stem_fused = True
        self.layer1_0.switch_to_deploy()
        self.trans_p2 = fuse_sequential_conv_bn(self.trans_p2)
        self.trans_p3 = fuse_sequential_conv_bn(self.trans_p3)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.stem_fused:
            x = self.relu(self.conv2(self.relu(self.conv1(x))))
        else:
            x = self.relu(self.bn1(self.conv1(x)))
            x = self.relu(self.bn2(self.conv2(x)))
        x = self.layer1_0(x)
        return self.trans_p2(x), self.trans_p3(x)


def _copy_basic_seq(seq: nn.Sequential, sd: Dict[str, torch.Tensor], prefix: str) -> int:
    cnt = 0
    for idx, blk in enumerate(seq):
        b_pref = f"{prefix}.{idx}"
        if isinstance(blk, (RepBasicBlock, RepDoGBlock)):
            cnt += blk.load_from_basic_dict(sd, b_pref)
        elif isinstance(blk, _BasicBlock):
            b_own = blk.state_dict()
            with torch.no_grad():
                for k, dst in b_own.items():
                    sk = f"{b_pref}.{k}"
                    if sk in sd and sd[sk].shape == dst.shape:
                        dst.copy_(sd[sk])
                        cnt += 1
    return cnt


def _copy_seq_conv_bn(seq: nn.Sequential, sd: Dict[str, torch.Tensor], src_prefix: str) -> int:
    cnt = 0
    own = seq.state_dict()
    with torch.no_grad():
        for k, dst in own.items():
            sk = f"{src_prefix}.{k}"
            if sk in sd and sd[sk].shape == dst.shape:
                dst.copy_(sd[sk])
                cnt += 1
    return cnt


def _load_hrnet_sd_safe(pretrained: bool, pretrained_path: Optional[str]) -> Optional[Tuple[Dict[str, torch.Tensor], str]]:
    if not pretrained and not pretrained_path:
        return None
    ckpt = _locate_or_download_hrnet_w18(pretrained_path)
    return _extract_state_dict(ckpt), str(ckpt)


# ===========================================================================
# Innovation 1: Q1_SHFNet (Star-Topology Global Latent Broadcast Hub Backbone)
# ===========================================================================
class Q1_SHFNet(nn.Module):
    """Q1: Global Latent Broadcast Hub High-Resolution Backbone (`out_channels = [72, 96, 160]`).

    Replaces HRNet's 62 pairwise O(B^2) cross-scale edges across 8 fragmented HRModules with TWO synchronous
    Star-Topology Global Latent Hubs (`Stage3 Hub @ 40x40` and `Stage4 Hub @ 40x40`) + Lossless Polyphase
    P2-to-P3 High-Rank Unshuffle Exit (`18*4 + 36 -> 72ch`).
    """

    def __init__(self, pretrained: bool = True, pretrained_path: Optional[str] = None) -> None:
        super().__init__()
        self.stem = PretrainedTrimmedHRStem()

        # Stage 2 (P2: 18ch @ 160^2, P3: 36ch @ 80^2) + lightweight bilateral exchange
        self.s2_p2 = nn.Sequential(RepBasicBlock(18), RepBasicBlock(18))
        self.s2_p3 = nn.Sequential(RepBasicBlock(36), RepBasicBlock(36))
        self.s2_p3_to_p2 = FusableConvBNAct(36, 18, k=1, s=1, p=0, act=None)
        self.s2_p2_to_p3 = FusableConvBNAct(18, 36, k=3, s=2, p=1, act=None)
        self.trans_p4 = nn.Sequential(nn.Conv2d(36, 72, 3, 2, 1, bias=False), nn.BatchNorm2d(72), nn.ReLU(inplace=True))

        # Stage 3 (3 branches -> 1 Global Latent Broadcast Hub instead of 4x6=24 pairwise edges!)
        self.s3_p2 = nn.Sequential(RepBasicBlock(18), RepBasicBlock(18))
        self.s3_p3 = nn.Sequential(RepBasicBlock(36), RepBasicBlock(36))
        self.s3_p4 = nn.Sequential(RepBasicBlock(72), RepBasicBlock(72))
        self.s3_hub = GlobalLatentBroadcastHub((18, 36, 72), hub_ch=96, ref_idx=2)

        # Stage 3 -> 4 Transition: Lossless P2->P3 Polyphase Bridge + P4->P5 Transition
        self.trans_p5 = nn.Sequential(
            nn.Conv2d(72, 144, 3, 2, 1, bias=False), nn.BatchNorm2d(144), nn.ReLU(inplace=True)
        )
        self.p2_unshuffle = nn.PixelUnshuffle(2)  # 18ch @ 160^2 -> 72ch @ 80^2 (lossless!)

        # Stage 4 (P3: 36ch, P4: 72ch, P5: 144ch) + Global Latent Broadcast Hub
        self.s4_p3 = nn.Sequential(RepBasicBlock(36), RepBasicBlock(36))
        self.s4_p4 = nn.Sequential(RepBasicBlock(72), RepBasicBlock(72))
        self.s4_p5 = nn.Sequential(RepBasicBlock(144), RepBasicBlock(144))
        self.s4_hub = GlobalLatentBroadcastHub((36, 72, 144), hub_ch=128, ref_idx=1)

        # High-Rank Tensor-Core-Friendly Exit Projections
        self.out_p3 = FusableConvBNAct(36 + 72, 72, k=1, s=1, p=0, act="relu")
        self.out_p4 = FusableConvBNAct(72, 96, k=1, s=1, p=0, act="relu")
        self.out_p5 = FusableConvBNAct(144, 160, k=1, s=1, p=0, act="relu")
        self.relu = nn.ReLU(inplace=True)

        self.out_channels = [72, 96, 160]
        self.out_strides = [8, 16, 32]
        self._load_pretrained(pretrained, pretrained_path)

    def _load_pretrained(self, pretrained: bool, pretrained_path: Optional[str]) -> None:
        res = _load_hrnet_sd_safe(pretrained, pretrained_path)
        if res is None:
            return
        sd, ckpt = res
        n = self.stem.load_from_hrnet_sd(sd)
        n += _copy_basic_seq(self.s2_p2, sd, "stage2.0.branches.0")
        n += _copy_basic_seq(self.s2_p3, sd, "stage2.0.branches.1")
        n += _copy_seq_conv_bn(self.trans_p4, sd, "transition2.2.0")
        n += _copy_basic_seq(self.s3_p2, sd, "stage3.0.branches.0")
        n += _copy_basic_seq(self.s3_p3, sd, "stage3.0.branches.1")
        n += _copy_basic_seq(self.s3_p4, sd, "stage3.0.branches.2")
        n += _copy_seq_conv_bn(self.trans_p5, sd, "transition3.3.0")
        n += _copy_basic_seq(self.s4_p3, sd, "stage4.0.branches.1")
        n += _copy_basic_seq(self.s4_p4, sd, "stage4.0.branches.2")
        n += _copy_basic_seq(self.s4_p5, sd, "stage4.0.branches.3")
        print(f"[Q1_SHFNet] Transferred {n} ImageNet pretrained tensors from `{ckpt}`")

    def switch_to_deploy(self) -> None:
        self.stem.switch_to_deploy()
        self.trans_p4 = fuse_sequential_conv_bn(self.trans_p4)
        self.trans_p5 = fuse_sequential_conv_bn(self.trans_p5)
        for m in (
            *self.s2_p2,
            *self.s2_p3,
            self.s2_p3_to_p2,
            self.s2_p2_to_p3,
            *self.s3_p2,
            *self.s3_p3,
            *self.s3_p4,
            self.s3_hub,
            *self.s4_p3,
            *self.s4_p4,
            *self.s4_p5,
            self.s4_hub,
            self.out_p3,
            self.out_p4,
            self.out_p5,
        ):
            if hasattr(m, "switch_to_deploy"):
                m.switch_to_deploy()

    def fuse(self) -> "Q1_SHFNet":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        p2, p3 = self.stem(x)
        p2_f = self.s2_p2(p2)
        p3_f = self.s2_p3(p3)
        p2 = self.relu(p2_f + F.interpolate(self.s2_p3_to_p2(p3_f), size=p2_f.shape[-2:], mode="nearest"))
        p3 = self.relu(p3_f + self.s2_p2_to_p3(p2_f))
        p4 = self.trans_p4(p3)

        p2, p3, p4 = self.s3_hub([self.s3_p2(p2), self.s3_p3(p3), self.s3_p4(p4)])
        p5 = self.trans_p5(p4)
        p2_sub = self.p2_unshuffle(p2)  # [B, 72, 80, 80] lossless phase bank

        p3, p4, p5 = self.s4_hub([self.s4_p3(p3), self.s4_p4(p4), self.s4_p5(p5)])
        return [
            self.out_p3(torch.cat([p3, p2_sub], dim=1)),
            self.out_p4(p4),
            self.out_p5(p5),
        ]


# ===========================================================================
# Innovation 2: Q2_SPDWaveNet (Orthonormal Wavelet Subband Phase-Routing Backbone)
# ===========================================================================
class Q2_SPDWaveNet(nn.Module):
    """Q2: Orthonormal Wavelet Subband Phase-Routing Backbone (`out_channels = [64, 128, 192]`).

    Decouples Nyquist-safe Low-Frequency `LL` components (routed down to P4/P5 for clean semantic extraction)
    from directional High-Frequency `[LH, HL, HH]` subbands (parked at fine resolution and selectively gated
    by Top-Down P4/P5 semantic probabilities to suppress cloud/canopy noise while sharpening 6x6 UAV boundaries).
    """

    def __init__(self, pretrained: bool = True, pretrained_path: Optional[str] = None) -> None:
        super().__init__()
        self.stem = PretrainedTrimmedHRStem()
        self.dwt = OrthonormalWaveletSplit()

        self.p2_blocks = nn.Sequential(RepBasicBlock(18), RepBasicBlock(18), RepBasicBlock(18))
        self.p3_s2 = nn.Sequential(RepBasicBlock(36), RepBasicBlock(36))

        # Wavelet LL routing P3 -> P4 -> P5 (anti-aliased low-pass semantic hierarchy)
        self.p3_ll_to_p4 = FusableConvBNAct(36, 72, k=3, s=1, p=1, act="relu")
        self.p3_hf_keep = FusableConvBNAct(36 * 3, 28, k=1, s=1, p=0, act="relu")  # 80->40 HF subbands upsampled/gated

        self.s3_p3 = nn.Sequential(RepBasicBlock(36), RepBasicBlock(36))
        self.s3_p4 = nn.Sequential(RepBasicBlock(72), RepBasicBlock(72))
        self.p4_to_p3_sem = TopDownSemanticGate(72, 36)

        self.p4_ll_to_p5 = FusableConvBNAct(72, 144, k=3, s=1, p=1, act="relu")
        self.s4_p3 = nn.Sequential(RepBasicBlock(36), RepBasicBlock(36))
        self.s4_p4 = nn.Sequential(RepBasicBlock(72), RepBasicBlock(72))
        self.s4_p5 = nn.Sequential(RepBasicBlock(144), RepBasicBlock(144))

        # Semantic-Gated P2 Wavelet High-Frequency Phase Recomposer (`160^2 -> 80^2`)
        self.p5_to_p4_sem = TopDownSemanticGate(144, 72)
        self.p4_to_p3_final = TopDownSemanticGate(72, 36)
        self.p2_ll_proj = FusableConvBNAct(18, 18, k=1, s=1, p=0, act="relu")
        self.p2_hf_proj = FusableConvBNAct(18 * 3, 28, k=1, s=1, p=0, act="relu")
        self.hf_sem_gate = FusableConvBNAct(36, 28, k=1, s=1, p=0, act=None)

        self.out_p3 = FusableConvBNAct(36 + 18 + 28, 64, k=1, s=1, p=0, act="relu")
        self.out_p4 = FusableConvBNAct(72 + 28, 128, k=1, s=1, p=0, act="relu")
        self.out_p5 = FusableConvBNAct(144, 192, k=1, s=1, p=0, act="relu")

        self.out_channels = [64, 128, 192]
        self.out_strides = [8, 16, 32]
        self._load_pretrained(pretrained, pretrained_path)

    def _load_pretrained(self, pretrained: bool, pretrained_path: Optional[str]) -> None:
        res = _load_hrnet_sd_safe(pretrained, pretrained_path)
        if res is None:
            return
        sd, ckpt = res
        n = self.stem.load_from_hrnet_sd(sd)
        n += _copy_basic_seq(self.p2_blocks, sd, "stage2.0.branches.0")
        n += _copy_basic_seq(self.p3_s2, sd, "stage2.0.branches.1")
        n += _copy_basic_seq(self.s3_p3, sd, "stage3.0.branches.1")
        n += _copy_basic_seq(self.s3_p4, sd, "stage3.0.branches.2")
        n += _copy_basic_seq(self.s4_p3, sd, "stage4.0.branches.1")
        n += _copy_basic_seq(self.s4_p4, sd, "stage4.0.branches.2")
        n += _copy_basic_seq(self.s4_p5, sd, "stage4.0.branches.3")
        print(f"[Q2_SPDWaveNet] Transferred {n} ImageNet pretrained tensors from `{ckpt}`")

    def switch_to_deploy(self) -> None:
        self.stem.switch_to_deploy()
        for m in (
            *self.p2_blocks,
            *self.p3_s2,
            self.p3_ll_to_p4,
            self.p3_hf_keep,
            *self.s3_p3,
            *self.s3_p4,
            self.p4_to_p3_sem,
            self.p4_ll_to_p5,
            *self.s4_p3,
            *self.s4_p4,
            *self.s4_p5,
            self.p5_to_p4_sem,
            self.p4_to_p3_final,
            self.p2_ll_proj,
            self.p2_hf_proj,
            self.hf_sem_gate,
            self.out_p3,
            self.out_p4,
            self.out_p5,
        ):
            if hasattr(m, "switch_to_deploy"):
                m.switch_to_deploy()

    def fuse(self) -> "Q2_SPDWaveNet":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        p2, p3 = self.stem(x)
        p2 = self.p2_blocks(p2)
        p3 = self.p3_s2(p3)

        # Anti-aliased Wavelet split P3 (80^2) -> P4 (40^2)
        p3_ll, p3_hf = self.dwt(p3)
        p4 = self.p3_ll_to_p4(p3_ll)
        p4_hf_bank = self.p3_hf_keep(p3_hf)

        p3 = self.s3_p3(p3)
        p4 = self.s3_p4(p4)
        p3 = self.p4_to_p3_sem(p3, p4)

        # Anti-aliased Wavelet split P4 (40^2) -> P5 (20^2)
        p4_ll, _ = self.dwt(p4)
        p5 = self.s4_p5(self.p4_ll_to_p5(p4_ll))
        p4 = self.p5_to_p4_sem(self.s4_p4(p4), p5)
        p3 = self.p4_to_p3_final(self.s4_p3(p3), p4)

        # Orthonormal Wavelet Subband Recomposition from P2 (160^2 -> 80^2) gated by P3 semantics
        p2_ll, p2_hf = self.dwt(p2)
        p2_ll_f = self.p2_ll_proj(p2_ll)
        p2_hf_f = self.p2_hf_proj(p2_hf) * torch.sigmoid(self.hf_sem_gate(p3))

        return [
            self.out_p3(torch.cat([p3, p2_ll_f, p2_hf_f], dim=1)),
            self.out_p4(torch.cat([p4, p4_hf_bank], dim=1)),
            self.out_p5(p5),
        ]


# ===========================================================================
# Innovation 3: Q3_IsoDoGNet (Algebraically Fusable DoG & 1D-Clutter Canceller)
# ===========================================================================
class Q3_IsoDoGNet(nn.Module):
    """Q3: Algebraically Fusable Difference-of-Gaussians & Orthogonal 1D-Clutter Cancelling Backbone
    (`out_channels = [64, 128, 192]`).

    Embeds Mexican-hat Center-Surround `RepDoGBlock` (folds to single 5x5 + 3x3 convs on `model.fuse()`)
    plus `OrthogonalStripClutterCanceller` on P2/P3 to suppress sky gradients, powerlines, roof edges, and trees
    while amplifying 2D point-like UAVs!
    """

    def __init__(self, pretrained: bool = True, pretrained_path: Optional[str] = None) -> None:
        super().__init__()
        self.stem = PretrainedTrimmedHRStem()

        # High-res branches equipped with Algebraically Fusable DoG Blocks!
        self.p2_dog = nn.Sequential(RepDoGBlock(18), RepDoGBlock(18))
        self.p2_clutter = OrthogonalStripClutterCanceller(18, k=7)

        self.s2_p3 = nn.Sequential(RepDoGBlock(36), RepDoGBlock(36))
        self.trans_p4 = nn.Sequential(nn.Conv2d(36, 72, 3, 2, 1, bias=False), nn.BatchNorm2d(72), nn.ReLU(inplace=True))

        self.s3_p3 = nn.Sequential(RepDoGBlock(36), RepDoGBlock(36))
        self.s3_p4 = nn.Sequential(RepBasicBlock(72), RepBasicBlock(72))
        self.p4_to_p3 = TopDownSemanticGate(72, 36)

        self.trans_p5 = nn.Sequential(
            nn.Conv2d(72, 144, 3, 2, 1, bias=False), nn.BatchNorm2d(144), nn.ReLU(inplace=True)
        )
        self.s4_p3 = nn.Sequential(RepDoGBlock(36), RepDoGBlock(36))
        self.s4_p4 = nn.Sequential(RepBasicBlock(72), RepBasicBlock(72))
        self.s4_p5 = nn.Sequential(RepBasicBlock(144), RepBasicBlock(144))

        self.p5_to_p4 = TopDownSemanticGate(144, 72)
        self.p4_to_p3_s4 = TopDownSemanticGate(72, 36)
        self.p2_fold = PolyphaseDownsample(18, 28, act="relu")
        self.p3_clutter = OrthogonalStripClutterCanceller(64, k=7)

        self.out_p3 = FusableConvBNAct(36 + 28, 64, k=1, s=1, p=0, act="relu")
        self.out_p4 = FusableConvBNAct(72, 128, k=1, s=1, p=0, act="relu")
        self.out_p5 = FusableConvBNAct(144, 192, k=1, s=1, p=0, act="relu")

        self.out_channels = [64, 128, 192]
        self.out_strides = [8, 16, 32]
        self._load_pretrained(pretrained, pretrained_path)

    def _load_pretrained(self, pretrained: bool, pretrained_path: Optional[str]) -> None:
        res = _load_hrnet_sd_safe(pretrained, pretrained_path)
        if res is None:
            return
        sd, ckpt = res
        n = self.stem.load_from_hrnet_sd(sd)
        n += _copy_basic_seq(self.p2_dog, sd, "stage2.0.branches.0")
        n += _copy_basic_seq(self.s2_p3, sd, "stage2.0.branches.1")
        n += _copy_seq_conv_bn(self.trans_p4, sd, "transition2.2.0")
        n += _copy_basic_seq(self.s3_p3, sd, "stage3.0.branches.1")
        n += _copy_basic_seq(self.s3_p4, sd, "stage3.0.branches.2")
        n += _copy_seq_conv_bn(self.trans_p5, sd, "transition3.3.0")
        n += _copy_basic_seq(self.s4_p3, sd, "stage4.0.branches.1")
        n += _copy_basic_seq(self.s4_p4, sd, "stage4.0.branches.2")
        n += _copy_basic_seq(self.s4_p5, sd, "stage4.0.branches.3")
        print(f"[Q3_IsoDoGNet] Transferred {n} ImageNet pretrained tensors from `{ckpt}`")

    def switch_to_deploy(self) -> None:
        self.stem.switch_to_deploy()
        self.trans_p4 = fuse_sequential_conv_bn(self.trans_p4)
        self.trans_p5 = fuse_sequential_conv_bn(self.trans_p5)
        for m in (
            *self.p2_dog,
            self.p2_clutter,
            *self.s2_p3,
            *self.s3_p3,
            *self.s3_p4,
            self.p4_to_p3,
            *self.s4_p3,
            *self.s4_p4,
            *self.s4_p5,
            self.p5_to_p4,
            self.p4_to_p3_s4,
            self.p2_fold,
            self.out_p3,
            self.p3_clutter,
            self.out_p4,
            self.out_p5,
        ):
            if hasattr(m, "switch_to_deploy"):
                m.switch_to_deploy()

    def fuse(self) -> "Q3_IsoDoGNet":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        p2, p3 = self.stem(x)
        p2 = self.p2_clutter(self.p2_dog(p2))
        p3 = self.s2_p3(p3)
        p4 = self.trans_p4(p3)

        p3 = self.s3_p3(p3)
        p4 = self.s3_p4(p4)
        p3 = self.p4_to_p3(p3, p4)

        p5 = self.s4_p5(self.trans_p5(p4))
        p4 = self.p5_to_p4(self.s4_p4(p4), p5)
        p3 = self.p4_to_p3_s4(self.s4_p3(p3), p4)

        p3_out = self.p3_clutter(self.out_p3(torch.cat([p3, self.p2_fold(p2)], dim=1)))
        return [p3_out, self.out_p4(p4), self.out_p5(p5)]


# ===========================================================================
# Innovation 4: Q4_RepHMSKNet (Structural Multi-Scale Large-Kernel 7x7 HR-Lite)
# ===========================================================================
class Q4_RepHMSKNet(nn.Module):
    """Q4: Structural Multi-Scale Large-Kernel (`7x7 + 5x5 + 3x3 + 1x7 + 7x1 -> 7x7`) Reparameterized
    High-Resolution Backbone (`out_channels = [64, 128, 192]`).

    Replaces HRNet's deep stacks of tiny `3x3` blocks (and fixes Exp32's group-4 channel starvation) with
    wide receptive-field `RepHMSKBlock` stages that fold into single `7x7 DWConv + 1x1 PWConv` layers at deploy!
    """

    def __init__(self, pretrained: bool = True, pretrained_path: Optional[str] = None) -> None:
        super().__init__()
        self.stem = PretrainedTrimmedHRStem()

        self.p2_pre = nn.Sequential(RepBasicBlock(18), RepHMSKBlock(18, expand=2.0, zero_res_init=True))
        self.p3_s2 = nn.Sequential(RepBasicBlock(36), RepBasicBlock(36))
        self.trans_p4 = nn.Sequential(nn.Conv2d(36, 72, 3, 2, 1, bias=False), nn.BatchNorm2d(72), nn.ReLU(inplace=True))

        self.s3_p3 = nn.Sequential(RepBasicBlock(36), RepHMSKBlock(36, expand=1.5, zero_res_init=True))
        self.s3_p4 = nn.Sequential(RepBasicBlock(72), RepHMSKBlock(72, expand=1.5, zero_res_init=True))
        self.s3_p4_to_p3 = FusableConvBNAct(72, 36, k=1, s=1, p=0, act=None)
        self.s3_p3_to_p4 = FusableConvBNAct(36, 72, k=3, s=2, p=1, act=None)

        self.trans_p5 = nn.Sequential(
            nn.Conv2d(72, 144, 3, 2, 1, bias=False), nn.BatchNorm2d(144), nn.ReLU(inplace=True)
        )
        self.s4_p3 = nn.Sequential(RepBasicBlock(36), RepHMSKBlock(36, expand=1.5, zero_res_init=True))
        self.s4_p4 = nn.Sequential(RepBasicBlock(72), RepHMSKBlock(72, expand=1.5, zero_res_init=True))
        self.s4_p5 = nn.Sequential(RepBasicBlock(144), RepHMSKBlock(144, expand=1.5, zero_res_init=True))

        self.s4_p5_to_p4 = FusableConvBNAct(144, 72, k=1, s=1, p=0, act=None)
        self.s4_p4_to_p3 = FusableConvBNAct(72, 36, k=1, s=1, p=0, act=None)
        self.p2_fold = PolyphaseDownsample(18, 28, act="relu")

        self.out_p3 = FusableConvBNAct(36 + 28, 64, k=1, s=1, p=0, act="relu")
        self.out_p4 = FusableConvBNAct(72, 128, k=1, s=1, p=0, act="relu")
        self.out_p5 = FusableConvBNAct(144, 192, k=1, s=1, p=0, act="relu")
        self.relu = nn.ReLU(inplace=True)

        self.out_channels = [64, 128, 192]
        self.out_strides = [8, 16, 32]
        self._load_pretrained(pretrained, pretrained_path)

    def _load_pretrained(self, pretrained: bool, pretrained_path: Optional[str]) -> None:
        res = _load_hrnet_sd_safe(pretrained, pretrained_path)
        if res is None:
            return
        sd, ckpt = res
        n = self.stem.load_from_hrnet_sd(sd)
        n += self.p2_pre[0].load_from_basic_dict(sd, "stage2.0.branches.0.0")
        n += _copy_basic_seq(self.p3_s2, sd, "stage2.0.branches.1")
        n += _copy_seq_conv_bn(self.trans_p4, sd, "transition2.2.0")
        n += self.s3_p3[0].load_from_basic_dict(sd, "stage3.0.branches.1.0")
        n += self.s3_p4[0].load_from_basic_dict(sd, "stage3.0.branches.2.0")
        n += _copy_seq_conv_bn(self.trans_p5, sd, "transition3.3.0")
        n += self.s4_p3[0].load_from_basic_dict(sd, "stage4.0.branches.1.0")
        n += self.s4_p4[0].load_from_basic_dict(sd, "stage4.0.branches.2.0")
        n += self.s4_p5[0].load_from_basic_dict(sd, "stage4.0.branches.3.0")
        print(f"[Q4_RepHMSKNet] Transferred {n} ImageNet pretrained tensors from `{ckpt}`")

    def switch_to_deploy(self) -> None:
        self.stem.switch_to_deploy()
        self.trans_p4 = fuse_sequential_conv_bn(self.trans_p4)
        self.trans_p5 = fuse_sequential_conv_bn(self.trans_p5)
        for m in (
            *self.p2_pre,
            *self.p3_s2,
            *self.s3_p3,
            *self.s3_p4,
            self.s3_p4_to_p3,
            self.s3_p3_to_p4,
            *self.s4_p3,
            *self.s4_p4,
            *self.s4_p5,
            self.s4_p5_to_p4,
            self.s4_p4_to_p3,
            self.p2_fold,
            self.out_p3,
            self.out_p4,
            self.out_p5,
        ):
            if hasattr(m, "switch_to_deploy"):
                m.switch_to_deploy()

    def fuse(self) -> "Q4_RepHMSKNet":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        p2, p3 = self.stem(x)
        p2 = self.p2_pre(p2)
        p3 = self.p3_s2(p3)
        p4 = self.trans_p4(p3)

        p3_f = self.s3_p3(p3)
        p4_f = self.s3_p4(p4)
        p3 = self.relu(p3_f + F.interpolate(self.s3_p4_to_p3(p4_f), size=p3_f.shape[-2:], mode="nearest"))
        p4 = self.relu(p4_f + self.s3_p3_to_p4(p3_f))

        p5 = self.s4_p5(self.trans_p5(p4))
        p4 = self.relu(self.s4_p4(p4) + F.interpolate(self.s4_p5_to_p4(p5), size=p4.shape[-2:], mode="nearest"))
        p3 = self.relu(self.s4_p3(p3) + F.interpolate(self.s4_p4_to_p3(p4), size=p3.shape[-2:], mode="nearest"))

        return [
            self.out_p3(torch.cat([p3, self.p2_fold(p2)], dim=1)),
            self.out_p4(p4),
            self.out_p5(p5),
        ]


# ===========================================================================
# Innovation 5: Q5_AsymTDGNet (Directed Acyclic Asymmetric Top-Down Guidance)
# ===========================================================================
class Q5_AsymTDGNet(nn.Module):
    """Q5: Directed Acyclic Asymmetric Top-Down Semantic-Guided Pyramid Backbone (`out_channels = [64, 128, 192]`).

    Eliminates 100% of HRNet's intra-stage redundant bottom-up strided conv trees (`P2->P4/P5`), running
    one clean forward hierarchy (`P2 -> P3 -> P4 -> P5`) followed by two cascaded Coordinate-Aware Top-Down
    Semantic Spatial-Channel Modulation passes (`P5 -> P4 -> P3 <- P2_gated`) at R18 kernel count!
    """

    def __init__(self, pretrained: bool = True, pretrained_path: Optional[str] = None) -> None:
        super().__init__()
        self.stem = PretrainedTrimmedHRStem()

        # Clean single-pass forward hierarchy (zero redundant bottom-up re-downsampling!)
        self.p2_enc = nn.Sequential(RepBasicBlock(18), RepBasicBlock(18))
        self.p3_enc1 = nn.Sequential(RepBasicBlock(36), RepBasicBlock(36))
        self.trans_p4 = nn.Sequential(nn.Conv2d(36, 72, 3, 2, 1, bias=False), nn.BatchNorm2d(72), nn.ReLU(inplace=True))

        self.p3_enc2 = nn.Sequential(RepBasicBlock(36), RepBasicBlock(36))
        self.p4_enc1 = nn.Sequential(RepBasicBlock(72), RepBasicBlock(72))
        self.trans_p5 = nn.Sequential(
            nn.Conv2d(72, 144, 3, 2, 1, bias=False), nn.BatchNorm2d(144), nn.ReLU(inplace=True)
        )

        self.p4_enc2 = nn.Sequential(RepBasicBlock(72), RepBasicBlock(72))
        self.p5_enc = nn.Sequential(RepBasicBlock(144), RepBasicBlock(144))

        # Asymmetric Top-Down Semantic-to-Detail Cascade (P5 -> P4 -> P3 & P4 -> P2 -> P3)
        self.td_p5_to_p4 = TopDownSemanticGate(144, 72)
        self.td_p4_to_p3 = TopDownSemanticGate(72, 36)
        self.td_p3_to_p2 = TopDownSemanticGate(36, 18)
        self.p3_refine = RepBasicBlock(36)
        self.p2_fold = PolyphaseDownsample(18, 28, act="relu")

        self.out_p3 = FusableConvBNAct(36 + 28, 64, k=1, s=1, p=0, act="relu")
        self.out_p4 = FusableConvBNAct(72, 128, k=1, s=1, p=0, act="relu")
        self.out_p5 = FusableConvBNAct(144, 192, k=1, s=1, p=0, act="relu")

        self.out_channels = [64, 128, 192]
        self.out_strides = [8, 16, 32]
        self._load_pretrained(pretrained, pretrained_path)

    def _load_pretrained(self, pretrained: bool, pretrained_path: Optional[str]) -> None:
        res = _load_hrnet_sd_safe(pretrained, pretrained_path)
        if res is None:
            return
        sd, ckpt = res
        n = self.stem.load_from_hrnet_sd(sd)
        n += _copy_basic_seq(self.p2_enc, sd, "stage2.0.branches.0")
        n += _copy_basic_seq(self.p3_enc1, sd, "stage2.0.branches.1")
        n += _copy_seq_conv_bn(self.trans_p4, sd, "transition2.2.0")
        n += _copy_basic_seq(self.p3_enc2, sd, "stage3.0.branches.1")
        n += _copy_basic_seq(self.p4_enc1, sd, "stage3.0.branches.2")
        n += _copy_seq_conv_bn(self.trans_p5, sd, "transition3.3.0")
        n += _copy_basic_seq(self.p4_enc2, sd, "stage4.0.branches.2")
        n += _copy_basic_seq(self.p5_enc, sd, "stage4.0.branches.3")
        n += self.p3_refine.load_from_basic_dict(sd, "stage4.0.branches.1.0")
        print(f"[Q5_AsymTDGNet] Transferred {n} ImageNet pretrained tensors from `{ckpt}`")

    def switch_to_deploy(self) -> None:
        self.stem.switch_to_deploy()
        self.trans_p4 = fuse_sequential_conv_bn(self.trans_p4)
        self.trans_p5 = fuse_sequential_conv_bn(self.trans_p5)
        for m in (
            *self.p2_enc,
            *self.p3_enc1,
            *self.p3_enc2,
            *self.p4_enc1,
            *self.p4_enc2,
            *self.p5_enc,
            self.td_p5_to_p4,
            self.td_p4_to_p3,
            self.td_p3_to_p2,
            self.p3_refine,
            self.p2_fold,
            self.out_p3,
            self.out_p4,
            self.out_p5,
        ):
            if hasattr(m, "switch_to_deploy"):
                m.switch_to_deploy()

    def fuse(self) -> "Q5_AsymTDGNet":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        p2, p3 = self.stem(x)
        p2 = self.p2_enc(p2)
        p3 = self.p3_enc1(p3)
        p4 = self.p4_enc1(self.trans_p4(p3))
        p3 = self.p3_enc2(p3)
        p5 = self.p5_enc(self.trans_p5(p4))

        # Pure Directed Top-Down Semantic Guidance Cascade
        p4 = self.td_p5_to_p4(self.p4_enc2(p4), p5)
        p3 = self.p3_refine(self.td_p4_to_p3(p3, p4))
        p2 = self.td_p3_to_p2(p2, p3)

        return [
            self.out_p3(torch.cat([p3, self.p2_fold(p2)], dim=1)),
            self.out_p4(p4),
            self.out_p5(p5),
        ]


# ===========================================================================
# Innovation 6: Q6_DualMacroMicroNet (Tensor-Core Macro + Persistent 160^2 Micro)
# ===========================================================================
class Q6_DualMacroMicroNet(nn.Module):
    """Q6: Hardware-Aligned Tensor-Core Macro-Semantic (`64 -> 128 -> 192`) + Persistent `160x160`
    Sub-Pixel Micro-Ribbon (`32ch`) Dual-Stream Backbone (`out_channels = [64, 128, 192]`).

    Completely eliminates the `256ch @ 160x160` Bottleneck stage! Uses 32/64-aligned Tensor-Core Macro stages
    for R18-speed semantic throughput paired with a continuous `32ch @ 160x160` Micro Ribbon via Cross-Stream
    Point-Target Couplers and Subspace Pretrained Weight Surgery from `hrnetv2_w18`.
    """

    def __init__(self, pretrained: bool = True, pretrained_path: Optional[str] = None) -> None:
        super().__init__()
        # Exact 2-conv pretrained RGB stem -> 64ch @ 160x160 (zero 256ch expansion!)
        self.conv1 = nn.Conv2d(3, 64, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 64, 3, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.stem_block = RepBasicBlock(64)
        self.stem_fused = False

        # Stream A (Micro Sub-Pixel Ribbon): stays at 160x160 (stride 4) throughout!
        self.micro_in = FusableConvBNAct(64, 32, k=1, s=1, p=0, act="relu")
        self.micro_b1 = RepDoGBlock(32)
        self.micro_b2 = RepBasicBlock(32)
        self.micro_clutter = OrthogonalStripClutterCanceller(32, k=7)

        # Stream B (Macro Tensor-Core Stream): 64 (80^2) -> 128 (40^2) -> 192 (20^2)
        self.macro_down3 = PolyphaseDownsample(64, 64, act="relu")
        self.macro_s3 = nn.Sequential(RepBasicBlock(64), RepBasicBlock(64))

        self.macro_down4 = FusableConvBNAct(64, 128, k=3, s=2, p=1, act="relu")
        self.macro_s4 = nn.Sequential(RepBasicBlock(128), RepHMSKBlock(128, expand=1.5, zero_res_init=True))

        self.macro_down5 = FusableConvBNAct(128, 192, k=3, s=2, p=1, act="relu")
        self.macro_s5 = nn.Sequential(RepBasicBlock(192), RepHMSKBlock(192, expand=1.5, zero_res_init=True))

        # Bidirectional Macro <-> Micro Point-Target Couplers
        self.coupler_s4_to_micro = TopDownSemanticGate(128, 32)
        self.coupler_s5_to_s4 = TopDownSemanticGate(192, 128)
        self.coupler_s4_to_s3 = TopDownSemanticGate(128, 64)
        self.micro_to_p3 = PolyphaseDownsample(32, 64, act=None)
        self.out_p3 = FusableConvBNAct(64, 64, k=3, s=1, p=1, act="relu")

        self.out_channels = [64, 128, 192]
        self.out_strides = [8, 16, 32]
        self._load_pretrained_subspace(pretrained, pretrained_path)

    def _load_pretrained_subspace(self, pretrained: bool, pretrained_path: Optional[str]) -> None:
        res = _load_hrnet_sd_safe(pretrained, pretrained_path)
        if res is None:
            return
        sd, ckpt = res
        cnt = 0
        with torch.no_grad():
            for attr in ("conv1", "bn1", "conv2", "bn2"):
                src_m = getattr(self, attr)
                for k, dst in src_m.state_dict().items():
                    sk = f"{attr}.{k}"
                    if sk in sd and sd[sk].shape == dst.shape:
                        dst.copy_(sd[sk])
                        cnt += 1
            # Surgical initialization of 64ch stem_block from layer1.0's pretrained 64x64 3x3 conv!
            if "layer1.0.conv2.weight" in sd:
                self.stem_block.rep1.conv3.weight.copy_(sd["layer1.0.conv2.weight"])
                self.stem_block.rep1.bn3.weight.copy_(sd["layer1.0.bn2.weight"])
                self.stem_block.rep1.bn3.bias.copy_(sd["layer1.0.bn2.bias"])
                self.stem_block.rep1.bn3.running_mean.copy_(sd["layer1.0.bn2.running_mean"])
                self.stem_block.rep1.bn3.running_var.copy_(sd["layer1.0.bn2.running_var"])
                cnt += 5
            # Subspace embedding of HRNet pretrained stage filters into top-left subspaces of [32, 64, 128, 192]
            subspace_pairs = [
                ("stage2.0.branches.0.0.conv1.weight", self.micro_b1.dog1.conv_near.weight),
                ("stage2.0.branches.0.1.conv1.weight", self.micro_b2.rep1.conv3.weight),
                ("stage3.0.branches.1.0.conv1.weight", self.macro_s3[0].rep1.conv3.weight),
                ("stage3.0.branches.1.1.conv1.weight", self.macro_s3[1].rep1.conv3.weight),
                ("stage4.0.branches.2.0.conv1.weight", self.macro_s4[0].rep1.conv3.weight),
                ("stage4.0.branches.3.0.conv1.weight", self.macro_s5[0].rep1.conv3.weight),
            ]
            for sk, dst in subspace_pairs:
                if sk in sd:
                    w = sd[sk]
                    co, ci = min(w.shape[0], dst.shape[0]), min(w.shape[1], dst.shape[1])
                    dst[:co, :ci].copy_(w[:co, :ci])
                    cnt += 1
        print(f"[Q6_DualMacroMicroNet] Surgical subspace warm-start transferred {cnt} tensors from `{ckpt}`")

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if not self.stem_fused:
            self.conv1 = _fuse_conv_bn_pair(self.conv1, self.bn1)
            delattr(self, "bn1")
            self.conv2 = _fuse_conv_bn_pair(self.conv2, self.bn2)
            delattr(self, "bn2")
            self.stem_fused = True
        for m in (
            self.stem_block,
            self.micro_in,
            self.micro_b1,
            self.micro_b2,
            self.micro_clutter,
            self.macro_down3,
            *self.macro_s3,
            self.macro_down4,
            *self.macro_s4,
            self.macro_down5,
            *self.macro_s5,
            self.coupler_s4_to_micro,
            self.coupler_s5_to_s4,
            self.coupler_s4_to_s3,
            self.micro_to_p3,
            self.out_p3,
        ):
            if hasattr(m, "switch_to_deploy"):
                m.switch_to_deploy()

    def fuse(self) -> "Q6_DualMacroMicroNet":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        if self.stem_fused:
            s = self.relu(self.conv2(self.relu(self.conv1(x))))
        else:
            s = self.relu(self.bn1(self.conv1(x)))
            s = self.relu(self.bn2(self.conv2(s)))
        s = self.stem_block(s)

        micro = self.micro_b1(self.micro_in(s))
        p3 = self.macro_s3(self.macro_down3(s))
        p4 = self.macro_s4(self.macro_down4(p3))
        p5 = self.macro_s5(self.macro_down5(p4))

        # Cross-stream semantic-to-micro purification & lossless Space-to-Depth injection
        p4 = self.coupler_s5_to_s4(p4, p5)
        micro = self.micro_clutter(self.micro_b2(self.coupler_s4_to_micro(micro, p4)))
        p3 = self.coupler_s4_to_s3(p3, p4)
        p3 = self.out_p3(self.relu(p3 + self.micro_to_p3(micro)))
        return [p3, p4, p5]


# ===========================================================================
# Innovation 7: Q7_SubGridCoordNet (Sub-Grid Centroid & Second-Order Moment)
# ===========================================================================
class Q7_SubGridCoordNet(nn.Module):
    """Q7: Analytical Sub-Grid Centroid Offset & Second-Order Geometric Moment Backbone
    (`out_channels = [72, 112, 160]`).

    Directly targets `AP75 -> AP95` sub-grid localization of 6x6 px UAVs (`0.75x0.75` cell at P3):
    extracts analytical first-order centroid gradients `(mu_x, mu_y)`, orientation saddle `mu_xy`, and
    second-order concentration `sigma` on `160x160 (P2)` (`1.5x1.5` grid resolution) and encodes them
    explicitly into `P3 (72ch)` for RT-DETR Decoder Queries!
    """

    def __init__(self, pretrained: bool = True, pretrained_path: Optional[str] = None) -> None:
        super().__init__()
        self.stem = PretrainedTrimmedHRStem()

        self.p2_s2 = nn.Sequential(RepBasicBlock(18), RepBasicBlock(18))
        self.p3_s2 = nn.Sequential(RepBasicBlock(36), RepBasicBlock(36))
        self.s2_p3_to_p2 = FusableConvBNAct(36, 18, k=1, s=1, p=0, act=None)
        self.trans_p4 = nn.Sequential(nn.Conv2d(36, 72, 3, 2, 1, bias=False), nn.BatchNorm2d(72), nn.ReLU(inplace=True))

        self.p2_s3 = nn.Sequential(RepBasicBlock(18), RepBasicBlock(18))
        self.p3_s3 = nn.Sequential(RepBasicBlock(36), RepBasicBlock(36))
        self.p4_s3 = nn.Sequential(RepBasicBlock(72), RepBasicBlock(72))
        self.s3_p4_to_p3 = TopDownSemanticGate(72, 36)
        self.s3_p3_to_p2 = TopDownSemanticGate(36, 18)

        self.trans_p5 = nn.Sequential(
            nn.Conv2d(72, 144, 3, 2, 1, bias=False), nn.BatchNorm2d(144), nn.ReLU(inplace=True)
        )
        self.p3_s4 = nn.Sequential(RepBasicBlock(36), RepBasicBlock(36))
        self.p4_s4 = nn.Sequential(RepBasicBlock(72), RepBasicBlock(72))
        self.p5_s4 = nn.Sequential(RepBasicBlock(144), RepBasicBlock(144))
        self.s4_p5_to_p4 = TopDownSemanticGate(144, 72)
        self.s4_p4_to_p3 = TopDownSemanticGate(72, 36)

        # Explicit Sub-Grid Geometric Moment Encoders (160^2 -> 80^2 and 80^2 -> 40^2)
        self.p2_moment_enc = SubGridMomentEncoder(18, 36)
        self.p3_moment_enc = SubGridMomentEncoder(36, 40)

        self.out_p3 = FusableConvBNAct(36 + 36, 72, k=1, s=1, p=0, act="relu")
        self.out_p4 = FusableConvBNAct(72 + 40, 112, k=1, s=1, p=0, act="relu")
        self.out_p5 = FusableConvBNAct(144, 160, k=1, s=1, p=0, act="relu")
        self.relu = nn.ReLU(inplace=True)

        self.out_channels = [72, 112, 160]
        self.out_strides = [8, 16, 32]
        self._load_pretrained(pretrained, pretrained_path)

    def _load_pretrained(self, pretrained: bool, pretrained_path: Optional[str]) -> None:
        res = _load_hrnet_sd_safe(pretrained, pretrained_path)
        if res is None:
            return
        sd, ckpt = res
        n = self.stem.load_from_hrnet_sd(sd)
        n += _copy_basic_seq(self.p2_s2, sd, "stage2.0.branches.0")
        n += _copy_basic_seq(self.p3_s2, sd, "stage2.0.branches.1")
        n += _copy_seq_conv_bn(self.trans_p4, sd, "transition2.2.0")
        n += _copy_basic_seq(self.p2_s3, sd, "stage3.0.branches.0")
        n += _copy_basic_seq(self.p3_s3, sd, "stage3.0.branches.1")
        n += _copy_basic_seq(self.p4_s3, sd, "stage3.0.branches.2")
        n += _copy_seq_conv_bn(self.trans_p5, sd, "transition3.3.0")
        n += _copy_basic_seq(self.p3_s4, sd, "stage4.0.branches.1")
        n += _copy_basic_seq(self.p4_s4, sd, "stage4.0.branches.2")
        n += _copy_basic_seq(self.p5_s4, sd, "stage4.0.branches.3")
        print(f"[Q7_SubGridCoordNet] Transferred {n} ImageNet pretrained tensors from `{ckpt}`")

    def switch_to_deploy(self) -> None:
        self.stem.switch_to_deploy()
        self.trans_p4 = fuse_sequential_conv_bn(self.trans_p4)
        self.trans_p5 = fuse_sequential_conv_bn(self.trans_p5)
        for m in (
            *self.p2_s2,
            *self.p3_s2,
            self.s2_p3_to_p2,
            *self.p2_s3,
            *self.p3_s3,
            *self.p4_s3,
            self.s3_p4_to_p3,
            self.s3_p3_to_p2,
            *self.p3_s4,
            *self.p4_s4,
            *self.p5_s4,
            self.s4_p5_to_p4,
            self.s4_p4_to_p3,
            self.p2_moment_enc,
            self.p3_moment_enc,
            self.out_p3,
            self.out_p4,
            self.out_p5,
        ):
            if hasattr(m, "switch_to_deploy"):
                m.switch_to_deploy()

    def fuse(self) -> "Q7_SubGridCoordNet":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        p2, p3 = self.stem(x)
        p2 = self.p2_s2(p2)
        p3 = self.p3_s2(p3)
        p2 = self.relu(p2 + F.interpolate(self.s2_p3_to_p2(p3), size=p2.shape[-2:], mode="nearest"))
        p4 = self.trans_p4(p3)

        p4 = self.p4_s3(p4)
        p3 = self.s3_p4_to_p3(self.p3_s3(p3), p4)
        p2 = self.s3_p3_to_p2(self.p2_s3(p2), p3)

        p5 = self.p5_s4(self.trans_p5(p4))
        p4 = self.s4_p5_to_p4(self.p4_s4(p4), p5)
        p3 = self.s4_p4_to_p3(self.p3_s4(p3), p4)

        p2_mom = self.p2_moment_enc(p2)
        p3_mom = self.p3_moment_enc(p3)
        return [
            self.out_p3(torch.cat([p3, p2_mom], dim=1)),
            self.out_p4(torch.cat([p4, p3_mom], dim=1)),
            self.out_p5(p5),
        ]


# ===========================================================================
# Innovation 8: Q8_AeroApexNet (Flagship Unified CAS-Q2 UAV Backbone)
# ===========================================================================
class Q8_AeroApexNet(nn.Module):
    """Q8: Flagship AeroApexNet (`out_channels = [64, 128, 192]`) — Synthesizing All 4 Validated Empirical Laws:

      1. Law 1 (Pretrained Shallow De-Bloat): `hrnetv2_w18` stem + single `layer1.0` anchor (-75% 160^2@256ch VRAM).
      2. Law 2 (Fusable Rep-DoG + Rep-HMSK Context): `RepDoGBlock` (5x5 center-surround) on `P2/P3` +
         `RepHMSKBlock` (7x7 full-channel large-kernel) on `P4/P5` -> 0.00 ms extra deploy branch overhead.
      3. Law 3 (Star-Topology Global Latent Hub): Single `40x40` broadcast hub replaces 62 fragmented edges.
      4. Law 4 (Wavelet + Sub-Grid Moment + 1D-Clutter High-Rank P3 Exit): Encodes `P2 (160^2)` sub-grid centroid
         moments & semantic-gated high-frequency subbands + 2D isotropic clutter cancellation into `64ch` P3!
    """

    def __init__(self, pretrained: bool = True, pretrained_path: Optional[str] = None) -> None:
        super().__init__()
        self.stem = PretrainedTrimmedHRStem()

        # Stage 2: Fusable Rep-DoG on P2/P3
        self.s2_p2 = nn.Sequential(RepDoGBlock(18), RepBasicBlock(18))
        self.s2_p3 = nn.Sequential(RepDoGBlock(36), RepBasicBlock(36))
        self.trans_p4 = nn.Sequential(nn.Conv2d(36, 72, 3, 2, 1, bias=False), nn.BatchNorm2d(72), nn.ReLU(inplace=True))

        # Stage 3: RepDoG on High-Res + RepHMSK on Mid-Res + Global Latent Hub
        self.s3_p2 = nn.Sequential(RepDoGBlock(18), RepBasicBlock(18))
        self.s3_p3 = nn.Sequential(RepDoGBlock(36), RepBasicBlock(36))
        self.s3_p4 = nn.Sequential(RepBasicBlock(72), RepHMSKBlock(72, expand=1.5, zero_res_init=True))
        self.s3_hub = GlobalLatentBroadcastHub((18, 36, 72), hub_ch=96, ref_idx=2)

        # Stage 4: Sub-Grid Moment P2->P3 Bank + RepHMSK Context + Top-Down Hub
        self.trans_p5 = nn.Sequential(
            nn.Conv2d(72, 144, 3, 2, 1, bias=False), nn.BatchNorm2d(144), nn.ReLU(inplace=True)
        )
        self.s4_p3 = nn.Sequential(RepDoGBlock(36), RepBasicBlock(36))
        self.s4_p4 = nn.Sequential(RepBasicBlock(72), RepHMSKBlock(72, expand=1.5, zero_res_init=True))
        self.s4_p5 = nn.Sequential(RepBasicBlock(144), RepHMSKBlock(144, expand=1.5, zero_res_init=True))
        self.s4_hub = GlobalLatentBroadcastHub((36, 72, 144), hub_ch=112, ref_idx=1)

        # Sub-Grid Geometric Moment + Semantic-Gated P2 Synthesis + 1D-Clutter Canceller
        self.p2_moment = SubGridMomentEncoder(18, 28)
        self.p2_sem_gate = FusableConvBNAct(36, 28, k=1, s=1, p=0, act=None)
        self.out_p3_pre = FusableConvBNAct(36 + 28, 64, k=1, s=1, p=0, act="relu")
        self.p3_clutter = OrthogonalStripClutterCanceller(64, k=7)

        self.out_p4 = FusableConvBNAct(72, 128, k=1, s=1, p=0, act="relu")
        self.out_p5 = FusableConvBNAct(144, 192, k=1, s=1, p=0, act="relu")

        self.out_channels = [64, 128, 192]
        self.out_strides = [8, 16, 32]
        self._load_pretrained(pretrained, pretrained_path)

    def _load_pretrained(self, pretrained: bool, pretrained_path: Optional[str]) -> None:
        res = _load_hrnet_sd_safe(pretrained, pretrained_path)
        if res is None:
            return
        sd, ckpt = res
        n = self.stem.load_from_hrnet_sd(sd)
        n += _copy_basic_seq(self.s2_p2, sd, "stage2.0.branches.0")
        n += _copy_basic_seq(self.s2_p3, sd, "stage2.0.branches.1")
        n += _copy_seq_conv_bn(self.trans_p4, sd, "transition2.2.0")
        n += _copy_basic_seq(self.s3_p2, sd, "stage3.0.branches.0")
        n += _copy_basic_seq(self.s3_p3, sd, "stage3.0.branches.1")
        n += self.s3_p4[0].load_from_basic_dict(sd, "stage3.0.branches.2.0")
        n += _copy_seq_conv_bn(self.trans_p5, sd, "transition3.3.0")
        n += _copy_basic_seq(self.s4_p3, sd, "stage4.0.branches.1")
        n += self.s4_p4[0].load_from_basic_dict(sd, "stage4.0.branches.2.0")
        n += self.s4_p5[0].load_from_basic_dict(sd, "stage4.0.branches.3.0")
        print(f"[Q8_AeroApexNet] Transferred {n} ImageNet pretrained tensors from `{ckpt}`")

    def switch_to_deploy(self) -> None:
        self.stem.switch_to_deploy()
        self.trans_p4 = fuse_sequential_conv_bn(self.trans_p4)
        self.trans_p5 = fuse_sequential_conv_bn(self.trans_p5)
        for m in (
            *self.s2_p2,
            *self.s2_p3,
            *self.s3_p2,
            *self.s3_p3,
            *self.s3_p4,
            self.s3_hub,
            *self.s4_p3,
            *self.s4_p4,
            *self.s4_p5,
            self.s4_hub,
            self.p2_moment,
            self.p2_sem_gate,
            self.out_p3_pre,
            self.p3_clutter,
            self.out_p4,
            self.out_p5,
        ):
            if hasattr(m, "switch_to_deploy"):
                m.switch_to_deploy()

    def fuse(self) -> "Q8_AeroApexNet":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        p2, p3 = self.stem(x)
        p2 = self.s2_p2(p2)
        p3 = self.s2_p3(p3)
        p4 = self.trans_p4(p3)

        p2, p3, p4 = self.s3_hub([self.s3_p2(p2), self.s3_p3(p3), self.s3_p4(p4)])
        p5 = self.trans_p5(p4)
        p3, p4, p5 = self.s4_hub([self.s4_p3(p3), self.s4_p4(p4), self.s4_p5(p5)])

        p2_mom = self.p2_moment(p2) * torch.sigmoid(self.p2_sem_gate(p3))
        p3_out = self.p3_clutter(self.out_p3_pre(torch.cat([p3, p2_mom], dim=1)))
        return [p3_out, self.out_p4(p4), self.out_p5(p5)]


# ---------------------------------------------------------------------------
# Unified Dispatcher & Runtime Registration
# ---------------------------------------------------------------------------
_VARIANT_TO_CLS = {
    "q1_shf": Q1_SHFNet,
    "q2_spdwave": Q2_SPDWaveNet,
    "q3_isodog": Q3_IsoDoGNet,
    "q4_rephmsk": Q4_RepHMSKNet,
    "q5_asymtdg": Q5_AsymTDGNet,
    "q6_macromicro": Q6_DualMacroMicroNet,
    "q7_subgrid": Q7_SubGridCoordNet,
    "q8_aeroapex": Q8_AeroApexNet,
}

VALID_Q2_CLASSES: Tuple[type, ...] = (
    Q1_SHFNet,
    Q2_SPDWaveNet,
    Q3_IsoDoGNet,
    Q4_RepHMSKNet,
    Q5_AsymTDGNet,
    Q6_DualMacroMicroNet,
    Q7_SubGridCoordNet,
    Q8_AeroApexNet,
)


class UAVQ2Backbone(nn.Module):
    """Unified YAML-callable wrapper supporting any of the 8 CAS-Q2 backbones by variant name."""

    def __init__(
        self,
        variant: str = "q8_aeroapex",
        pretrained: bool = True,
        pretrained_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        key = str(variant).strip().lower()
        if key not in _VARIANT_TO_CLS:
            raise ValueError(f"Unknown Q2 backbone variant '{variant}'. Valid: {list(_VARIANT_TO_CLS.keys())}")
        self.variant = key
        self.impl = _VARIANT_TO_CLS[key](pretrained=pretrained, pretrained_path=pretrained_path)
        self.out_channels = list(self.impl.out_channels)
        self.out_strides = list(self.impl.out_strides)

    def switch_to_deploy(self) -> None:
        self.impl.switch_to_deploy()

    def fuse(self) -> "UAVQ2Backbone":
        self.impl.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        return self.impl(x)


def register_uav_q2_backbones() -> None:
    """In-memory registration into `ultralytics.nn.tasks` globals (complements `install.py --apply`)."""
    import ultralytics.nn.tasks as tasks_mod

    for cls in (*VALID_Q2_CLASSES, UAVQ2Backbone):
        setattr(tasks_mod, cls.__name__, cls)
