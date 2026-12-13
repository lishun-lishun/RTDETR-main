# -*- coding: utf-8 -*-
"""Seven First-Principles Scratch-Native Tiny-UAV Backbones for RT-DETR (`UAV_Scratch8_Suite`).

100% Zero Pretraining Policy:
  - Zero ImageNet / COCO / timm / torchvision / HRNet weight loading anywhere.
  - All 7 backbones output strictly `[P3/8 (80x80), P4/16 (40x40), P5/32 (20x20)]` (8,400 tokens @ 640x640)
    into the 100% untouched Native RT-DETR Neck (`AIFI=[1024, 8], RepC3=[256, 0.5] x3`) and `RTDETRDecoder`.

8-Experiment Matrix (`00` Baseline + `01..07` Original Scratch Backbones):
  00_Baseline_R18       : Vanilla RT-DETR-R18 (Scratch, primary baseline: 19.87M / 58.1G / 3.8ms / 0.705)
  01_SRDNet             : Inverted-Capacity Reparameterized & Foveated Polyphase Pyramid (`[112, 160, 224]`)
  02_DoGCSCNet          : Physics-Informed Fusable 5x5 DoG & 2D Orthogonal Strip Clutter-Cancelling Backbone
  03_DenseAggUAVNet     : Variance-Scaled (1/sqrt(K+1)) One-Shot Dense Gradient-Highway Backbone
  04_WPDNet             : Lossless PixelUnshuffle + Orthonormal Wavelet LL/HF Phase-Decoupled Backbone
  05_AsymCoupledNet     : Asymmetric Wide-Semantic Leader Rail + Persistent 160x160 Sub-Grid Moment Follower Rail
  06_OrthoStarNet       : Orthogonal-Isometric Dense Quadratic Star-Subspace Matched-Filter Backbone
  07_CFARContextNet     : Multi-Scale Axial 5x5 Context RepBlock + Differentiable Annular-CFAR Contrast Backbone
"""
from __future__ import annotations

from collections import OrderedDict
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ops import (
    DifferentiableCFARBridge,
    FoveatedPolyphaseBridge,
    FusableConvBNAct,
    FusableDoGBlock,
    IsotropicStripClutterCanceller,
    OrthoQuadraticStarBlock,
    OrthogonalHaarFold2x2,
    PolyRepDown3x3,
    RepContextBlock,
    ScratchOSABlock,
    ScratchRepBlock,
    ScratchRepConv3x3,
    SubGridMomentCoupler,
)


def _deploy_children(root: nn.Module) -> None:
    for m in root.modules():
        if m is not root and hasattr(m, "switch_to_deploy") and callable(m.switch_to_deploy):
            m.switch_to_deploy()


# ===========================================================================
# 01. SRDNet: Scratch-Reparameterized Inverted-Capacity & Foveated-Bridge Net
# ===========================================================================
class SRDNet(nn.Module):
    """Scheme 1: Full-gradient anti-aliased stem (zero MaxPool) + inverted capacity allocation
    `[P2=48(d=1), P3=112(d=3), P4=160(d=2), P5=224(d=1)]` + near-identity `ScratchRepBlock` +
    Foveated contrast-normalized `P2 -> P3` polyphase bridge.
    """

    def __init__(self) -> None:
        super().__init__()
        c2, c3, c4, c5 = 48, 112, 160, 224
        self.stem = nn.Sequential(
            FusableConvBNAct(3, 32, k=3, s=2, p=1, act="silu"),
            FusableConvBNAct(32, 32, k=3, s=1, p=1, act="silu"),
            PolyRepDown3x3(32, c2, act="silu"),
        )
        self.stage2 = ScratchRepBlock(c2, use_cdc=False, act="silu", res_bn_init=0.2)

        self.down3 = PolyRepDown3x3(c2, c3, act="silu")
        self.stage3 = nn.Sequential(*[ScratchRepBlock(c3, use_cdc=False, act="silu", res_bn_init=0.2) for _ in range(3)])

        self.down4 = PolyRepDown3x3(c3, c4, act="silu")
        self.stage4 = nn.Sequential(*[ScratchRepBlock(c4, use_cdc=False, act="silu", res_bn_init=0.2) for _ in range(2)])

        self.down5 = PolyRepDown3x3(c4, c5, act="silu")
        self.stage5 = nn.Sequential(ScratchRepBlock(c5, use_cdc=False, act="silu", res_bn_init=0.2))

        self.bridge = FoveatedPolyphaseBridge(c2, c3, c4, mid=32)
        self.out_channels = [c3, c4, c5]
        self.out_strides = [8, 16, 32]

    def switch_to_deploy(self) -> None:
        _deploy_children(self)

    def fuse(self) -> "SRDNet":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        p2 = self.stage2(self.stem(x))
        p3 = self.stage3(self.down3(p2))
        p4 = self.stage4(self.down4(p3))
        p5 = self.stage5(self.down5(p4))
        p3_out = self.bridge(p2, p3, p4)
        return [p3_out, p4, p5]


# ===========================================================================
# 02. DoGCSCNet: Physics-Informed Fusable DoG & 2D Clutter-Suppression Net
# ===========================================================================
class DoGCSCNet(nn.Module):
    """Scheme 2: Zero-DC contrast stem + algebraically fusable 5x5 Mexican-Hat Difference-of-Gaussians
    (`FusableDoGBlock`) + 2D orthogonal strip 1D-clutter canceller (`min(|dH|, |dV|)`) + semantic P2 fold.
    """

    def __init__(self) -> None:
        super().__init__()
        c2, c3, c4, c5 = 48, 96, 160, 224
        self.stem = nn.Sequential(
            FusableConvBNAct(3, 32, k=3, s=2, p=1, act="silu"),
            ScratchRepConv3x3(32, use_cdc=True, act="silu"),
            PolyRepDown3x3(32, c2, act="silu"),
        )
        self.stage2 = FusableDoGBlock(c2, groups=2)
        self.p2_clutter = IsotropicStripClutterCanceller(c2, k=7)

        self.down3 = PolyRepDown3x3(c2, c3, act="silu")
        self.stage3 = nn.Sequential(FusableDoGBlock(c3, groups=3), FusableDoGBlock(c3, groups=3), ScratchRepBlock(c3))

        self.down4 = PolyRepDown3x3(c3, c4, act="silu")
        self.stage4 = nn.Sequential(FusableDoGBlock(c4, groups=5), ScratchRepBlock(c4))

        self.down5 = PolyRepDown3x3(c4, c5, act="silu")
        self.stage5 = nn.Sequential(ScratchRepBlock(c5))

        self.sem_p3 = FusableConvBNAct(c3, 32, k=1, s=1, p=0, act="silu")
        self.sem_p4 = FusableConvBNAct(c4, 32, k=1, s=1, p=0, act="silu")
        self.sem_mask = nn.Conv2d(32, 1, 3, 1, 1, bias=True)
        nn.init.constant_(self.sem_mask.bias, 1.0)
        self.p2_fold = OrthogonalHaarFold2x2(c2, c3, act=None, bn_init=0.2)
        self.p3_clutter = IsotropicStripClutterCanceller(c3, k=7)
        self.gamma = nn.Parameter(torch.tensor(0.2))

        self.out_channels = [c3, c4, c5]
        self.out_strides = [8, 16, 32]

    def switch_to_deploy(self) -> None:
        _deploy_children(self)

    def fuse(self) -> "DoGCSCNet":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        p2 = self.p2_clutter(self.stage2(self.stem(x)))
        p3 = self.stage3(self.down3(p2))
        p4 = self.stage4(self.down4(p3))
        p5 = self.stage5(self.down5(p4))

        sem = self.sem_p3(p3) + F.interpolate(self.sem_p4(p4), size=p3.shape[-2:], mode="nearest")
        gate = torch.sigmoid(F.interpolate(self.sem_mask(sem), size=p2.shape[-2:], mode="nearest"))
        p3_out = self.p3_clutter(p3 + self.gamma * self.p2_fold(p2 * gate))
        return [p3_out, p4, p5]


# ===========================================================================
# 03. DenseAggUAVNet: Variance-Normalized One-Shot Dense Gradient-Highway Net
# ===========================================================================
class DenseAggUAVNet(nn.Module):
    """Scheme 3: Shortest-gradient-diameter (=1) One-Shot Dense Aggregation with analytical `1/sqrt(K+1)`
    variance normalization and Peak-minus-Mean Contrast Gate (no tiny-target-erasing global SE).
    """

    def __init__(self) -> None:
        super().__init__()
        c2, c3, c4, c5 = 48, 112, 160, 224
        self.stem = nn.Sequential(
            FusableConvBNAct(3, 32, k=3, s=2, p=1, act="silu"),
            FusableConvBNAct(32, 32, k=3, s=1, p=1, act="silu"),
            PolyRepDown3x3(32, c2, act="silu"),
        )
        self.stage2 = ScratchOSABlock(c2, c_mid=32, c_out=c2, k_layers=2, shortcut=True)

        self.down3 = OrthogonalHaarFold2x2(c2, c3, act="silu")
        self.stage3 = ScratchOSABlock(c3, c_mid=80, c_out=c3, k_layers=4, shortcut=True)

        self.down4 = OrthogonalHaarFold2x2(c3, c4, act="silu")
        self.stage4 = ScratchOSABlock(c4, c_mid=112, c_out=c4, k_layers=4, shortcut=True)

        self.down5 = PolyRepDown3x3(c4, c5, act="silu")
        self.stage5 = ScratchOSABlock(c5, c_mid=144, c_out=c5, k_layers=3, shortcut=True)

        self.bridge = FoveatedPolyphaseBridge(c2, c3, c4, mid=32)
        self.out_channels = [c3, c4, c5]
        self.out_strides = [8, 16, 32]

    def switch_to_deploy(self) -> None:
        _deploy_children(self)

    def fuse(self) -> "DenseAggUAVNet":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        p2 = self.stage2(self.stem(x))
        p3 = self.stage3(self.down3(p2))
        p4 = self.stage4(self.down4(p3))
        p5 = self.stage5(self.down5(p4))
        p3_out = self.bridge(p2, p3, p4)
        return [p3_out, p4, p5]


# ===========================================================================
# 04. WPDNet: Orthonormal Wavelet Energy-Preserving Phase-Decoupled Backbone
# ===========================================================================
class WPDNet(nn.Module):
    """Scheme 4: Zero-loss `PixelUnshuffle(2)` + condition-number-1 Orthonormal Haar Stem (`640 -> 160`
    preserving 100% of raw pixel energy!) + Low/High-Frequency Decoupled Routing (`LL` down to semantic
    stages, semantic-gated `[LH, HL, HH]` high-frequency phase subbands preserved at `P3` & `P4`).
    """

    def __init__(self) -> None:
        super().__init__()
        c2, c3, c4, c5 = 48, 96, 160, 224
        # Zero-pixel-loss 640->320->160 stem
        self.pixel_lift = nn.PixelUnshuffle(2)  # 3 -> 12ch @ 320x320 (0% info loss!)
        self.stem320 = nn.Sequential(
            FusableConvBNAct(12, 32, k=3, s=1, p=1, act="silu"),
            FusableConvBNAct(32, 32, k=3, s=1, p=1, act="silu"),
        )
        self.stem_haar = OrthogonalHaarFold2x2(32, c2, act="silu")  # 320 -> 160 orthonormal fold
        self.stage2 = ScratchRepBlock(c2, act="silu")

        # Explicit LL / HF Wavelet split P2 (160^2) -> P3 (80^2)
        self.unshuf = nn.PixelUnshuffle(2)
        self.p2_ll_to_p3 = FusableConvBNAct(c2, c3, k=3, s=1, p=1, act="silu")
        self.p2_hf_proj = FusableConvBNAct(c2 * 3, 48, k=1, s=1, p=0, act="silu", ortho_init=True)
        self.stage3 = nn.Sequential(ScratchRepBlock(c3), ScratchRepBlock(c3), ScratchRepBlock(c3))

        # Explicit LL / HF Wavelet split P3 (80^2) -> P4 (40^2)
        self.p3_ll_to_p4 = FusableConvBNAct(c3, c4, k=3, s=1, p=1, act="silu")
        self.p3_hf_proj = FusableConvBNAct(c3 * 3, 48, k=1, s=1, p=0, act="silu", ortho_init=True)
        self.stage4 = nn.Sequential(ScratchRepBlock(c4), ScratchRepBlock(c4))

        self.down5 = OrthogonalHaarFold2x2(c4, c5, act="silu")
        self.stage5 = nn.Sequential(ScratchRepBlock(c5))

        # Top-down semantic gates purifying high-frequency subbands before recomposition
        self.p4_hf_gate = FusableConvBNAct(c5, 48, k=1, s=1, p=0, act=None)
        self.p4_recomp = FusableConvBNAct(c4 + 48, c4, k=1, s=1, p=0, act="silu")
        self.p3_hf_gate = FusableConvBNAct(c4, 48, k=1, s=1, p=0, act=None)
        self.p3_recomp = FusableConvBNAct(c3 + 48, c3, k=1, s=1, p=0, act="silu")

        self.out_channels = [c3, c4, c5]
        self.out_strides = [8, 16, 32]

    def _haar_split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        u = self.unshuf(x).view(b, c, 4, h // 2, w // 2)
        u00, u01, u10, u11 = u[:, :, 0], u[:, :, 1], u[:, :, 2], u[:, :, 3]
        ll = 0.5 * (u00 + u01 + u10 + u11)
        lh = 0.5 * (u00 + u01 - u10 - u11)
        hl = 0.5 * (u00 - u01 + u10 - u11)
        hh = 0.5 * (u00 - u01 - u10 + u11)
        return ll, torch.cat([lh, hl, hh], dim=1)

    def switch_to_deploy(self) -> None:
        _deploy_children(self)

    def fuse(self) -> "WPDNet":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        p2 = self.stage2(self.stem_haar(self.stem320(self.pixel_lift(x))))

        p2_ll, p2_hf = self._haar_split(p2)
        p3 = self.stage3(self.p2_ll_to_p3(p2_ll))

        p3_ll, p3_hf = self._haar_split(p3)
        p4 = self.stage4(self.p3_ll_to_p4(p3_ll))
        p5 = self.stage5(self.down5(p4))

        g4 = torch.sigmoid(F.interpolate(self.p4_hf_gate(p5), size=p4.shape[-2:], mode="nearest"))
        p4_out = self.p4_recomp(torch.cat([p4, self.p3_hf_proj(p3_hf) * g4], dim=1))

        g3 = torch.sigmoid(F.interpolate(self.p3_hf_gate(p4_out), size=p3.shape[-2:], mode="nearest"))
        p3_out = self.p3_recomp(torch.cat([p3, self.p2_hf_proj(p2_hf) * g3], dim=1))
        return [p3_out, p4_out, p5]


# ===========================================================================
# 05. AsymCoupledNet: Asymmetric Leader-Semantic & Sub-Grid Moment Dual-Rail
# ===========================================================================
class AsymCoupledNet(nn.Module):
    """Scheme 5: Overcomes HRNet_Scratch's multi-branch gradient interference (`0.672`) via an asymmetric
    Leader-Follower Dual-Rail architecture:
      - Leader Rail (>95% params): pure single-stream dense residual highway `[112, 160, 224]`
      - Follower Rail (<0.06M params): persistent `32ch @ 160x160` micro-detail ribbon
      - Coupler: one-way semantic mask + analytical sub-grid first/second-order geometric moment encoder!
    """

    def __init__(self) -> None:
        super().__init__()
        c_entry, c_micro = 48, 32
        c3, c4, c5 = 112, 160, 224
        self.stem = nn.Sequential(
            FusableConvBNAct(3, 32, k=3, s=2, p=1, act="silu"),
            FusableConvBNAct(32, 32, k=3, s=1, p=1, act="silu"),
            PolyRepDown3x3(32, c_entry, act="silu"),
        )

        # Follower Rail: persistent 160x160 32-channel sub-pixel geometric ribbon (never downsampled!)
        self.micro_in = FusableConvBNAct(c_entry, c_micro, k=1, s=1, p=0, act="silu")
        self.micro_rail = nn.Sequential(
            ScratchRepBlock(c_micro, use_cdc=True, act="silu"),
            ScratchRepConv3x3(c_micro, use_cdc=True, act="silu"),
        )

        # Leader Rail: pure unimodal dense residual highway (guaranteed scratch convergence!)
        self.down3 = PolyRepDown3x3(c_entry, c3, act="silu")
        self.leader3 = nn.Sequential(ScratchRepBlock(c3), ScratchRepBlock(c3), ScratchRepBlock(c3))

        self.down4 = PolyRepDown3x3(c3, c4, act="silu")
        self.leader4 = nn.Sequential(ScratchRepBlock(c4), ScratchRepBlock(c4))

        self.down5 = PolyRepDown3x3(c4, c5, act="silu")
        self.leader5 = nn.Sequential(ScratchRepBlock(c5))

        self.coupler = SubGridMomentCoupler(c_micro, c3, c4)
        self.out_channels = [c3, c4, c5]
        self.out_strides = [8, 16, 32]

    def switch_to_deploy(self) -> None:
        _deploy_children(self)

    def fuse(self) -> "AsymCoupledNet":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        entry = self.stem(x)
        micro = self.micro_rail(self.micro_in(entry))

        p3 = self.leader3(self.down3(entry))
        p4 = self.leader4(self.down4(p3))
        p5 = self.leader5(self.down5(p4))

        p3_out = self.coupler(micro, p3, p4)
        return [p3_out, p4, p5]


# ===========================================================================
# 06. OrthoStarNet: Orthogonal-Isometric Quadratic Star-Subspace Backbone
# ===========================================================================
class OrthoStarNet(nn.Module):
    """Scheme 6: Orthogonal Isometric Initialization (`kappa(W)=1`) + Dense Variance-Stabilized Quadratic
    Hadamard Subspace (`SiLU(A) * tanh(B) * sqrt(2)`) implicitly spanning `O(C^2)` second-order matched-filter
    cross-correlations for low-SNR point-target detection without wide channel bloat.
    """

    def __init__(self) -> None:
        super().__init__()
        c2, c3, c4, c5 = 48, 112, 160, 224
        self.stem = nn.Sequential(
            FusableConvBNAct(3, 32, k=3, s=2, p=1, act="silu"),
            FusableConvBNAct(32, 32, k=3, s=1, p=1, act="silu", ortho_init=True),
            PolyRepDown3x3(32, c2, act="silu"),
        )
        self.stage2 = OrthoQuadraticStarBlock(c2, expand=1.5)

        self.down3 = PolyRepDown3x3(c2, c3, act="silu")
        self.stage3 = nn.Sequential(
            OrthoQuadraticStarBlock(c3, expand=1.5),
            OrthoQuadraticStarBlock(c3, expand=1.5),
            OrthoQuadraticStarBlock(c3, expand=1.5),
        )

        self.down4 = PolyRepDown3x3(c3, c4, act="silu")
        self.stage4 = nn.Sequential(
            OrthoQuadraticStarBlock(c4, expand=1.5),
            OrthoQuadraticStarBlock(c4, expand=1.5),
        )

        self.down5 = PolyRepDown3x3(c4, c5, act="silu")
        self.stage5 = nn.Sequential(
            OrthoQuadraticStarBlock(c5, expand=1.5),
        )

        # Quadratic local energy + foveated P2->P3 bridge
        self.bridge = FoveatedPolyphaseBridge(c2, c3, c4, mid=32)
        self.out_channels = [c3, c4, c5]
        self.out_strides = [8, 16, 32]

    def switch_to_deploy(self) -> None:
        _deploy_children(self)

    def fuse(self) -> "OrthoStarNet":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        p2 = self.stage2(self.stem(x))
        p3 = self.stage3(self.down3(p2))
        p4 = self.stage4(self.down4(p3))
        p5 = self.stage5(self.down5(p4))
        p3_out = self.bridge(p2, p3, p4)
        return [p3_out, p4, p5]


# ===========================================================================
# 07. CFARContextNet: Multi-Scale Axial 5x5 Context & Differentiable CFAR Net
# ===========================================================================
class CFARContextNet(nn.Module):
    """Scheme 7: Solves P3 receptive-field poverty without fragile scratch Self-Attention via 5-branch
    Multi-Scale/Axial `5x5` Reparameterization (`3x3 + 1x5 + 5x1 + Dilated-3x3 + 1x1 -> single 5x5`) paired
    with a Differentiable Annular-Guard Constant-False-Alarm-Rate (CFAR) `P2 -> P3` contrast bridge!
    """

    def __init__(self) -> None:
        super().__init__()
        c2, c3, c4, c5 = 48, 112, 160, 224
        self.stem = nn.Sequential(
            FusableConvBNAct(3, 32, k=3, s=2, p=1, act="silu"),
            FusableConvBNAct(32, 32, k=3, s=1, p=1, act="silu"),
            PolyRepDown3x3(32, c2, act="silu"),
        )
        self.stage2 = RepContextBlock(c2, groups=2)

        self.down3 = PolyRepDown3x3(c2, c3, act="silu")
        self.stage3 = nn.Sequential(RepContextBlock(c3, groups=4), RepContextBlock(c3, groups=4), ScratchRepBlock(c3))

        self.down4 = PolyRepDown3x3(c3, c4, act="silu")
        self.stage4 = nn.Sequential(RepContextBlock(c4, groups=5), RepContextBlock(c4, groups=5))

        self.down5 = PolyRepDown3x3(c4, c5, act="silu")
        self.stage5 = nn.Sequential(ScratchRepBlock(c5))

        self.cfar_bridge = DifferentiableCFARBridge(c2, c3, c4, mid=32)
        self.out_channels = [c3, c4, c5]
        self.out_strides = [8, 16, 32]

    def switch_to_deploy(self) -> None:
        _deploy_children(self)

    def fuse(self) -> "CFARContextNet":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        p2 = self.stage2(self.stem(x))
        p3 = self.stage3(self.down3(p2))
        p4 = self.stage4(self.down4(p3))
        p5 = self.stage5(self.down5(p4))
        p3_out = self.cfar_bridge(p2, p3, p4)
        return [p3_out, p4, p5]


# ---------------------------------------------------------------------------
# Registry & Experiment Metadata
# ---------------------------------------------------------------------------
EXP_SPECS = OrderedDict(
    [
        ("01_SRDNet", ("SRDNet", "Inverted-Capacity Reparameterized & Foveated Polyphase Pyramid [112,160,224]")),
        ("02_DoGCSCNet", ("DoGCSCNet", "Physics-Informed Fusable 5x5 DoG & 2D Orthogonal Strip Clutter Canceller")),
        ("03_DenseAggUAVNet", ("DenseAggUAVNet", "Variance-Normalized One-Shot Dense Gradient-Highway Backbone")),
        ("04_WPDNet", ("WPDNet", "Zero-Loss PixelUnshuffle + Orthonormal Wavelet LL/HF Phase-Decoupled Backbone")),
        ("05_AsymCoupledNet", ("AsymCoupledNet", "Asymmetric Wide-Semantic Leader + Persistent 160^2 Sub-Grid Moment Rail")),
        ("06_OrthoStarNet", ("OrthoStarNet", "Orthogonal-Isometric Dense Quadratic Star-Subspace Matched-Filter Backbone")),
        ("07_CFARContextNet", ("CFARContextNet", "Multi-Scale Axial 5x5 Context RepBlock + Differentiable Annular-CFAR Bridge")),
    ]
)

ALL_8_SCRATCH_EXPS = (
    "00_Baseline_R18",
    *tuple(EXP_SPECS.keys()),
)

BACKBONE_CLASS_MAP = {
    "SRDNet": SRDNet,
    "DoGCSCNet": DoGCSCNet,
    "DenseAggUAVNet": DenseAggUAVNet,
    "WPDNet": WPDNet,
    "AsymCoupledNet": AsymCoupledNet,
    "OrthoStarNet": OrthoStarNet,
    "CFARContextNet": CFARContextNet,
}


def register_uav_scratch8_backbones() -> None:
    """Dynamically registers all 7 scratch backbone classes into `ultralytics.nn.tasks` globals."""
    import ultralytics.nn.tasks as tasks_mod

    for name, cls in BACKBONE_CLASS_MAP.items():
        setattr(tasks_mod, name, cls)
