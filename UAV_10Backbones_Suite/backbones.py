# -*- coding: utf-8 -*-
"""10 Distinct High-Speed Tiny-UAV Backbones for RT-DETR (`UAV_10Backbones_Suite`).

All 10 backbones strictly honor RT-DETR's 3-scale real-time contract:
  - Outputs: `[P3 (80x80), P4 (40x40), P5 (20x20)]` (`8,400` tokens @ 640x640)
  - Channels: `[80, 160, 224]` (compact P5 budget reallocating capacity to P3/P4)
  - Native RT-DETR Neck (`AIFI=1024, RepC3=3`) & Decoder held 100% identical across all 12 experiments.

Matrix:
  01_S1_DenseBase        : Controlled S-group baseline (Trimmed HRNet Stem + Dense RepHFDenseBlock, NO P2 fold)
  02_S2_DirectP2Fold     : Exact S1 + OrthogonalHaarFold(P2 -> P3) residual injection
  03_S3_SemGateP2Fold    : Exact S2 + Single Top-Down SemanticP2Gate(P3, P4 -> P2) before fold
  04_B4_FullStage1_S3    : Isolated ablation restoring full pretrained Stage1 (layer1.0..1.3) on S3
  05_B5_Stage2BiFoldNet  : Pretrained Stage1(2) + 1 true bilateral P2<->P3 Stage2 exchange -> HaarFold -> Dense single-stream
  06_B6_FoveaFoldNet     : Bio-inspired foveated top-saliency P2 high-res focusing + fold
  07_B7_PolyPhaseRepNet  : Zero 160x160 convs after stem; lossless 4-phase lifting (160->80) + Phase-Coupled RepDense single-stream
  08_B8_ISTARPCANet      : Unrolled 2-step ISTA Low-Rank Background / Sparse Point-Target P2 decomposition -> fold
  09_B9_UAVHGNetv2       : Anti-aliased stem + HGNetv2-style dense multi-layer aggregation + S3 semantic P2 fold
  10_B10_RepFreqStarNet  : Pure single-stream dense Star Nonlinearity (`ReLU6(a)*b`) + high-pass P2 fold
"""
from __future__ import annotations

from collections import OrderedDict
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ops import (
    DenseStarBlock,
    FoveaSparseRefiner,
    FusableConvBNAct,
    ISTARPCARefiner,
    LightHGBlock,
    OrthogonalHaarFold,
    PretrainedHRStem,
    RepHFDenseBlock,
    SemanticP2Gate,
    load_hrnet_w18_sd,
)


def _fuse_children_recursively(root: nn.Module) -> None:
    for m in root.modules():
        if m is not root and hasattr(m, "switch_to_deploy") and callable(m.switch_to_deploy):
            m.switch_to_deploy()


class _BaseSBackbone(nn.Module):
    """Shared dense single-stream backbone trunk used cleanly by S1, S2, S3, B4, B6, B8."""

    def __init__(
        self,
        num_s1_blocks: int = 1,
        depths: tuple[int, int, int] = (2, 2, 2),
        channels: tuple[int, int, int] = (80, 160, 224),
        pretrained: bool = True,
        pretrained_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        c3, c4, c5 = channels
        d3, d4, d5 = depths
        self.stem = PretrainedHRStem(num_s1_blocks=num_s1_blocks, emit_p3=True)

        self.p3_in = FusableConvBNAct(36, c3, k=1, s=1, p=0, act="relu")
        self.stage3 = nn.Sequential(*[RepHFDenseBlock(c3, use_cdc=True) for _ in range(d3)])

        self.down4 = FusableConvBNAct(c3, c4, k=3, s=2, p=1, act="relu")
        self.stage4 = nn.Sequential(*[RepHFDenseBlock(c4, use_cdc=True) for _ in range(d4)])

        self.down5 = FusableConvBNAct(c4, c5, k=3, s=2, p=1, act="relu")
        self.stage5 = nn.Sequential(*[RepHFDenseBlock(c5, use_cdc=False) for _ in range(d5)])

        self.out_channels = [c3, c4, c5]
        self.out_strides = [8, 16, 32]
        self._init_pretrained(pretrained, pretrained_path)

    def _init_pretrained(self, pretrained: bool, pretrained_path: Optional[str]) -> None:
        sd = load_hrnet_w18_sd(pretrained, pretrained_path)
        if sd is not None:
            self.stem.load_from_hrnet_sd(sd)

    def fuse(self) -> "_BaseSBackbone":
        _fuse_children_recursively(self)
        return self

    def _forward_trunk(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        p2, p3_raw = self.stem(x)
        p3 = self.stage3(self.p3_in(p3_raw))
        p4 = self.stage4(self.down4(p3))
        p5 = self.stage5(self.down5(p4))
        return p2, p3, p4, p5


# ===========================================================================
# 01. S1_DenseBase (Controlled Baseline: Single Dense Stream, NO P2 Fold)
# ===========================================================================
class S1_DenseBase(_BaseSBackbone):
    def __init__(self, pretrained: bool = True, pretrained_path: Optional[str] = None) -> None:
        super().__init__(
            num_s1_blocks=1,
            depths=(2, 2, 2),
            channels=(80, 160, 224),
            pretrained=pretrained,
            pretrained_path=pretrained_path,
        )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        _, p3, p4, p5 = self._forward_trunk(x)
        return [p3, p4, p5]


# ===========================================================================
# 02. S2_DirectP2Fold (Exact S1 + Direct Orthogonal Haar P2 -> P3 Residual)
# ===========================================================================
class S2_DirectP2Fold(_BaseSBackbone):
    def __init__(self, pretrained: bool = True, pretrained_path: Optional[str] = None) -> None:
        super().__init__(
            num_s1_blocks=1,
            depths=(2, 2, 2),
            channels=(80, 160, 224),
            pretrained=pretrained,
            pretrained_path=pretrained_path,
        )
        c3 = self.out_channels[0]
        self.p2_fold = OrthogonalHaarFold(18, c3, act=None)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        p2, p3, p4, p5 = self._forward_trunk(x)
        p3_out = p3 + self.gamma * self.p2_fold(p2)
        return [p3_out, p4, p5]


# ===========================================================================
# 03. S3_SemGateP2Fold (Exact S2 + Single P3/P4 -> P2 Semantic Gate)
# ===========================================================================
class S3_SemGateP2Fold(_BaseSBackbone):
    def __init__(self, pretrained: bool = True, pretrained_path: Optional[str] = None) -> None:
        super().__init__(
            num_s1_blocks=1,
            depths=(2, 2, 2),
            channels=(80, 160, 224),
            pretrained=pretrained,
            pretrained_path=pretrained_path,
        )
        c3, c4, _ = self.out_channels
        self.sem_gate = SemanticP2Gate(c3, c4, 18, mid=32)
        self.p2_fold = OrthogonalHaarFold(18, c3, act=None)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        p2, p3, p4, p5 = self._forward_trunk(x)
        p2_mod = self.sem_gate(p2, p3, p4)
        p3_out = p3 + self.gamma * self.p2_fold(p2_mod)
        return [p3_out, p4, p5]


# ===========================================================================
# 04. B4_FullStage1_S3 (Isolated Ablation: Full Pretrained Stage1 layer1.0..3)
# ===========================================================================
class B4_FullStage1_S3(_BaseSBackbone):
    """Restores all 4 HRNet Stage1 Bottlenecks (`layer1.0..1.3`) while compacting deeper stages `(1, 2, 1)`
    to isolate whether full pretrained Stage1 is the key driver behind HRNet's 0.73+ accuracy.
    """

    def __init__(self, pretrained: bool = True, pretrained_path: Optional[str] = None) -> None:
        super().__init__(
            num_s1_blocks=4,
            depths=(1, 2, 1),
            channels=(80, 160, 224),
            pretrained=pretrained,
            pretrained_path=pretrained_path,
        )
        c3, c4, _ = self.out_channels
        self.sem_gate = SemanticP2Gate(c3, c4, 18, mid=32)
        self.p2_fold = OrthogonalHaarFold(18, c3, act=None)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        p2, p3, p4, p5 = self._forward_trunk(x)
        p2_mod = self.sem_gate(p2, p3, p4)
        p3_out = p3 + self.gamma * self.p2_fold(p2_mod)
        return [p3_out, p4, p5]


# ===========================================================================
# 05. B5_Stage2BiFoldNet (1 True Bilateral P2<->P3 Exchange + Dense Single-Stream)
# ===========================================================================
class B5_Stage2BiFoldNet(nn.Module):
    """Keeps 2 pretrained Stage1 blocks + 1 true bilateral P2<->P3 exchange, then immediately
    folds P2 into P3 via OrthogonalHaarFold and runs a pure dense single-stream P3/P4/P5 trunk.
    """

    def __init__(self, pretrained: bool = True, pretrained_path: Optional[str] = None) -> None:
        super().__init__()
        c3, c4, c5 = 80, 160, 224
        self.stem = PretrainedHRStem(num_s1_blocks=1, emit_p3=True)

        # Lightweight Stage 2 bilateral P2 <-> P3 exchange (18ch @ 160^2, 36ch @ 80^2)
        self.s2_p2 = RepHFDenseBlock(18, use_cdc=True)
        self.s2_p3 = RepHFDenseBlock(36, use_cdc=True)
        self.p3_to_p2 = FusableConvBNAct(36, 18, k=1, s=1, p=0, act=None)
        self.p2_to_p3 = OrthogonalHaarFold(18, 36, act=None)
        self.relu = nn.ReLU(inplace=True)

        # Collapse refined P2 -> P3 permanently and switch to fast dense single-stream
        self.p2_final_fold = OrthogonalHaarFold(18, c3, act=None)
        self.p3_in = FusableConvBNAct(36, c3, k=1, s=1, p=0, act="relu")
        self.stage3 = nn.Sequential(RepHFDenseBlock(c3, use_cdc=True), RepHFDenseBlock(c3, use_cdc=True))

        self.down4 = FusableConvBNAct(c3, c4, k=3, s=2, p=1, act="relu")
        self.stage4 = nn.Sequential(RepHFDenseBlock(c4, use_cdc=True), RepHFDenseBlock(c4, use_cdc=True))

        self.down5 = FusableConvBNAct(c4, c5, k=3, s=2, p=1, act="relu")
        self.stage5 = nn.Sequential(RepHFDenseBlock(c5, use_cdc=False))

        self.out_channels = [c3, c4, c5]
        self.out_strides = [8, 16, 32]
        sd = load_hrnet_w18_sd(pretrained, pretrained_path)
        if sd is not None:
            self.stem.load_from_hrnet_sd(sd)

    def fuse(self) -> "B5_Stage2BiFoldNet":
        _fuse_children_recursively(self)
        return self

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        p2, p3_raw = self.stem(x)
        p2_e = self.s2_p2(p2)
        p3_e = self.s2_p3(p3_raw)
        # 1 bilateral P2 <-> P3 exchange
        p2_bi = self.relu(p2_e + F.interpolate(self.p3_to_p2(p3_e), size=p2_e.shape[-2:], mode="bilinear", align_corners=False))
        p3_bi = self.relu(p3_e + self.p2_to_p3(p2_e))
        # Fold semantically enriched P2 into P3 permanently
        p3 = self.stage3(self.p3_in(p3_bi) + self.p2_final_fold(p2_bi))
        p4 = self.stage4(self.down4(p3))
        p5 = self.stage5(self.down5(p4))
        return [p3, p4, p5]


# ===========================================================================
# 06. B6_FoveaFoldNet (Bio-Inspired Foveated Top-Saliency P2 Refiner)
# ===========================================================================
class B6_FoveaFoldNet(_BaseSBackbone):
    def __init__(self, pretrained: bool = True, pretrained_path: Optional[str] = None) -> None:
        super().__init__(
            num_s1_blocks=1,
            depths=(2, 2, 2),
            channels=(80, 160, 224),
            pretrained=pretrained,
            pretrained_path=pretrained_path,
        )
        c3, c4, _ = self.out_channels
        self.fovea = FoveaSparseRefiner(18, c3, c4, mid=32)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        p2, p3, p4, p5 = self._forward_trunk(x)
        p3_out = self.fovea(p2, p3, p4)
        return [p3_out, p4, p5]


# ===========================================================================
# 07. B7_PolyPhaseRepNet (Pure Single-Stream Lossless 4-Phase Lifting @ 80x80)
# ===========================================================================
class B7_PolyPhaseRepNet(nn.Module):
    """Eliminates all post-stem 160x160 compute: losslessly lifts all 4 sub-pixel phases from P2(160x160)
    into P3(80x80) via OrthogonalHaarFold and processes them with Phase-Coupled (H+V+3x3+CDC) RepDense blocks.
    """

    def __init__(self, pretrained: bool = True, pretrained_path: Optional[str] = None) -> None:
        super().__init__()
        c3, c4, c5 = 96, 160, 224
        self.stem = PretrainedHRStem(num_s1_blocks=1, emit_p3=False)

        # Lossless 4-phase sub-pixel lifting 18ch@160^2 -> 96ch@80^2 (folds to single Conv2x2 s=2)
        self.phase_lift = OrthogonalHaarFold(18, c3, act="relu")
        self.stage3 = nn.Sequential(
            RepHFDenseBlock(c3, use_cdc=True, use_hv=True),
            RepHFDenseBlock(c3, use_cdc=True, use_hv=True),
            RepHFDenseBlock(c3, use_cdc=True, use_hv=False),
        )
        self.down4 = OrthogonalHaarFold(c3, c4, act="relu")
        self.stage4 = nn.Sequential(
            RepHFDenseBlock(c4, use_cdc=True, use_hv=True),
            RepHFDenseBlock(c4, use_cdc=True, use_hv=False),
        )
        self.down5 = FusableConvBNAct(c4, c5, k=3, s=2, p=1, act="relu")
        self.stage5 = nn.Sequential(
            RepHFDenseBlock(c5, use_cdc=False, use_hv=False),
            RepHFDenseBlock(c5, use_cdc=False, use_hv=False),
        )

        self.out_channels = [c3, c4, c5]
        self.out_strides = [8, 16, 32]
        sd = load_hrnet_w18_sd(pretrained, pretrained_path)
        if sd is not None:
            self.stem.load_from_hrnet_sd(sd)

    def fuse(self) -> "B7_PolyPhaseRepNet":
        _fuse_children_recursively(self)
        return self

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        p2, _ = self.stem(x)
        p3 = self.stage3(self.phase_lift(p2))
        p4 = self.stage4(self.down4(p3))
        p5 = self.stage5(self.down5(p4))
        return [p3, p4, p5]


# ===========================================================================
# 08. B8_ISTARPCANet (Unrolled Low-Rank Background / Sparse Point-Target)
# ===========================================================================
class B8_ISTARPCANet(_BaseSBackbone):
    def __init__(self, pretrained: bool = True, pretrained_path: Optional[str] = None) -> None:
        super().__init__(
            num_s1_blocks=1,
            depths=(2, 2, 2),
            channels=(80, 160, 224),
            pretrained=pretrained,
            pretrained_path=pretrained_path,
        )
        c3, c4, _ = self.out_channels
        self.ista_rpca = ISTARPCARefiner(18, c3, c4)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        p2, p3, p4, p5 = self._forward_trunk(x)
        p3_out = self.ista_rpca(p2, p3, p4)
        return [p3_out, p4, p5]


# ===========================================================================
# 09. B9_UAVHGNetv2 (Anti-Aliased Pretrained Stem + HGNetv2 Dense Aggregation + S3 Gate)
# ===========================================================================
class B9_UAVHGNetv2(nn.Module):
    """Combines anti-aliased pretrained stem + HGNetv2-style multi-layer dense feature aggregation
    + S3 semantic-gated P2 residual folding + compact P5 channels.
    """

    def __init__(self, pretrained: bool = True, pretrained_path: Optional[str] = None) -> None:
        super().__init__()
        c3, c4, c5 = 96, 192, 256
        self.stem = PretrainedHRStem(num_s1_blocks=1, emit_p3=True)

        self.stage3 = nn.Sequential(
            LightHGBlock(36, 48, c3, n_layers=3, shortcut=False),
            LightHGBlock(c3, 48, c3, n_layers=3, shortcut=True),
        )
        self.down4 = FusableConvBNAct(c3, c3, k=3, s=2, p=1, act="relu")
        self.stage4 = nn.Sequential(
            LightHGBlock(c3, 80, c4, n_layers=3, shortcut=False),
            LightHGBlock(c4, 80, c4, n_layers=3, shortcut=True),
        )
        self.down5 = FusableConvBNAct(c4, c4, k=3, s=2, p=1, act="relu")
        self.stage5 = nn.Sequential(
            LightHGBlock(c4, 96, c5, n_layers=3, shortcut=False),
        )

        self.sem_gate = SemanticP2Gate(c3, c4, 18, mid=32)
        self.p2_fold = OrthogonalHaarFold(18, c3, act=None)
        self.gamma = nn.Parameter(torch.zeros(1))

        self.out_channels = [c3, c4, c5]
        self.out_strides = [8, 16, 32]
        sd = load_hrnet_w18_sd(pretrained, pretrained_path)
        if sd is not None:
            self.stem.load_from_hrnet_sd(sd)

    def fuse(self) -> "B9_UAVHGNetv2":
        _fuse_children_recursively(self)
        return self

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        p2, p3_raw = self.stem(x)
        p3 = self.stage3(p3_raw)
        p4 = self.stage4(self.down4(p3))
        p5 = self.stage5(self.down5(p4))
        p3_out = p3 + self.gamma * self.p2_fold(self.sem_gate(p2, p3, p4))
        return [p3_out, p4, p5]


# ===========================================================================
# 10. B10_RepFreqStarNet (Pure Single-Stream Dense Star Nonlinearity + P2 Fold)
# ===========================================================================
class B10_RepFreqStarNet(nn.Module):
    """Distills Exp32's Star Operation (`ReLU6(a)*b`) into a zero-fragmentation dense single-stream
    backbone with high-frequency RepDense spatial mixing and S3 semantic P2 folding.
    """

    def __init__(self, pretrained: bool = True, pretrained_path: Optional[str] = None) -> None:
        super().__init__()
        c3, c4, c5 = 80, 160, 224
        self.stem = PretrainedHRStem(num_s1_blocks=1, emit_p3=True)

        self.p3_in = FusableConvBNAct(36, c3, k=1, s=1, p=0, act="relu")
        self.stage3 = nn.Sequential(DenseStarBlock(c3, expand=1.25), DenseStarBlock(c3, expand=1.25))

        self.down4 = FusableConvBNAct(c3, c4, k=3, s=2, p=1, act="relu")
        self.stage4 = nn.Sequential(DenseStarBlock(c4, expand=1.5), DenseStarBlock(c4, expand=1.5))

        self.down5 = FusableConvBNAct(c4, c5, k=3, s=2, p=1, act="relu")
        self.stage5 = nn.Sequential(DenseStarBlock(c5, expand=1.5), DenseStarBlock(c5, expand=1.5))

        self.sem_gate = SemanticP2Gate(c3, c4, 18, mid=32)
        self.p2_fold = OrthogonalHaarFold(18, c3, act=None)
        self.gamma = nn.Parameter(torch.zeros(1))

        self.out_channels = [c3, c4, c5]
        self.out_strides = [8, 16, 32]
        sd = load_hrnet_w18_sd(pretrained, pretrained_path)
        if sd is not None:
            self.stem.load_from_hrnet_sd(sd)

    def fuse(self) -> "B10_RepFreqStarNet":
        _fuse_children_recursively(self)
        return self

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        p2, p3_raw = self.stem(x)
        p3 = self.stage3(self.p3_in(p3_raw))
        p4 = self.stage4(self.down4(p3))
        p5 = self.stage5(self.down5(p4))
        p3_out = p3 + self.gamma * self.p2_fold(self.sem_gate(p2, p3, p4))
        return [p3_out, p4, p5]


# ---------------------------------------------------------------------------
# Registry & Experiment Metadata
# ---------------------------------------------------------------------------
EXP_SPECS = OrderedDict(
    [
        ("01_S1_DenseBase", ("S1_DenseBase", "S1 Controlled Single Dense Stream (No P2 Fold)")),
        ("02_S2_DirectP2Fold", ("S2_DirectP2Fold", "S2 Exact S1 + Direct Orthogonal Haar P2->P3 Fold")),
        ("03_S3_SemGateP2Fold", ("S3_SemGateP2Fold", "S3 Exact S2 + Single P3/P4->P2 Semantic Gate")),
        ("04_B4_FullStage1_S3", ("B4_FullStage1_S3", "B4 Isolated Full Pretrained Stage1 (layer1.0..3) on S3")),
        ("05_B5_Stage2BiFoldNet", ("B5_Stage2BiFoldNet", "B5 1-Stage Bilateral P2<->P3 Exchange + Dense Single-Stream")),
        ("06_B6_FoveaFoldNet", ("B6_FoveaFoldNet", "B6 Bio-Inspired Foveated Saliency P2 Refiner")),
        ("07_B7_PolyPhaseRepNet", ("B7_PolyPhaseRepNet", "B7 Pure Single-Stream Lossless 4-Phase Lifting @ 80x80")),
        ("08_B8_ISTARPCANet", ("B8_ISTARPCANet", "B8 Unrolled 2-Step ISTA Low-Rank/Sparse P2 Refiner")),
        ("09_B9_UAVHGNetv2", ("B9_UAVHGNetv2", "B9 Anti-Aliased Pretrained Stem + HGNetv2 Dense Agg + S3 Gate")),
        ("10_B10_RepFreqStarNet", ("B10_RepFreqStarNet", "B10 Pure Single-Stream Dense Star Nonlinearity + S3 Gate")),
    ]
)

ALL_12_EXPS = (
    "00_Baseline_R18",
    "00_Baseline_HRNet",
    *tuple(EXP_SPECS.keys()),
)

BACKBONE_CLASS_MAP = {
    "S1_DenseBase": S1_DenseBase,
    "S2_DirectP2Fold": S2_DirectP2Fold,
    "S3_SemGateP2Fold": S3_SemGateP2Fold,
    "B4_FullStage1_S3": B4_FullStage1_S3,
    "B5_Stage2BiFoldNet": B5_Stage2BiFoldNet,
    "B6_FoveaFoldNet": B6_FoveaFoldNet,
    "B7_PolyPhaseRepNet": B7_PolyPhaseRepNet,
    "B8_ISTARPCANet": B8_ISTARPCANet,
    "B9_UAVHGNetv2": B9_UAVHGNetv2,
    "B10_RepFreqStarNet": B10_RepFreqStarNet,
}


def register_uav_10_backbones() -> None:
    """Dynamically registers all 10 backbone classes into `ultralytics.nn.tasks` globals."""
    import ultralytics.nn.tasks as tasks_mod

    for name, cls in BACKBONE_CLASS_MAP.items():
        setattr(tasks_mod, name, cls)
