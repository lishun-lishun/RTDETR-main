"""ID-R18 (Information-Density-Driven Scale-Bandwidth Reallocation ResNet-18).

Strict experimental hygiene:
  - Every non-innovation component reuses the EXACT `ConvNormLayer` and `BasicBlock`
    from `ultralytics.nn.modules.block` (matching `01_Baseline_R18.yaml` 100%).
  - Zero dynamic attention/Sigmoid gating, zero auxiliary training loss, zero CCFM overlap.
  - 100% native `RTDETR(ckpt) -> model.fuse()` deployment acceleration.

Supports BOTH strictly decoupled single-variable Priority tests (P1a, P1b, P2a, P2b,
P3a, P3b, P5) AND combined architecture candidates (H1..H4b, C1, C2).
"""
from __future__ import annotations

from collections import OrderedDict
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.block import BasicBlock, ConvNormLayer, get_activation


class FuseableDWConvBN(nn.Module):
    """Depthwise Conv2d + BatchNorm2d + Act that algebraically fuses during model.fuse()."""

    def __init__(self, ch: int, k: int = 7, act: Optional[str] = "relu") -> None:
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, k, stride=1, padding=k // 2, groups=ch, bias=False)
        self.bn = nn.BatchNorm2d(ch)
        self.act = nn.Identity() if act is None else get_activation(act)
        self.deployed = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deployed:
            return self.act(self.conv(x))
        return self.act(self.bn(self.conv(x)))

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.deployed:
            return
        self.eval()
        std = torch.sqrt(self.bn.running_var + self.bn.eps)
        scale = self.bn.weight / std
        w = self.conv.weight * scale.reshape(-1, 1, 1, 1)
        b = self.bn.bias - self.bn.running_mean * scale
        fused = nn.Conv2d(
            self.conv.in_channels,
            self.conv.out_channels,
            self.conv.kernel_size,
            stride=self.conv.stride,
            padding=self.conv.padding,
            groups=self.conv.groups,
            bias=True,
        ).to(device=w.device, dtype=w.dtype)
        fused.weight.copy_(w)
        fused.bias.copy_(b)
        self.conv = fused
        self.deployed = True
        if hasattr(self, "bn"):
            delattr(self, "bn")


class PolyPhaseBasicBlock(BasicBlock):
    """Exact RT-DETR BasicBlock except stride-2 shortcut uses PixelUnshuffle(2)+Conv1x1."""

    def __init__(self, ch_in: int, ch_out: int, stride: int = 2, act: str = "relu") -> None:
        super().__init__(ch_in, ch_out, stride=stride, shortcut=False, act=act, variant="d")
        if stride == 2:
            self.short = nn.Sequential(
                OrderedDict(
                    [
                        ("unshuffle", nn.PixelUnshuffle(2)),
                        ("conv", ConvNormLayer(ch_in * 4, ch_out, 1, 1)),
                    ]
                )
            )


class StaticContextExit(nn.Module):
    """Static large-kernel context residual (DWConv7x7 + PW1x1, zero dynamic gating)."""

    def __init__(self, ch: int, k: int = 7, act: str = "relu") -> None:
        super().__init__()
        self.dw = FuseableDWConvBN(ch, k=k, act=act)
        self.pw = ConvNormLayer(ch, ch, 1, 1, act=None)
        nn.init.zeros_(self.pw.norm.weight)
        self.act = get_activation(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.pw(self.dw(x)))


class IsoCSLCBlock(nn.Module):
    """2D Isotropic Center-Surround Local Contrast Block (Priority #5: Target vs. Clutter).

    Physical motivation (optical/IR tiny-target detection):
      - Smooth sky/cloud background: `x - AvgPool(7,7) ≈ 0` -> cancelled.
      - 1D linear clutter (wires, roof edges, poles, tree trunks): strong along one axis,
        so either `x - AvgPool(1,7) ≈ 0` (horizontal edge) or `x - AvgPool(7,1) ≈ 0`
        (vertical edge). Taking `min(|diff_h|, |diff_v|)` cancels 1D linear clutter!
      - Compact 2D tiny UAV: stands out along BOTH axes simultaneously -> preserved!

    Hardware profile: 2 strip AvgPools + 1 Conv1x1 (zero Sigmoid, zero dynamic attention,
    zero-initialized residual so training starts from exact identity mapping).
    """

    def __init__(self, ch: int, k: int = 7, act: str = "relu") -> None:
        super().__init__()
        self.k = int(k)
        self.pad = self.k // 2
        self.proj = ConvNormLayer(ch * 2, ch, 1, 1, act=None)
        nn.init.zeros_(self.proj.norm.weight)
        self.act = get_activation(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1D horizontal & vertical strip surrounds
        bh = F.avg_pool2d(x, kernel_size=(1, self.k), stride=1, padding=(0, self.pad))
        bv = F.avg_pool2d(x, kernel_size=(self.k, 1), stride=1, padding=(self.pad, 0))
        dh = x - bh
        dv = x - bv
        # 2D isotropic local contrast: cancels horizontal & vertical 1D edge clutter
        iso_contrast = torch.minimum(dh.abs(), dv.abs())
        # Signed 2D center-surround contrast (average of H/V surrounds)
        cs_diff = 0.5 * (dh + dv)
        delta = self.proj(torch.cat([cs_diff, iso_contrast], dim=1))
        return self.act(x + delta)


def _make_stage(
    ch_in: int,
    ch_out: int,
    num_blocks: int,
    stride: int,
    act: str = "relu",
    poly_down: bool = False,
    exit_mode: str = "none",
) -> nn.Sequential:
    layers: List[nn.Module] = []
    for i in range(num_blocks):
        s = stride if i == 0 else 1
        cin = ch_in if i == 0 else ch_out
        if i == 0 and s == 2 and poly_down:
            layers.append(PolyPhaseBasicBlock(cin, ch_out, stride=2, act=act))
        else:
            shortcut = (i != 0) or (s == 1 and cin == ch_out)
            layers.append(BasicBlock(cin, ch_out, stride=s, shortcut=shortcut, act=act, variant="d"))
    mode = str(exit_mode).lower()
    if mode == "static_rf":
        layers.append(StaticContextExit(ch_out, k=7, act=act))
    elif mode == "isocslc":
        layers.append(IsoCSLCBlock(ch_out, k=7, act=act))
    elif mode not in ("none", "false", ""):
        raise ValueError(f"Unsupported exit_mode: {exit_mode}")
    return nn.Sequential(*layers)


class IDReallocResNet18(nn.Module):
    """Unified Scale-Bandwidth Reallocated ResNet-18 Backbone (outputs [P3, P4, P5]).

    When called with `[False, 2, 2, 512, False, "none"]`, reproduces `01_Baseline_R18`
    layer-for-layer (`11.191M / 33.522G`).

    YAML args: [compact_stem, s2_blocks, s3_blocks, s5_ch, poly_p23, exit_mode]
      exit_mode: "none" | "static_rf" | "isocslc" (also accepts bool False/True for back-compat)
    """

    def __init__(
        self,
        compact_stem: bool = True,
        s2_blocks: int = 1,
        s3_blocks: int = 3,
        s5_ch: int = 256,
        poly_p23: bool = True,
        exit_mode: str = "none",
        act: str = "relu",
    ) -> None:
        super().__init__()
        self.s5_ch = int(s5_ch)
        self.out_channels = [128, 256, self.s5_ch]
        self.channel = [128, 256, self.s5_ch]
        if isinstance(exit_mode, bool):
            exit_mode = "static_rf" if exit_mode else "none"

        if compact_stem:
            self.stem = nn.Sequential(
                ConvNormLayer(3, 32, 3, 2, act=act),
                ConvNormLayer(32, 64, 3, 2, act=act),
            )
        else:
            self.stem = nn.Sequential(
                ConvNormLayer(3, 32, 3, 2, act=act),
                ConvNormLayer(32, 32, 3, 1, act=act),
                ConvNormLayer(32, 64, 3, 1, act=act),
                nn.MaxPool2d(3, 2, 1),
            )

        self.stage2 = _make_stage(64, 64, int(s2_blocks), stride=1, act=act, poly_down=False, exit_mode="none")
        self.stage3 = _make_stage(64, 128, int(s3_blocks), stride=2, act=act, poly_down=bool(poly_p23), exit_mode=exit_mode)
        self.stage4 = _make_stage(128, 256, 2, stride=2, act=act, poly_down=False, exit_mode=exit_mode)
        self.stage5 = _make_stage(256, self.s5_ch, 2, stride=2, act=act, poly_down=False, exit_mode="none")

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x = self.stem(x)
        p2 = self.stage2(x)
        p3 = self.stage3(p2)
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)
        return [p3, p4, p5]


def register_id_realloc_r18() -> None:
    """Register IDReallocResNet18 into ultralytics.nn.tasks namespace."""
    import ultralytics.nn.tasks as tasks_mod

    tasks_mod.IDReallocResNet18 = IDReallocResNet18
