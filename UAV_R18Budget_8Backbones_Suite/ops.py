# -*- coding: utf-8 -*-
"""Core Scratch-Convergent Operators for UAV_R18Budget_8Backbones_Suite.

Key Engineering Principles:
  1. ZERO `bn_init=0.2` damping on main residual blocks: Every main trunk Conv+BN uses standard
     `gamma=1.0` + `ReLU` (plus `1/sqrt(M)` analytical variance scaling on multi-branch Rep blocks),
     matching Vanilla RT-DETR-R18's fast Epoch 1-10 scratch convergence!
  2. Phase-Preserving ResNet-D Residual Transitions (`PolyResBasicBlockD`): Every stride-2 downsampler
     wraps `Conv3x3(s=2) -> Conv3x3(s=1)` with a lossless `OrthogonalHaarFold2x2` shortcut,
     preserving all 4 sub-cell phases while keeping an unbroken linear residual highway!
  3. Tensor-Core Aligned (`32/64ch` per group) Algebraic Deployment Folding (`switch_to_deploy()` / `fuse()`):
     - `RootAntiAliasedStem`: 3-conv `320x320` root + dual-branch `(3x3 s=2 + Polyphase 2x2 s=2)` -> single `3x3(s=2)`
     - `FusableDoG5x5`: Mexican-Hat Difference-of-Gaussians (`3x3 + 1x1 + Zero-DC Dilated-3x3`) -> single `5x5`
     - `FusablePinwheel5x5` (AAAI 2025 PConv): 4-blade asymmetric rotational PSF `(1x3/3x1)` + `3x3` core -> single `5x5`
     - `FusablePKI5x5` (CVPR 2024 / ECCV 2026 PKINet): Non-dilated `3x3 + 5x5 + 1x5 + 5x1 + 1x1` -> single `5x5`
     - `OrthonormalWTConvBranch` (Neurocomputing 2026 Anti-DETR / WTConv): Register-fast `PixelUnshuffle` Haar `DWT -> 3x3 -> IDWT`
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def fuse_conv_bn_tensors(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> Tuple[torch.Tensor, torch.Tensor]:
    w = conv.weight
    b = conv.bias if conv.bias is not None else torch.zeros(w.shape[0], device=w.device, dtype=w.dtype)
    std = torch.sqrt(bn.running_var + bn.eps)
    scale = (bn.weight / std).reshape(-1, 1, 1, 1)
    return w * scale, (b - bn.running_mean) * (bn.weight / std) + bn.bias


@torch.no_grad()
def fuse_conv_bn_pair(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    wf, bf = fuse_conv_bn_tensors(conv, bn)
    out = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    ).to(device=wf.device, dtype=wf.dtype)
    out.weight.copy_(wf)
    out.bias.copy_(bf)
    return out.requires_grad_(False)


def make_act(act: Optional[str] = "relu") -> nn.Module:
    if act is None or act == "none":
        return nn.Identity()
    if act == "relu":
        return nn.ReLU(inplace=True)
    if act == "silu":
        return nn.SiLU(inplace=True)
    raise ValueError(f"Unsupported activation: {act}")


class ConvBNReLU(nn.Module):
    """Exact R18-equivalent `ConvNormLayer` (`gamma=1.0`, `ReLU`) with explicit `switch_to_deploy()`."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 3,
        s: int = 1,
        p: Optional[int] = None,
        g: int = 1,
        act: Optional[str] = "relu",
    ) -> None:
        super().__init__()
        if p is None:
            p = (k - 1) // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = make_act(act)
        self.fused = False

    def switch_to_deploy(self) -> None:
        if self.fused:
            return
        with torch.no_grad():
            self.conv = fuse_conv_bn_pair(self.conv, self.bn)
            delattr(self, "bn")
        self.fused = True

    def fuse(self) -> "ConvBNReLU":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused:
            return self.act(self.conv(x))
        return self.act(self.bn(self.conv(x)))


# ---------------------------------------------------------------------------
# 1. ScratchDet Root-ResNet Anti-Aliased Stem & Phase-Preserving ResNet-D Block
# ---------------------------------------------------------------------------
class FusablePolyDown3x3(nn.Module):
    """Anti-aliased full-gradient stride-2 conv (`Conv3x3(s=2,p=1)` + `PixelUnshuffle(2)->Conv1x1`, `1/sqrt(2)` scaled)
    that folds into ONE single `Conv3x3(s=2, p=1, bias=True)` at `model.fuse()`.
    """

    def __init__(self, c1: int, c2: int, act: Optional[str] = "relu") -> None:
        super().__init__()
        self.c1 = int(c1)
        self.c2 = int(c2)
        self.scale = 1.0 / math.sqrt(2.0)
        self.conv3 = nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(c2)
        self.unshuffle = nn.PixelUnshuffle(2)
        self.conv_poly = nn.Conv2d(4 * c1, c2, 1, stride=1, padding=0, bias=False)
        self.bn_poly = nn.BatchNorm2d(c2)
        self.act = make_act(act)
        self.fused = False

    def switch_to_deploy(self) -> None:
        if self.fused:
            return
        with torch.no_grad():
            k3, b3 = fuse_conv_bn_tensors(self.conv3, self.bn3)
            kp, bp = fuse_conv_bn_tensors(self.conv_poly, self.bn_poly)
            k_eq = k3.clone()
            k_eq[:, :, 1:3, 1:3] += kp.reshape(self.c2, self.c1, 2, 2)
            k_eq.mul_(self.scale)
            b_eq = (b3 + bp) * self.scale
            fused = nn.Conv2d(self.c1, self.c2, 3, stride=2, padding=1, bias=True).to(
                device=k_eq.device, dtype=k_eq.dtype
            )
            fused.weight.copy_(k_eq)
            fused.bias.copy_(b_eq)
            self.conv3 = fused.requires_grad_(False)
            for attr in ("bn3", "unshuffle", "conv_poly", "bn_poly"):
                if hasattr(self, attr):
                    delattr(self, attr)
        self.fused = True

    def fuse(self) -> "FusablePolyDown3x3":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused:
            return self.act(self.conv3(x))
        y = (self.bn3(self.conv3(x)) + self.bn_poly(self.conv_poly(self.unshuffle(x)))) * self.scale
        return self.act(y)


class RootAntiAliasedStem(nn.Module):
    """ScratchDet Root-ResNet Stem (`640 -> 320 -> 160`):
    Preserves 3-layer `3x3` early spatial depth with strictly power-of-2 cuDNN Winograd channels (`3->32->32->64`),
    replacing R18's phase-destroying `MaxPool2d` with full-gradient phase-preserving `FusablePolyDown3x3(32, c_out)`.
    """

    def __init__(self, c_out: int = 64) -> None:
        super().__init__()
        self.c1 = ConvBNReLU(3, 32, k=3, s=2, p=1, act="relu")
        self.c2 = ConvBNReLU(32, 32, k=3, s=1, p=1, act="relu")
        self.root_down = FusablePolyDown3x3(32, c_out, act="relu")

    def switch_to_deploy(self) -> None:
        self.c1.switch_to_deploy()
        self.c2.switch_to_deploy()
        self.root_down.switch_to_deploy()

    def fuse(self) -> "RootAntiAliasedStem":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.root_down(self.c2(self.c1(x)))


class OrthogonalHaarFold2x2(nn.Module):
    """Lossless 2x2 Orthonormal Haar DWT + 1x1 projection -> single `Conv2x2(s=2)` at deploy (`gamma=1.0`)."""

    def __init__(self, c1: int, c2: int, act: Optional[str] = None) -> None:
        super().__init__()
        self.c1 = int(c1)
        self.c2 = int(c2)
        h = torch.tensor(
            [
                [[0.5, 0.5], [0.5, 0.5]],
                [[0.5, 0.5], [-0.5, -0.5]],
                [[0.5, -0.5], [0.5, -0.5]],
                [[0.5, -0.5], [-0.5, 0.5]],
            ],
            dtype=torch.float32,
        )
        self.register_buffer("haar_w", h.unsqueeze(0).repeat(self.c1, 1, 1, 1).reshape(4 * self.c1, 1, 2, 2))
        self.mix = nn.Conv2d(4 * self.c1, self.c2, 1, 1, 0, bias=False)
        nn.init.orthogonal_(self.mix.weight)
        self.bn = nn.BatchNorm2d(self.c2)
        self.act = make_act(act)
        self.fused = False
        self.fused_conv: Optional[nn.Conv2d] = None

    def switch_to_deploy(self) -> None:
        if self.fused:
            return
        with torch.no_grad():
            wm, bm = fuse_conv_bn_tensors(self.mix, self.bn)
            wm_4 = wm.reshape(self.c2, self.c1, 4)
            hb = self.haar_w.to(device=wm.device, dtype=wm.dtype).reshape(self.c1, 4, 2, 2)
            weq = torch.einsum("ocf,cfhw->ochw", wm_4, hb).contiguous()
            # Embed 2x2(s=2,p=0) into bottom-right [1:3, 1:3] of 3x3(s=2,p=1) -> 100% pixel-identical & hits cuDNN FP32 fast path!
            w3 = torch.zeros((self.c2, self.c1, 3, 3), device=weq.device, dtype=weq.dtype)
            w3[:, :, 1:3, 1:3] = weq
            conv = nn.Conv2d(self.c1, self.c2, 3, stride=2, padding=1, bias=True).to(
                device=weq.device, dtype=weq.dtype
            )
            conv.weight.copy_(w3)
            conv.bias.copy_(bm)
            self.fused_conv = conv.requires_grad_(False)
            for attr in ("mix", "bn"):
                if hasattr(self, attr):
                    delattr(self, attr)
        self.fused = True

    def fuse(self) -> "OrthogonalHaarFold2x2":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused and self.fused_conv is not None:
            return self.act(self.fused_conv(x))
        u = F.pixel_unshuffle(x, 2)
        b, _, h2, w2 = u.shape
        u4 = u.view(b, self.c1, 4, h2, w2)
        u00, u01, u10, u11 = u4[:, :, 0], u4[:, :, 1], u4[:, :, 2], u4[:, :, 3]
        sub = torch.stack(
            [
                0.5 * (u00 + u01 + u10 + u11),
                0.5 * (u00 + u01 - u10 - u11),
                0.5 * (u00 - u01 + u10 - u11),
                0.5 * (u00 - u01 - u10 + u11),
            ],
            dim=2,
        ).reshape(b, 4 * self.c1, h2, w2)
        return self.act(self.bn(self.mix(sub)))


class PolyResBasicBlockD(nn.Module):
    """Unattenuated (`gamma=1.0`, `ReLU`) Phase-Preserving ResNet-D BasicBlock.
    `branch2a` (`FusablePolyDown3x3`) captures all 4 lossless sub-cell phases while `short` preserves
    R18-D's fast `AvgPool2d(2,2) -> Conv1x1` linear residual highway!
    """

    def __init__(self, c1: int, c2: int, stride: int = 1) -> None:
        super().__init__()
        self.stride = int(stride)
        if self.stride == 2:
            self.branch2a = FusablePolyDown3x3(c1, c2, act="relu")
            self.short: Optional[nn.Module] = nn.Sequential(
                nn.AvgPool2d(2, 2, 0, ceil_mode=True),
                ConvBNReLU(c1, c2, k=1, s=1, p=0, act=None),
            )
        else:
            self.branch2a = ConvBNReLU(c1, c2, k=3, s=1, p=1, act="relu")
            self.short = None if c1 == c2 else ConvBNReLU(c1, c2, k=1, s=1, p=0, act=None)
        self.branch2b = ConvBNReLU(c2, c2, k=3, s=1, p=1, act=None)
        self.act = nn.ReLU(inplace=True)

    def switch_to_deploy(self) -> None:
        self.branch2a.switch_to_deploy()
        self.branch2b.switch_to_deploy()
        if self.short is not None:
            for m in self.short.modules():
                if m is not self.short and hasattr(m, "switch_to_deploy"):
                    m.switch_to_deploy()

    def fuse(self) -> "PolyResBasicBlockD":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.branch2b(self.branch2a(x))
        sc = x if self.short is None else self.short(x)
        return self.act(out + sc)


def make_poly_stage(c1: int, c2: int, depth: int, stride: int) -> nn.Sequential:
    blocks = [PolyResBasicBlockD(c1, c2, stride=stride)]
    for _ in range(depth - 1):
        blocks.append(PolyResBasicBlockD(c2, c2, stride=1))
    return nn.Sequential(*blocks)


# ---------------------------------------------------------------------------
# 2. Fusable Mexican-Hat DoG 5x5 & 2D Isotropic Strip Clutter Canceller (Scheme 02)
# ---------------------------------------------------------------------------
class FusableDoG5x5(nn.Module):
    """Tensor-Core aligned (`64ch/group`) Mexican-Hat Difference-of-Gaussians Conv (`1/sqrt(3)` variance-scaled):
    `Near 3x3 + Center 1x1 + Zero-Mean Dilated-3x3(d=2)` -> folds into ONE `5x5` Conv2d at `fuse()`.
    """

    def __init__(self, ch: int, groups: int = 2, act: Optional[str] = "relu") -> None:
        super().__init__()
        self.ch = int(ch)
        self.g = math.gcd(ch, groups)
        self.scale = 1.0 / math.sqrt(3.0)
        self.conv_near = nn.Conv2d(ch, ch, 3, 1, 1, groups=self.g, bias=False)
        self.bn_near = nn.BatchNorm2d(ch)
        self.conv_center = nn.Conv2d(ch, ch, 1, 1, 0, groups=self.g, bias=False)
        self.bn_center = nn.BatchNorm2d(ch)
        self.conv_surr = nn.Conv2d(ch, ch, 3, 1, 2, dilation=2, groups=self.g, bias=False)
        nn.init.normal_(self.conv_surr.weight, std=0.02)
        self.bn_surr = nn.BatchNorm2d(ch)
        self.act = make_act(act)
        self.fused = False
        self.rbr_5x5: Optional[nn.Conv2d] = None

    @staticmethod
    def _zero_mean_surround(w: torch.Tensor) -> torch.Tensor:
        c = torch.zeros_like(w)
        c[:, :, 1:2, 1:2] = w.sum(dim=(2, 3), keepdim=True)
        return w - c

    def switch_to_deploy(self) -> None:
        if self.fused:
            return
        with torch.no_grad():
            kn, bn = fuse_conv_bn_tensors(self.conv_near, self.bn_near)
            kc, bc = fuse_conv_bn_tensors(self.conv_center, self.bn_center)
            ws = self._zero_mean_surround(self.conv_surr.weight)
            stds = torch.sqrt(self.bn_surr.running_var + self.bn_surr.eps)
            ks = ws * (self.bn_surr.weight / stds).reshape(-1, 1, 1, 1)
            bs = self.bn_surr.bias - self.bn_surr.running_mean * self.bn_surr.weight / stds

            in_pg = self.ch // self.g
            k5 = torch.zeros((self.ch, in_pg, 5, 5), device=kn.device, dtype=kn.dtype)
            k5[:, :, 1:4, 1:4] += kn
            k5[:, :, 2:3, 2:3] += kc
            k5[:, :, 0::2, 0::2] += ks
            k5.mul_(self.scale)
            b5 = (bn + bc + bs) * self.scale

            conv = nn.Conv2d(self.ch, self.ch, 5, 1, 2, groups=self.g, bias=True).to(
                device=k5.device, dtype=k5.dtype
            )
            conv.weight.copy_(k5)
            conv.bias.copy_(b5)
            self.rbr_5x5 = conv.requires_grad_(False)
            for attr in ("conv_near", "bn_near", "conv_center", "bn_center", "conv_surr", "bn_surr"):
                if hasattr(self, attr):
                    delattr(self, attr)
        self.fused = True

    def fuse(self) -> "FusableDoG5x5":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused and self.rbr_5x5 is not None:
            return self.act(self.rbr_5x5(x))
        ws = self._zero_mean_surround(self.conv_surr.weight)
        y = (
            self.bn_near(self.conv_near(x))
            + self.bn_center(self.conv_center(x))
            + self.bn_surr(F.conv2d(x, ws, bias=None, stride=1, padding=2, dilation=2, groups=self.g))
        ) * self.scale
        return self.act(y)


class DoGBasicBlockD(nn.Module):
    def __init__(self, ch: int, groups: int = 2) -> None:
        super().__init__()
        self.dog = FusableDoG5x5(ch, groups=groups, act="relu")
        self.conv2 = ConvBNReLU(ch, ch, k=3, s=1, p=1, act=None)
        self.act = nn.ReLU(inplace=True)

    def switch_to_deploy(self) -> None:
        self.dog.switch_to_deploy()
        self.conv2.switch_to_deploy()

    def fuse(self) -> "DoGBasicBlockD":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.dog(x)))


class IsoStripClutterBlock(nn.Module):
    """2D Isotropic Strip Clutter Canceller (`min(|dH|, |dV|)`) on `P3`: suppresses 0D sky & 1D wires/horizons."""

    def __init__(self, ch: int, k: int = 7) -> None:
        super().__init__()
        self.k = int(k)
        self.pad = self.k // 2
        self.proj = ConvBNReLU(ch * 2, ch, k=1, s=1, p=0, act=None)
        nn.init.zeros_(self.proj.bn.weight)
        self.act = nn.ReLU(inplace=True)

    def switch_to_deploy(self) -> None:
        self.proj.switch_to_deploy()

    def fuse(self) -> "IsoStripClutterBlock":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dh = x - F.avg_pool2d(x, (1, self.k), stride=1, padding=(0, self.pad))
        dv = x - F.avg_pool2d(x, (self.k, 1), stride=1, padding=(self.pad, 0))
        iso = torch.minimum(dh.abs(), dv.abs())
        cs = 0.5 * (dh + dv)
        return self.act(x + self.proj(torch.cat([cs, iso], dim=1)))


# ---------------------------------------------------------------------------
# 3. AAAI 2025 Pinwheel-Shaped PSF Conv -> Tensor-Core 5x5 (Scheme 03)
# ---------------------------------------------------------------------------
class FusablePinwheel5x5(nn.Module):
    """4-Blade Pinwheel-Shaped PSF Conv (`1/sqrt(5)` variance-scaled, `64ch/group` Tensor-Core aligned)
    -> folds with `< 1e-6` precision into ONE `5x5` Conv2d at `model.fuse()`.
    """

    def __init__(self, ch: int, groups: int = 2, act: Optional[str] = "relu") -> None:
        super().__init__()
        self.ch = int(ch)
        self.g = math.gcd(ch, groups)
        self.scale = 1.0 / math.sqrt(5.0)
        self.core3 = nn.Conv2d(ch, ch, 3, 1, 1, groups=self.g, bias=False)
        self.bn_core = nn.BatchNorm2d(ch)

        self.b_ne = nn.Conv2d(ch, ch, (1, 3), 1, 0, groups=self.g, bias=False)
        self.bn_ne = nn.BatchNorm2d(ch)
        self.b_es = nn.Conv2d(ch, ch, (3, 1), 1, 0, groups=self.g, bias=False)
        self.bn_es = nn.BatchNorm2d(ch)
        self.b_sw = nn.Conv2d(ch, ch, (1, 3), 1, 0, groups=self.g, bias=False)
        self.bn_sw = nn.BatchNorm2d(ch)
        self.b_wn = nn.Conv2d(ch, ch, (3, 1), 1, 0, groups=self.g, bias=False)
        self.bn_wn = nn.BatchNorm2d(ch)

        self.act = make_act(act)
        self.fused = False
        self.rbr_5x5: Optional[nn.Conv2d] = None

    def switch_to_deploy(self) -> None:
        if self.fused:
            return
        with torch.no_grad():
            kc, bc = fuse_conv_bn_tensors(self.core3, self.bn_core)
            k1, b1 = fuse_conv_bn_tensors(self.b_ne, self.bn_ne)
            k2, b2 = fuse_conv_bn_tensors(self.b_es, self.bn_es)
            k3, b3 = fuse_conv_bn_tensors(self.b_sw, self.bn_sw)
            k4, b4 = fuse_conv_bn_tensors(self.b_wn, self.bn_wn)

            in_pg = self.ch // self.g
            k5 = torch.zeros((self.ch, in_pg, 5, 5), device=kc.device, dtype=kc.dtype)
            k5[:, :, 1:4, 1:4] += kc
            k5[:, :, 1:2, 2:5] += k1
            k5[:, :, 2:5, 3:4] += k2
            k5[:, :, 3:4, 0:3] += k3
            k5[:, :, 0:3, 1:2] += k4
            k5.mul_(self.scale)
            b5 = (bc + b1 + b2 + b3 + b4) * self.scale

            conv = nn.Conv2d(self.ch, self.ch, 5, 1, 2, groups=self.g, bias=True).to(
                device=k5.device, dtype=k5.dtype
            )
            conv.weight.copy_(k5)
            conv.bias.copy_(b5)
            self.rbr_5x5 = conv.requires_grad_(False)
            for attr in ("core3", "bn_core", "b_ne", "bn_ne", "b_es", "bn_es", "b_sw", "bn_sw", "b_wn", "bn_wn"):
                if hasattr(self, attr):
                    delattr(self, attr)
        self.fused = True

    def fuse(self) -> "FusablePinwheel5x5":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused and self.rbr_5x5 is not None:
            return self.act(self.rbr_5x5(x))
        y = (
            self.bn_core(self.core3(x))
            + self.bn_ne(self.b_ne(F.pad(x, (0, 2, 1, 0))[:, :, :-1, :]))
            + self.bn_es(self.b_es(F.pad(x, (0, 1, 0, 2))[:, :, :, 1:]))
            + self.bn_sw(self.b_sw(F.pad(x, (2, 0, 0, 1))[:, :, 1:, :]))
            + self.bn_wn(self.b_wn(F.pad(x, (1, 0, 2, 0))[:, :, :, :-1]))
        ) * self.scale
        return self.act(y)


class PinwheelBasicBlockD(nn.Module):
    def __init__(self, ch: int, groups: int = 2) -> None:
        super().__init__()
        self.pw = FusablePinwheel5x5(ch, groups=groups, act="relu")
        self.conv2 = ConvBNReLU(ch, ch, k=3, s=1, p=1, act=None)
        self.act = nn.ReLU(inplace=True)

    def switch_to_deploy(self) -> None:
        self.pw.switch_to_deploy()
        self.conv2.switch_to_deploy()

    def fuse(self) -> "PinwheelBasicBlockD":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.pw(x)))


# ---------------------------------------------------------------------------
# 4. Register-Fast Orthonormal WTConv Branch (Anti-DETR Neurocomputing 2026)
# ---------------------------------------------------------------------------
class OrthonormalWTConvBranch(nn.Module):
    """Register-fast Orthonormal 2x2 Haar Wavelet Transform Convolution (`DWT -> 3x3 Conv -> IDWT`).
    Uses analytical `PixelUnshuffle(2) / PixelShuffle(2)` 4-tap Haar butterflies (`0.00 ms` `conv_transpose2d`!)
    with Tensor-Core aligned `32ch` per group across `[LL, LH, HL, HH]` subbands!
    """

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.ch = int(ch)
        g = max(4, (4 * ch) // 32)
        self.wt_conv = ConvBNReLU(4 * ch, 4 * ch, k=3, s=1, p=1, g=g, act=None)

    def switch_to_deploy(self) -> None:
        self.wt_conv.switch_to_deploy()

    def fuse(self) -> "OrthonormalWTConvBranch":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        h2, w2 = h // 2, w // 2
        # Channel layout after PixelUnshuffle(2) is (B, C, 4, H/2, W/2) -> transpose to (B, 4, C, H/2, W/2) so g=4 groups by subband!
        u = F.pixel_unshuffle(x, 2).view(b, c, 4, h2, w2)
        u00, u01, u10, u11 = u[:, :, 0], u[:, :, 1], u[:, :, 2], u[:, :, 3]
        ll = 0.5 * (u00 + u01 + u10 + u11)
        lh = 0.5 * (u00 + u01 - u10 - u11)
        hl = 0.5 * (u00 - u01 + u10 - u11)
        hh = 0.5 * (u00 - u01 - u10 + u11)
        sub = torch.cat([ll, lh, hl, hh], dim=1)  # [B, 4*C, H/2, W/2], 4 contiguous C-channel subband blocks!
        y = self.wt_conv(sub)
        yll, ylh, yhl, yhh = y.chunk(4, dim=1)
        # Exact orthonormal inverse 2x2 Haar synthesis (condition number = 1)
        r00 = 0.5 * (yll + ylh + yhl + yhh)
        r01 = 0.5 * (yll + ylh - yhl - yhh)
        r10 = 0.5 * (yll - ylh + yhl - yhh)
        r11 = 0.5 * (yll - ylh - yhl + yhh)
        rec = torch.stack([r00, r01, r10, r11], dim=2).reshape(b, 4 * c, h2, w2)
        return F.pixel_shuffle(rec, 2)


class WTConvBasicBlockD(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.scale = 1.0 / math.sqrt(2.0)
        self.c1 = ConvBNReLU(ch, ch, k=3, s=1, p=1, act="relu")
        self.c2 = ConvBNReLU(ch, ch, k=3, s=1, p=1, act=None)
        self.wt = OrthonormalWTConvBranch(ch)
        self.act = nn.ReLU(inplace=True)

    def switch_to_deploy(self) -> None:
        self.c1.switch_to_deploy()
        self.c2.switch_to_deploy()
        self.wt.switch_to_deploy()

    def fuse(self) -> "WTConvBasicBlockD":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + (self.c2(self.c1(x)) + self.wt(x)) * self.scale)


# ---------------------------------------------------------------------------
# 5. CVPR 2024 / ECCV 2026 PKINet Non-Dilated HKR 5x5 + CAA Context (Scheme 05)
# ---------------------------------------------------------------------------
class FusablePKI5x5(nn.Module):
    """Non-dilated Heterogeneous Kernel Reparameterization (`3x3 + 5x5 + 1x5 + 5x1 + 1x1`, `64ch/group`
    Tensor-Core aligned, `1/sqrt(5)` variance-scaled) -> folds into ONE `5x5` Conv2d at `fuse()`!
    """

    def __init__(self, ch: int, groups: int = 2, act: Optional[str] = "relu") -> None:
        super().__init__()
        self.ch = int(ch)
        self.g = math.gcd(ch, groups)
        self.scale = 1.0 / math.sqrt(5.0)
        self.c3 = nn.Conv2d(ch, ch, 3, 1, 1, groups=self.g, bias=False)
        self.b3 = nn.BatchNorm2d(ch)
        self.c5 = nn.Conv2d(ch, ch, 5, 1, 2, groups=self.g, bias=False)
        self.b5 = nn.BatchNorm2d(ch)
        self.c1x5 = nn.Conv2d(ch, ch, (1, 5), 1, (0, 2), groups=self.g, bias=False)
        self.b1x5 = nn.BatchNorm2d(ch)
        self.c5x1 = nn.Conv2d(ch, ch, (5, 1), 1, (2, 0), groups=self.g, bias=False)
        self.b5x1 = nn.BatchNorm2d(ch)
        self.c1 = nn.Conv2d(ch, ch, 1, 1, 0, groups=self.g, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.act = make_act(act)
        self.fused = False
        self.rbr_5x5: Optional[nn.Conv2d] = None

    def switch_to_deploy(self) -> None:
        if self.fused:
            return
        with torch.no_grad():
            k3, b3 = fuse_conv_bn_tensors(self.c3, self.b3)
            k5, b5 = fuse_conv_bn_tensors(self.c5, self.b5)
            k15, b15 = fuse_conv_bn_tensors(self.c1x5, self.b1x5)
            k51, b51 = fuse_conv_bn_tensors(self.c5x1, self.b5x1)
            k1, b1 = fuse_conv_bn_tensors(self.c1, self.b1)

            k_eq = k5.clone()
            k_eq[:, :, 1:4, 1:4] += k3
            k_eq[:, :, 2:3, 0:5] += k15
            k_eq[:, :, 0:5, 2:3] += k51
            k_eq[:, :, 2:3, 2:3] += k1
            k_eq.mul_(self.scale)
            bsum = (b3 + b5 + b15 + b51 + b1) * self.scale

            conv = nn.Conv2d(self.ch, self.ch, 5, 1, 2, groups=self.g, bias=True).to(
                device=k_eq.device, dtype=k_eq.dtype
            )
            conv.weight.copy_(k_eq)
            conv.bias.copy_(bsum)
            self.rbr_5x5 = conv.requires_grad_(False)
            for attr in ("c3", "b3", "c5", "b5", "c1x5", "b1x5", "c5x1", "b5x1", "c1", "b1"):
                if hasattr(self, attr):
                    delattr(self, attr)
        self.fused = True

    def fuse(self) -> "FusablePKI5x5":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused and self.rbr_5x5 is not None:
            return self.act(self.rbr_5x5(x))
        y = (
            self.b3(self.c3(x))
            + self.b5(self.c5(x))
            + self.b1x5(self.c1x5(x))
            + self.b5x1(self.c5x1(x))
            + self.b1(self.c1(x))
        ) * self.scale
        return self.act(y)


class PKIBasicBlockD(nn.Module):
    def __init__(self, ch: int, groups: int = 2) -> None:
        super().__init__()
        self.pki = FusablePKI5x5(ch, groups=groups, act="relu")
        self.conv2 = ConvBNReLU(ch, ch, k=3, s=1, p=1, act=None)
        self.act = nn.ReLU(inplace=True)

    def switch_to_deploy(self) -> None:
        self.pki.switch_to_deploy()
        self.conv2.switch_to_deploy()

    def fuse(self) -> "PKIBasicBlockD":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.pki(x)))


class ContextAnchorAttention(nn.Module):
    """PKINet Context Anchor Attention (`CAA`): `11x11` long-range strip context with crisp identity preservation."""

    def __init__(self, ch: int, k_strip: int = 11) -> None:
        super().__init__()
        pad = k_strip // 2
        self.pool = nn.AvgPool2d(7, stride=1, padding=3)
        self.cv1 = ConvBNReLU(ch, ch // 2, k=1, s=1, p=0, act="relu")
        mid = ch // 2
        self.h_strip = nn.Conv2d(mid, mid, (1, k_strip), 1, (0, pad), groups=mid, bias=False)
        self.bn_h = nn.BatchNorm2d(mid)
        self.v_strip = nn.Conv2d(mid, mid, (k_strip, 1), 1, (pad, 0), groups=mid, bias=False)
        self.bn_v = nn.BatchNorm2d(mid)
        self.cv2 = ConvBNReLU(mid, ch, k=1, s=1, p=0, act=None)
        nn.init.zeros_(self.cv2.bn.weight)
        self.fused = False

    def switch_to_deploy(self) -> None:
        if self.fused:
            return
        self.cv1.switch_to_deploy()
        self.h_strip = fuse_conv_bn_pair(self.h_strip, self.bn_h)
        delattr(self, "bn_h")
        self.v_strip = fuse_conv_bn_pair(self.v_strip, self.bn_v)
        delattr(self, "bn_v")
        self.cv2.switch_to_deploy()
        self.fused = True

    def fuse(self) -> "ContextAnchorAttention":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.cv1(self.pool(x))
        if self.fused:
            a = self.v_strip(self.h_strip(a))
        else:
            a = self.bn_v(self.v_strip(self.bn_h(self.h_strip(a))))
        attn = torch.sigmoid(self.cv2(a))
        return x * (0.5 + attn)


# ---------------------------------------------------------------------------
# Shared Unattenuated Sub-Pixel P2 -> P3 Detail Fold & Centroid Offset Encoder
# ---------------------------------------------------------------------------
class UnattenuatedHaarP2Bridge(nn.Module):
    """Fast, zero-choke Semantic-Guided `P2 (160x160) -> P3 (80x80)` Orthonormal Haar Detail Fold."""

    def __init__(self, c_p2: int, c_p3: int, c_p4: int) -> None:
        super().__init__()
        self.sem_p3 = ConvBNReLU(c_p3, 32, k=1, s=1, p=0, act="relu")
        self.sem_p4 = ConvBNReLU(c_p4, 32, k=1, s=1, p=0, act="relu")
        self.gate_head = nn.Conv2d(32, 1, 3, 1, 1, bias=True)
        nn.init.constant_(self.gate_head.bias, 1.0)
        self.fold = OrthogonalHaarFold2x2(c_p2, c_p3, act="relu")
        self.post = ConvBNReLU(c_p3, c_p3, k=1, s=1, p=0, act=None)
        self.act = nn.ReLU(inplace=True)

    def switch_to_deploy(self) -> None:
        self.sem_p3.switch_to_deploy()
        self.sem_p4.switch_to_deploy()
        self.fold.switch_to_deploy()
        self.post.switch_to_deploy()

    def fuse(self) -> "UnattenuatedHaarP2Bridge":
        self.switch_to_deploy()
        return self

    def forward(self, p2: torch.Tensor, p3: torch.Tensor, p4: torch.Tensor) -> torch.Tensor:
        sem = self.sem_p3(p3) + F.interpolate(self.sem_p4(p4), size=p3.shape[-2:], mode="nearest")
        mask = torch.sigmoid(F.interpolate(self.gate_head(sem), size=p2.shape[-2:], mode="nearest"))
        folded = self.post(self.fold(p2 * (0.5 + mask)))
        return self.act(p3 + folded)


class SubPixelCentroidBridge(nn.Module):
    """Explicit Sub-Cell Center-of-Mass `(dx, dy)` & Spatial Concentration Encoder (`160x160 -> 80x80`)."""

    def __init__(self, c_p2: int, c_p3: int) -> None:
        super().__init__()
        self.unshuffle = nn.PixelUnshuffle(2)
        self.proj = ConvBNReLU(c_p2 * 7, c_p3, k=1, s=1, p=0, act="relu")
        self.post = ConvBNReLU(c_p3, c_p3, k=3, s=1, p=1, act=None)
        self.act = nn.ReLU(inplace=True)

    def switch_to_deploy(self) -> None:
        self.proj.switch_to_deploy()
        self.post.switch_to_deploy()

    def fuse(self) -> "SubPixelCentroidBridge":
        self.switch_to_deploy()
        return self

    def forward(self, p2: torch.Tensor, p3: torch.Tensor) -> torch.Tensor:
        b, c, h, w = p2.shape
        u = self.unshuffle(p2).view(b, c, 4, h // 2, w // 2)
        u00, u01, u10, u11 = u[:, :, 0], u[:, :, 1], u[:, :, 2], u[:, :, 3]
        e00 = F.relu(u00)
        e01 = F.relu(u01)
        e10 = F.relu(u10)
        e11 = F.relu(u11)
        etot = e00 + e01 + e10 + e11 + 5e-2
        dx = ((e01 + e11) - (e00 + e10)) / etot
        dy = ((e10 + e11) - (e00 + e01)) / etot
        peak = torch.maximum(torch.maximum(e00, e01), torch.maximum(e10, e11))
        compact = peak / etot
        cat = torch.cat([u00, u01, u10, u11, dx, dy, compact], dim=1)
        return self.act(p3 + self.post(self.proj(cat)))
