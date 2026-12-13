# -*- coding: utf-8 -*-
"""First-principles scratch-native building blocks for UAV_Scratch8_Suite.

Strict Guarantees:
  1. 100% Zero Pretraining: No checkpoint loading functions or external pretrained imports exist here.
  2. Scratch Optimization Stability: Variance-controlled residual scaling (`res_scale=0.2`), orthogonal
     isometric projection initialization, and full-pixel anti-aliased gradient downsampling (`PolyRepDown3x3`).
  3. Algebraic Deploy Folding (`switch_to_deploy()` / `fuse()`): Multi-branch training operators fold with
     machine precision (`< 1e-5`) into single dense Tensor-Core convolutions at inference.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Exact Conv + BN Algebraic Folding Helpers
# ---------------------------------------------------------------------------
def fuse_conv_bn_tensors(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> Tuple[torch.Tensor, torch.Tensor]:
    w = conv.weight
    b = conv.bias if conv.bias is not None else torch.zeros(w.shape[0], device=w.device, dtype=w.dtype)
    std = torch.sqrt(bn.running_var + bn.eps)
    scale = (bn.weight / std).reshape(-1, 1, 1, 1)
    return w * scale, (b - bn.running_mean) * (bn.weight / std) + bn.bias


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


def make_act(act: Optional[str]) -> nn.Module:
    if act is None or act == "none":
        return nn.Identity()
    if act == "relu":
        return nn.ReLU(inplace=True)
    if act == "silu":
        return nn.SiLU(inplace=True)
    raise ValueError(f"Unsupported activation: {act}")


class FusableConvBNAct(nn.Module):
    """Dense Conv + BN + Act with optional orthogonal init & residual BN gamma scaling."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 3,
        s: int = 1,
        p: Optional[int] = None,
        g: int = 1,
        act: Optional[str] = "silu",
        bn_init: float = 1.0,
        ortho_init: bool = False,
    ) -> None:
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        if ortho_init:
            nn.init.orthogonal_(self.conv.weight)
        self.bn = nn.BatchNorm2d(c2)
        if bn_init != 1.0:
            nn.init.constant_(self.bn.weight, bn_init)
        self.act = make_act(act)
        self.fused = False

    def switch_to_deploy(self) -> None:
        if self.fused:
            return
        with torch.no_grad():
            self.conv = fuse_conv_bn_pair(self.conv, self.bn)
            delattr(self, "bn")
        self.fused = True

    def fuse(self) -> "FusableConvBNAct":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused:
            return self.act(self.conv(x))
        return self.act(self.bn(self.conv(x)))


# ---------------------------------------------------------------------------
# 1. PolyRepDown3x3: Anti-Aliased Full-Gradient Downsampler -> Single 3x3(s=2)
# ---------------------------------------------------------------------------
class PolyRepDown3x3(nn.Module):
    """Replaces shift-variant gradient-killing MaxPool2d / naive strided conv.

    Training:
      - Branch A: Dense `Conv3x3(c1, c2, stride=2, padding=1) + BN`
      - Branch B: Lossless `PixelUnshuffle(2) [4*c1 @ H/2,W/2] -> Conv1x1(4*c1, c2) + BN`
        (Every single input pixel in every 2x2 cell receives direct non-zero gradients from Step 1!)
    Deploy (`switch_to_deploy`):
      - `PixelUnshuffle(2) + Conv1x1` maps onto the bottom-right `2x2` sub-kernel `K[:, :, 1:3, 1:3]`
        of `Conv3x3(stride=2, padding=1)` with machine precision (`< 1e-6`), folding into ONE dense
        `Conv3x3(c1, c2, stride=2, padding=1, bias=True)`!
    """

    def __init__(self, c1: int, c2: int, act: Optional[str] = "silu") -> None:
        super().__init__()
        self.c1 = int(c1)
        self.c2 = int(c2)
        self.conv3 = nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(c2)
        self.unshuffle = nn.PixelUnshuffle(2)
        self.conv_poly = nn.Conv2d(4 * c1, c2, 1, stride=1, padding=0, bias=False)
        nn.init.orthogonal_(self.conv_poly.weight)
        self.bn_poly = nn.BatchNorm2d(c2)
        self.act = make_act(act)
        self.fused = False

    def switch_to_deploy(self) -> None:
        if self.fused:
            return
        with torch.no_grad():
            k3, b3 = fuse_conv_bn_tensors(self.conv3, self.bn3)  # [c2, c1, 3, 3]
            kp, bp = fuse_conv_bn_tensors(self.conv_poly, self.bn_poly)  # [c2, 4*c1, 1, 1]
            # PixelUnshuffle(2) channel layout for input c is [c_00, c_01, c_10, c_11]
            # Wait: PyTorch PixelUnshuffle(r) orders channels as (C, r, r) -> c*4 + dy*2 + dx!
            kp_2x2 = kp.reshape(self.c2, self.c1, 2, 2)
            k_eq = k3.clone()
            k_eq[:, :, 1:3, 1:3] += kp_2x2
            b_eq = b3 + bp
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

    def fuse(self) -> "PolyRepDown3x3":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused:
            return self.act(self.conv3(x))
        y = self.bn3(self.conv3(x)) + self.bn_poly(self.conv_poly(self.unshuffle(x)))
        return self.act(y)


# ---------------------------------------------------------------------------
# 2. OrthogonalHaarFold2x2: Energy-Preserving Haar DWT + 1x1 -> Single Conv2x2(s=2)
# ---------------------------------------------------------------------------
class OrthogonalHaarFold2x2(nn.Module):
    """Condition-number-1 orthonormal 2x2 Haar DWT + 1x1 projection -> single `Conv2x2(s=2)` at deploy."""

    def __init__(self, c1: int, c2: int, act: Optional[str] = "silu", bn_init: float = 1.0) -> None:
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
        haar_w = h.unsqueeze(0).repeat(self.c1, 1, 1, 1).reshape(4 * self.c1, 1, 2, 2)
        self.register_buffer("haar_w", haar_w)
        self.mix = nn.Conv2d(4 * self.c1, self.c2, 1, 1, 0, bias=False)
        nn.init.orthogonal_(self.mix.weight)
        self.bn = nn.BatchNorm2d(self.c2)
        if bn_init != 1.0:
            nn.init.constant_(self.bn.weight, bn_init)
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
            conv = nn.Conv2d(self.c1, self.c2, 2, stride=2, padding=0, bias=True).to(
                device=weq.device, dtype=weq.dtype
            )
            conv.weight.copy_(weq)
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
        w = self.haar_w.to(device=x.device, dtype=x.dtype)
        sub = F.conv2d(x, w, bias=None, stride=2, padding=0, groups=self.c1)
        return self.act(self.bn(self.mix(sub)))


# ---------------------------------------------------------------------------
# 3. ScratchRepConv3x3 & ScratchRepBlock (Near-Identity Warm-Start RepBlock)
# ---------------------------------------------------------------------------
class ScratchRepConv3x3(nn.Module):
    """3-branch (`3x3 + 1x1 + Identity BN`, plus optional zero-DC Central-Difference `CDC`) -> single 3x3 Conv."""

    def __init__(self, ch: int, use_cdc: bool = False, act: Optional[str] = "silu") -> None:
        super().__init__()
        self.ch = int(ch)
        self.use_cdc = bool(use_cdc)
        self.conv3 = nn.Conv2d(ch, ch, 3, 1, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(ch)
        self.conv1 = nn.Conv2d(ch, ch, 1, 1, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.bn_id = nn.BatchNorm2d(ch)
        if self.use_cdc:
            self.conv_cdc = nn.Conv2d(ch, ch, 3, 1, 1, bias=False)
            nn.init.normal_(self.conv_cdc.weight, std=0.02)
            self.bn_cdc = nn.BatchNorm2d(ch)
        self.act = make_act(act)
        self.fused = False

    @staticmethod
    def _zero_dc_kernel(w: torch.Tensor) -> torch.Tensor:
        center = torch.zeros_like(w)
        center[:, :, 1:2, 1:2] = w.sum(dim=(2, 3), keepdim=True)
        return w - center

    def switch_to_deploy(self) -> None:
        if self.fused:
            return
        with torch.no_grad():
            k3, b3 = fuse_conv_bn_tensors(self.conv3, self.bn3)
            k1, b1 = fuse_conv_bn_tensors(self.conv1, self.bn1)
            keq = k3 + F.pad(k1, [1, 1, 1, 1])
            beq = b3 + b1

            kid = torch.zeros_like(keq)
            idx = torch.arange(self.ch, device=keq.device)
            kid[idx, idx, 1, 1] = 1.0
            std_id = torch.sqrt(self.bn_id.running_var + self.bn_id.eps)
            keq = keq + kid * (self.bn_id.weight / std_id).reshape(-1, 1, 1, 1)
            beq = beq + (self.bn_id.bias - self.bn_id.running_mean * self.bn_id.weight / std_id)

            if self.use_cdc:
                w_cdc = self._zero_dc_kernel(self.conv_cdc.weight)
                std_c = torch.sqrt(self.bn_cdc.running_var + self.bn_cdc.eps)
                keq = keq + w_cdc * (self.bn_cdc.weight / std_c).reshape(-1, 1, 1, 1)
                beq = beq + (self.bn_cdc.bias - self.bn_cdc.running_mean * self.bn_cdc.weight / std_c)

            fused = nn.Conv2d(self.ch, self.ch, 3, 1, 1, bias=True).to(device=keq.device, dtype=keq.dtype)
            fused.weight.copy_(keq)
            fused.bias.copy_(beq)
            self.conv3 = fused.requires_grad_(False)
            for attr in ("bn3", "conv1", "bn1", "bn_id", "conv_cdc", "bn_cdc"):
                if hasattr(self, attr):
                    delattr(self, attr)
        self.fused = True

    def fuse(self) -> "ScratchRepConv3x3":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused:
            return self.act(self.conv3(x))
        out = self.bn3(self.conv3(x)) + self.bn1(self.conv1(x)) + self.bn_id(x)
        if self.use_cdc:
            w_cdc = self._zero_dc_kernel(self.conv_cdc.weight)
            out = out + self.bn_cdc(F.conv2d(x, w_cdc, bias=None, stride=1, padding=1))
        return self.act(out)


class ScratchRepBlock(nn.Module):
    """Scratch-optimized dense residual block:
    Rep3x3 -> FusableConv3x3(bn_init=0.2) + identity skip -> Act.
    `bn_init=0.2` prevents variance explosion across deep stacks at Epoch 0 while keeping strong Step-1 gradients.
    """

    def __init__(self, ch: int, use_cdc: bool = False, act: str = "silu", res_bn_init: float = 0.2) -> None:
        super().__init__()
        self.rep1 = ScratchRepConv3x3(ch, use_cdc=use_cdc, act=act)
        self.conv2 = FusableConvBNAct(ch, ch, k=3, s=1, p=1, act=None, bn_init=res_bn_init)
        self.act = make_act(act)

    def switch_to_deploy(self) -> None:
        self.rep1.switch_to_deploy()
        self.conv2.switch_to_deploy()

    def fuse(self) -> "ScratchRepBlock":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.rep1(x)))


# ---------------------------------------------------------------------------
# 4. Physics-Informed Fusable DoG 5x5 Conv & Block (Scheme 2: DoG-CSCNet)
# ---------------------------------------------------------------------------
class FusableZeroMeanDoG5x5(nn.Module):
    """Physics-informed Center-Surround Difference-of-Gaussians kernel (`groups=g`, 32ch/group tile aligned):
      - Center `1x1` excitation + Near `3x3` shape + Zero-DC Mexican-Hat Dilated `3x3 (d=2)` surround
      - Folds 100% algebraically into ONE `5x5` Conv2d(groups=g, bias=True) at `model.fuse()`!
    """

    def __init__(self, ch: int, groups: int = 4, act: Optional[str] = "silu") -> None:
        super().__init__()
        self.ch = int(ch)
        self.g = math.gcd(ch, groups)
        self.conv_near = nn.Conv2d(ch, ch, 3, 1, 1, groups=self.g, bias=False)
        self.bn_near = nn.BatchNorm2d(ch)
        self.conv_center = nn.Conv2d(ch, ch, 1, 1, 0, groups=self.g, bias=False)
        self.bn_center = nn.BatchNorm2d(ch)
        # Zero-mean dilated surround (d=2 -> 5x5 outer ring minus center sum = Mexican-hat bandpass!)
        self.conv_surr = nn.Conv2d(ch, ch, 3, 1, 2, dilation=2, groups=self.g, bias=False)
        nn.init.normal_(self.conv_surr.weight, std=0.02)
        self.bn_surr = nn.BatchNorm2d(ch)
        self.act = make_act(act)
        self.fused = False
        self.rbr_5x5: Optional[nn.Conv2d] = None

    @staticmethod
    def _zero_mean_surround(w: torch.Tensor) -> torch.Tensor:
        center = torch.zeros_like(w)
        center[:, :, 1:2, 1:2] = w.sum(dim=(2, 3), keepdim=True)
        return w - center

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
            b5 = bn + bc + bs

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

    def fuse(self) -> "FusableZeroMeanDoG5x5":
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
        )
        return self.act(y)


class FusableDoGBlock(nn.Module):
    """Grouped 5x5 DoG spatial bandpass + Full-Channel Dense 3x3 mixing + residual skip."""

    def __init__(self, ch: int, groups: int = 4) -> None:
        super().__init__()
        self.dog = FusableZeroMeanDoG5x5(ch, groups=groups, act="silu")
        self.mix = FusableConvBNAct(ch, ch, k=3, s=1, p=1, act=None, bn_init=0.2)
        self.act = nn.SiLU(inplace=True)

    def switch_to_deploy(self) -> None:
        self.dog.switch_to_deploy()
        self.mix.switch_to_deploy()

    def fuse(self) -> "FusableDoGBlock":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.mix(self.dog(x)))


class IsotropicStripClutterCanceller(nn.Module):
    """Cancels 0D flat sky and 1D linear edges (wires, roof ridges, horizons) via `min(|dH|, |dV|)`."""

    def __init__(self, ch: int, k: int = 7) -> None:
        super().__init__()
        self.k = int(k)
        self.pad = self.k // 2
        self.proj = FusableConvBNAct(ch * 2, ch, k=1, s=1, p=0, act=None, bn_init=0.1)
        self.act = nn.SiLU(inplace=True)

    def switch_to_deploy(self) -> None:
        self.proj.switch_to_deploy()

    def fuse(self) -> "IsotropicStripClutterCanceller":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dh = x - F.avg_pool2d(x, (1, self.k), stride=1, padding=(0, self.pad))
        dv = x - F.avg_pool2d(x, (self.k, 1), stride=1, padding=(self.pad, 0))
        iso = torch.minimum(dh.abs(), dv.abs())
        cs = 0.5 * (dh + dv)
        return self.act(x + self.proj(torch.cat([cs, iso], dim=1)))


# ---------------------------------------------------------------------------
# 5. Variance-Normalized One-Shot Dense Aggregation Block (Scheme 3: DenseAgg)
# ---------------------------------------------------------------------------
class ScratchOSABlock(nn.Module):
    """Shortest-gradient-diameter (=1) One-Shot Aggregation with analytical variance scaling `1/sqrt(K+1)`
    and Peak-Preserving Local Contrast Channel Gate (replaces tiny-target-erasing global SE).
    """

    def __init__(self, c_in: int, c_mid: int, c_out: int, k_layers: int = 3, shortcut: bool = True) -> None:
        super().__init__()
        self.k_layers = int(k_layers)
        self.var_scale = 1.0 / math.sqrt(float(k_layers + 1))
        self.in_proj = FusableConvBNAct(c_in, c_mid, k=1, s=1, p=0, act="silu")
        self.layers = nn.ModuleList([ScratchRepConv3x3(c_mid, use_cdc=(i == 0), act="silu") for i in range(k_layers)])
        self.agg = FusableConvBNAct(c_mid * (k_layers + 1), c_out, k=1, s=1, p=0, act="silu", ortho_init=True)
        # Peak-preserving local contrast gate: uses max(local_peak - local_mean) instead of global mean!
        self.peak_gate = nn.Sequential(
            nn.Conv2d(c_out, c_out // 4, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_out // 4, c_out, 1, 1, 0, bias=True),
        )
        nn.init.constant_(self.peak_gate[-1].bias, 1.0)
        self.use_res = bool(shortcut and c_in == c_out)

    def switch_to_deploy(self) -> None:
        self.in_proj.switch_to_deploy()
        for m in self.layers:
            m.switch_to_deploy()
        self.agg.switch_to_deploy()

    def fuse(self) -> "ScratchOSABlock":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        feats = [h]
        for layer in self.layers:
            h = layer(h)
            feats.append(h)
        cat_norm = torch.cat(feats, dim=1) * self.var_scale
        y = self.agg(cat_norm)
        # Peak-minus-mean contrast gate: preserves sparse tiny-UAV peak activation over 99.9% sky mean
        # without sliding-window memory stalls or global-average dilution!
        peak_vec = F.adaptive_max_pool2d(y, 1) - F.adaptive_avg_pool2d(y, 1)
        gate = torch.sigmoid(self.peak_gate(peak_vec))
        y = y * gate
        return x + y if self.use_res else y


# ---------------------------------------------------------------------------
# 6. Orthogonal Isometric Quadratic Star-Subspace Block (Scheme 6: OrthoStarNet)
# ---------------------------------------------------------------------------
class OrthoQuadraticStarBlock(nn.Module):
    """Orthogonal-initialized dense quadratic Hadamard subspace block:
    Lifts `C` physical channels into an implicit `O(C^2)` second-order matched-filter correlation space
    via variance-stabilized `SiLU(A) * tanh(B) * sqrt(2)` with dense Tensor-Core kernels.
    """

    def __init__(self, ch: int, expand: float = 1.25) -> None:
        super().__init__()
        mid = max(ch, int(round(ch * expand) // 16) * 16)
        self.spatial = ScratchRepConv3x3(ch, use_cdc=True, act="silu")
        self.ab_proj = FusableConvBNAct(ch, mid * 2, k=1, s=1, p=0, act=None, ortho_init=True)
        self.out_proj = FusableConvBNAct(mid, ch, k=1, s=1, p=0, act=None, bn_init=0.2, ortho_init=True)
        self.act = nn.SiLU(inplace=True)

    def switch_to_deploy(self) -> None:
        self.spatial.switch_to_deploy()
        self.ab_proj.switch_to_deploy()
        self.out_proj.switch_to_deploy()

    def fuse(self) -> "OrthoQuadraticStarBlock":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.spatial(x)
        a, b = self.ab_proj(s).chunk(2, dim=1)
        # Non-inplace F.silu + bounded tanh prevents quadratic activation explosion in pure FP32
        quad = F.silu(a, inplace=False) * torch.tanh(b) * 1.41421356
        return self.act(x + self.out_proj(quad))


# ---------------------------------------------------------------------------
# 7. Multi-Scale Axial Context 5x5 RepBlock & Differentiable CFAR (Scheme 7)
# ---------------------------------------------------------------------------
class FusableMultiContext5x5(nn.Module):
    """5-Branch Multi-Scale & Axial Context (`3x3 + 1x5 + 5x1 + Dilated-3x3(5x5) + 1x1`, `groups=g`)
    -> algebraically folds into ONE single `5x5` grouped Conv2d(bias=True) at `model.fuse()`!
    """

    def __init__(self, ch: int, groups: int = 4, act: Optional[str] = "silu") -> None:
        super().__init__()
        self.ch = int(ch)
        self.g = math.gcd(ch, groups)
        self.c3 = nn.Conv2d(ch, ch, 3, 1, 1, groups=self.g, bias=False)
        self.b3 = nn.BatchNorm2d(ch)
        self.c1x5 = nn.Conv2d(ch, ch, (1, 5), 1, (0, 2), groups=self.g, bias=False)
        self.b1x5 = nn.BatchNorm2d(ch)
        self.c5x1 = nn.Conv2d(ch, ch, (5, 1), 1, (2, 0), groups=self.g, bias=False)
        self.b5x1 = nn.BatchNorm2d(ch)
        self.cdil = nn.Conv2d(ch, ch, 3, 1, 2, dilation=2, groups=self.g, bias=False)
        self.bdil = nn.BatchNorm2d(ch)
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
            k15, b15 = fuse_conv_bn_tensors(self.c1x5, self.b1x5)
            k51, b51 = fuse_conv_bn_tensors(self.c5x1, self.b5x1)
            kd, bd = fuse_conv_bn_tensors(self.cdil, self.bdil)
            k1, b1 = fuse_conv_bn_tensors(self.c1, self.b1)

            in_pg = self.ch // self.g
            k5 = torch.zeros((self.ch, in_pg, 5, 5), device=k3.device, dtype=k3.dtype)
            k5[:, :, 1:4, 1:4] += k3
            k5[:, :, 2:3, 0:5] += k15
            k5[:, :, 0:5, 2:3] += k51
            k5[:, :, 0::2, 0::2] += kd
            k5[:, :, 2:3, 2:3] += k1
            bsum = b3 + b15 + b51 + bd + b1

            conv = nn.Conv2d(self.ch, self.ch, 5, 1, 2, groups=self.g, bias=True).to(
                device=k5.device, dtype=k5.dtype
            )
            conv.weight.copy_(k5)
            conv.bias.copy_(bsum)
            self.rbr_5x5 = conv.requires_grad_(False)
            for attr in ("c3", "b3", "c1x5", "b1x5", "c5x1", "b5x1", "cdil", "bdil", "c1", "b1"):
                if hasattr(self, attr):
                    delattr(self, attr)
        self.fused = True

    def fuse(self) -> "FusableMultiContext5x5":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused and self.rbr_5x5 is not None:
            return self.act(self.rbr_5x5(x))
        y = (
            self.b3(self.c3(x))
            + self.b1x5(self.c1x5(x))
            + self.b5x1(self.c5x1(x))
            + self.bdil(self.cdil(x))
            + self.b1(self.c1(x))
        )
        return self.act(y)


class RepContextBlock(nn.Module):
    """Multi-scale axial 5x5 context conv + full-channel dense 3x3 conv + scaled residual."""

    def __init__(self, ch: int, groups: int = 4) -> None:
        super().__init__()
        self.ctx = FusableMultiContext5x5(ch, groups=groups, act="silu")
        self.mix = FusableConvBNAct(ch, ch, k=3, s=1, p=1, act=None, bn_init=0.2)
        self.act = nn.SiLU(inplace=True)

    def switch_to_deploy(self) -> None:
        self.ctx.switch_to_deploy()
        self.mix.switch_to_deploy()

    def fuse(self) -> "RepContextBlock":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.mix(self.ctx(x)))


class DifferentiableCFARBridge(nn.Module):
    """Differentiable Constant-False-Alarm-Rate (CFAR) Annular Ring Contrast `P2 -> P3` Bridge.

    Computes pure annular background statistics (outer 9x9 window minus inner 3x3 guard cell!) so the
    UAV target core never contaminates its own background mean/variance estimate:
      `z_cfar = (core_3x3 - mu_annulus) / (sigma_annulus + eps)`
    """

    def __init__(self, c_p2: int, c_p3: int, c_p4: int, mid: int = 32) -> None:
        super().__init__()
        self.p2_red = FusableConvBNAct(c_p2, mid, k=1, s=1, p=0, act="silu")
        self.sem_p3 = FusableConvBNAct(c_p3, mid, k=1, s=1, p=0, act="silu")
        self.sem_p4 = FusableConvBNAct(c_p4, mid, k=1, s=1, p=0, act="silu")
        self.sem_head = nn.Conv2d(mid, 1, 3, 1, 1, bias=True)
        nn.init.constant_(self.sem_head.bias, 1.0)
        self.fold = OrthogonalHaarFold2x2(mid * 2, c_p3, act=None, bn_init=0.2)
        self.gamma = nn.Parameter(torch.tensor(0.2))

    def switch_to_deploy(self) -> None:
        self.p2_red.switch_to_deploy()
        self.sem_p3.switch_to_deploy()
        self.sem_p4.switch_to_deploy()
        self.fold.switch_to_deploy()

    def fuse(self) -> "DifferentiableCFARBridge":
        self.switch_to_deploy()
        return self

    def forward(self, p2: torch.Tensor, p3: torch.Tensor, p4: torch.Tensor) -> torch.Tensor:
        f = self.p2_red(p2)
        # Exact annular background mean (9x9 sum = 81 pixels minus 3x3 guard sum = 9 pixels -> 72 ring pixels!)
        sum9 = F.avg_pool2d(f, 9, stride=1, padding=4) * 81.0
        sum3 = F.avg_pool2d(f, 3, stride=1, padding=1) * 9.0
        mu_ring = (sum9 - sum3) * (1.0 / 72.0)
        core = sum3 * (1.0 / 9.0)

        sq9 = F.avg_pool2d(f * f, 9, stride=1, padding=4) * 81.0
        sq3 = F.avg_pool2d(f * f, 3, stride=1, padding=1) * 9.0
        var_ring = ((sq9 - sq3) * (1.0 / 72.0) - mu_ring * mu_ring).clamp(min=1e-4)
        cfar_snr = torch.tanh((core - mu_ring) / torch.sqrt(var_ring + 1e-4))

        sem = self.sem_p3(p3) + F.interpolate(self.sem_p4(p4), size=p3.shape[-2:], mode="nearest")
        mask = torch.sigmoid(F.interpolate(self.sem_head(sem), size=p2.shape[-2:], mode="nearest"))
        p2_cfar = torch.cat([f * mask, cfar_snr * mask], dim=1)
        return p3 + self.gamma * self.fold(p2_cfar)


# ---------------------------------------------------------------------------
# Shared Helpers: Foveated P2->P3 Bridge & Sub-Grid Geometric Moment Coupler
# ---------------------------------------------------------------------------
class FoveatedPolyphaseBridge(nn.Module):
    """Contrast-normalized foveated saliency focusing on `P2` + foldable `2x2 (s=2)` Haar fold into `P3`."""

    def __init__(self, c_p2: int, c_p3: int, c_p4: int, mid: int = 32) -> None:
        super().__init__()
        self.p3_proj = FusableConvBNAct(c_p3, mid, k=1, s=1, p=0, act="silu")
        self.p4_proj = FusableConvBNAct(c_p4, mid, k=1, s=1, p=0, act="silu")
        self.sal_head = nn.Conv2d(mid, 1, 3, 1, 1, bias=True)
        self.log_temp = nn.Parameter(torch.tensor(0.4))
        self.p2_refine = FusableConvBNAct(c_p2, mid, k=3, s=1, p=1, act="silu")
        self.fold = OrthogonalHaarFold2x2(mid, c_p3, act=None, bn_init=0.2)
        self.gamma = nn.Parameter(torch.tensor(0.2))

    def switch_to_deploy(self) -> None:
        self.p3_proj.switch_to_deploy()
        self.p4_proj.switch_to_deploy()
        self.p2_refine.switch_to_deploy()
        self.fold.switch_to_deploy()

    def fuse(self) -> "FoveatedPolyphaseBridge":
        self.switch_to_deploy()
        return self

    def forward(self, p2: torch.Tensor, p3: torch.Tensor, p4: torch.Tensor) -> torch.Tensor:
        sem = self.p3_proj(p3) + F.interpolate(self.p4_proj(p4), size=p3.shape[-2:], mode="nearest")
        logits = self.sal_head(sem)
        mean = logits.mean(dim=(2, 3), keepdim=True)
        std = logits.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
        fov = torch.sigmoid(self.log_temp.exp().clamp(0.5, 4.0) * (logits - mean) / std)
        fov_p2 = F.interpolate(fov, size=p2.shape[-2:], mode="nearest")
        focused = self.p2_refine(p2 * (1.0 + fov_p2))
        return p3 + self.gamma * self.fold(focused)


class SubGridMomentCoupler(nn.Module):
    """One-way semantic-gated analytical sub-grid first/second-order geometric moment encoder (`160^2 -> 80^2`)."""

    def __init__(self, c_micro: int, c_p3: int, c_p4: int) -> None:
        super().__init__()
        self.sem_p3 = FusableConvBNAct(c_p3, 32, k=1, s=1, p=0, act="silu")
        self.sem_p4 = FusableConvBNAct(c_p4, 32, k=1, s=1, p=0, act="silu")
        self.gate_head = nn.Conv2d(32, 1, 3, 1, 1, bias=True)
        nn.init.constant_(self.gate_head.bias, 1.0)
        self.unshuffle = nn.PixelUnshuffle(2)
        self.moment_proj = FusableConvBNAct(c_micro * 5, c_p3, k=1, s=1, p=0, act=None, bn_init=0.2, ortho_init=True)
        self.gamma = nn.Parameter(torch.tensor(0.2))

    def switch_to_deploy(self) -> None:
        self.sem_p3.switch_to_deploy()
        self.sem_p4.switch_to_deploy()
        self.moment_proj.switch_to_deploy()

    def fuse(self) -> "SubGridMomentCoupler":
        self.switch_to_deploy()
        return self

    def forward(self, micro: torch.Tensor, p3: torch.Tensor, p4: torch.Tensor) -> torch.Tensor:
        sem = self.sem_p3(p3) + F.interpolate(self.sem_p4(p4), size=p3.shape[-2:], mode="nearest")
        mask = torch.sigmoid(F.interpolate(self.gate_head(sem), size=micro.shape[-2:], mode="nearest"))
        m_clean = micro * mask
        b, c, h, w = m_clean.shape
        u = self.unshuffle(m_clean).view(b, c, 4, h // 2, w // 2)
        u00, u01, u10, u11 = u[:, :, 0], u[:, :, 1], u[:, :, 2], u[:, :, 3]
        mu0 = 0.25 * (u00 + u01 + u10 + u11)
        mux = 0.5 * ((u01 + u11) - (u00 + u10))
        muy = 0.5 * ((u10 + u11) - (u00 + u01))
        muxy = 0.5 * ((u00 + u11) - (u01 + u10))
        sigma = torch.sqrt((mux * mux + muy * muy + muxy * muxy) * (1.0 / 3.0) + 1e-5)
        moments = torch.cat([mu0, mux, muy, muxy, sigma], dim=1)
        return p3 + self.gamma * self.moment_proj(moments)
