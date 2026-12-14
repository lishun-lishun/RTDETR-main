"""Frontier-evolved pure-scratch ResNet-18 backbones for tiny-UAV RT-DETR detection.

Every backbone strictly preserves:
  1. Native RT-DETR-R18 3-conv + MaxPool2d(3, 2, 1) peak-preserving Stem;
  2. 100% full-rank dense convolutions (no narrow depthwise bottlenecks that starve scratch gradients);
  3. Native RT-DETR Neck/Decoder [P3/8: 128, P4/16: 256, P5/32: 512] interface & byte-identical
     initial Neck/Decoder weights across all 8 models;
  4. Deployed budget strictly <= native RT-DETR-R18 (<= 19.8730M params, <= 58.0129 GFLOPs).

Variants:
  - R18 : Bit-for-bit native 00_Baseline_R18 control (19.8730M / 58.0129G).
  - F1  : StarVCycle_R18       (CVPR'25 OverLoCK + CVPR'24 StarNet smooth dyadic V-cycle return to P2).
  - F2  : IsoSET_SpectralR18   (CVPR'25 SET shift-invariant hierarchical background smoothing + P2->P3 detail).
  - F3  : DenseDEConv_R18      (IEEE TIP'24 DEConv full-rank zero-DC central/cross difference -> 0-cost 3x3 fuse).
  - F4  : DRFD_RemCED_R18      (IEEE TGRS'24 DRFD + AAAI'25 RemDet tri-path sub-cell/peak/context downsampling).
  - F5  : FDConv_FreqBand_R18  (CVPR'25 FDConv FFT-free disjoint 3-band dynamic frequency modulation).
  - F6  : SCSA_LWGA_R18        (AAAI'26 Oral LWGANet split-scale dense + SCSA 1D directional clutter calibration).
  - F7  : AeroVSetNet          (Unified flagship: Star-Gated P2 V-Cycle + TriDRFD P2->P3 + IsoSET + DenseDEConv).
"""
from __future__ import annotations

from collections import OrderedDict
import math
from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

from ultralytics.nn.modules.block import BasicBlock, Blocks, ConvNormLayer

FRONTIER_VARIANTS = ("R18", "F1", "F2", "F3", "F4", "F5", "F6", "F7")


def dyadic_upsample_2x(x: torch.Tensor) -> torch.Tensor:
    """Exact deterministic 2x dyadic lattice linear interpolation (zero CUDA backward non-determinism)."""
    b, c, h, w = x.shape
    xr = torch.cat((x[:, :, :, 1:], x[:, :, :, -1:]), dim=3)
    xh = torch.stack((x, 0.5 * (x + xr)), dim=4).reshape(b, c, h, 2 * w)
    xb = torch.cat((xh[:, :, 1:, :], xh[:, :, -1:, :]), dim=2)
    return torch.stack((xh, 0.5 * (xh + xb)), dim=3).reshape(b, c, 2 * h, 2 * w)


def dyadic_upsample_4x(x: torch.Tensor) -> torch.Tensor:
    """Exact deterministic 4x dyadic lattice linear interpolation (smooth, zero 4x4 block staircase)."""
    return dyadic_upsample_2x(dyadic_upsample_2x(x))


def smooth_bands(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shift-invariant 3-band spatial-frequency partition of unity: B_L + B_M + B_H == x.

    Uses iterated border-normalized 3x3 local means:
      S3 = AvgPool(3x3), S5 = AvgPool(3x3)(S3) (effective 5x5 triangular B-spline smoothing).
      - B_H = x - S3   : zero-DC sharp impulse/edge band (< 5 px distant drones);
      - B_M = S3 - S5  : zero-DC compact airframe blob bandpass (5-16 px drones);
      - B_L = S5       : smooth background/illumination carrier (sky, clouds, terrain).
    On any constant field c, B_H(c) == 0 and B_M(c) == 0 everywhere including image borders.
    """
    s3 = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1, count_include_pad=False)
    s5 = F.avg_pool2d(s3, kernel_size=3, stride=1, padding=1, count_include_pad=False)
    b_h = x - s3
    b_m = s3 - s5
    b_l = s5
    return b_l, b_m, b_h


class IsoHBSExtractor(nn.Module):
    """CVPR 2025 SET-inspired Shift-Invariant Hierarchical Background Smoothing foreground extractor."""

    def __init__(self, channels: int, init_mid: float = 0.5) -> None:
        super().__init__()
        self.mid_gain = nn.Parameter(torch.full((1, channels, 1, 1), float(init_mid)))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b_l, b_m, b_h = smooth_bands(x)
        detail = b_h + self.mid_gain * b_m
        return detail, b_l


class DenseDEConv3x3(nn.Module):
    """IEEE TIP 2024 DEConv evolved to 100% Full-Rank (groups=1) Zero-DC Reparameterization.

    Training branches (all full C_out x C_in cross-channel coupled):
      1. Vanilla 3x3 + BN          : full-spectrum spatial-channel learning;
      2. Zero-DC Central-Diff + BN : sum(W_cdc) == 0, 2D isotropic spot/Laplacian subspace;
      3. Zero-DC Cross-Grad + BN   : anti-symmetric 4-axis directional gradient subspace (H, V, +-45 deg);
      4. Pointwise 1x1 + BN        : cross-channel residual gradient highway for scratch convergence.
    Deployment (switch_to_deploy / model.fuse):
      Algebraically collapses into ONE standard nn.Conv2d(c_in, c_out, 3, stride=1, padding=1, bias=True)
      with < 1e-5 numerical error and 0.00 ms / 0 params / 0 FLOPs extra inference cost.
    """

    def __init__(self, c_in: int, c_out: int, act: bool = True) -> None:
        super().__init__()
        self.c_in = c_in
        self.c_out = c_out
        self.use_act = act

        self.van_conv = nn.Conv2d(c_in, c_out, 3, stride=1, padding=1, bias=False)
        self.van_bn = nn.BatchNorm2d(c_out)

        self.cdc_weight = nn.Parameter(torch.empty(c_out, c_in, 3, 3))
        nn.init.kaiming_uniform_(self.cdc_weight, a=math.sqrt(5))
        self.cdc_bn = nn.BatchNorm2d(c_out)

        # 4 directional full-rank 1st-order difference planes: H, V, Diag1, Diag2
        self.xdc_planes = nn.Parameter(torch.empty(c_out, c_in, 4))
        bound = 1.0 / math.sqrt(c_in * 4.0)
        nn.init.uniform_(self.xdc_planes, -bound, bound)
        self.xdc_bn = nn.BatchNorm2d(c_out)

        self.pw_conv = nn.Conv2d(c_in, c_out, 1, stride=1, padding=0, bias=False)
        self.pw_bn = nn.BatchNorm2d(c_out)

        self.deploy_conv: nn.Conv2d | None = None

    def _cdc_kernel(self) -> torch.Tensor:
        center_corr = self.cdc_weight.sum(dim=(-2, -1), keepdim=True)
        mask = torch.zeros((1, 1, 3, 3), dtype=self.cdc_weight.dtype, device=self.cdc_weight.device)
        mask[:, :, 1, 1] = 1.0
        return self.cdc_weight - center_corr * mask

    def _xdc_kernel(self) -> torch.Tensor:
        d = self.xdc_planes
        dh, dv, dd1, dd2 = d[:, :, 0], d[:, :, 1], d[:, :, 2], d[:, :, 3]
        z = torch.zeros_like(dh)
        row0 = torch.stack((-dd1, -dv, -dd2), dim=-1)
        row1 = torch.stack((-dh, z, dh), dim=-1)
        row2 = torch.stack((dd2, dv, dd1), dim=-1)
        return torch.stack((row0, row1, row2), dim=-2)

    @staticmethod
    def _fuse_weight_bn(weight: torch.Tensor, bn: nn.BatchNorm2d) -> Tuple[torch.Tensor, torch.Tensor]:
        scale = bn.weight * torch.rsqrt(bn.running_var + bn.eps)
        w = weight * scale.reshape(-1, 1, 1, 1)
        b = bn.bias - bn.running_mean * scale
        return w, b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy_conv is not None:
            y = self.deploy_conv(x)
            return F.relu(y, inplace=False) if self.use_act else y
        y_van = self.van_bn(self.van_conv(x))
        y_cdc = self.cdc_bn(F.conv2d(x, self._cdc_kernel(), stride=1, padding=1))
        y_xdc = self.xdc_bn(F.conv2d(x, self._xdc_kernel(), stride=1, padding=1))
        y_pw = self.pw_bn(self.pw_conv(x))
        y = y_van + y_cdc + y_xdc + y_pw
        return F.relu(y, inplace=False) if self.use_act else y

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.deploy_conv is not None:
            return
        self.eval()
        c_van = fuse_conv_bn_eval(self.van_conv, self.van_bn)
        w_cdc, b_cdc = self._fuse_weight_bn(self._cdc_kernel(), self.cdc_bn)
        w_xdc, b_xdc = self._fuse_weight_bn(self._xdc_kernel(), self.xdc_bn)
        c_pw = fuse_conv_bn_eval(self.pw_conv, self.pw_bn)

        w = c_van.weight.detach().clone() + w_cdc + w_xdc
        w[:, :, 1, 1].add_(c_pw.weight[:, :, 0, 0])
        b = c_van.bias.detach().clone() + b_cdc + b_xdc + c_pw.bias

        fused = nn.Conv2d(self.c_in, self.c_out, 3, stride=1, padding=1, bias=True)
        fused.to(device=w.device, dtype=w.dtype)
        fused.weight.copy_(w)
        fused.bias.copy_(b)
        self.deploy_conv = fused
        del self.van_conv, self.van_bn, self.cdc_weight, self.cdc_bn
        del self.xdc_planes, self.xdc_bn, self.pw_conv, self.pw_bn


class SafeBasicBlock(nn.Module):
    """Full-rank dense BasicBlock with non-inplace ReLU and optional DEConv / spectral input."""

    def __init__(
        self,
        c_in: int,
        c_out: int,
        stride: int = 1,
        shortcut: bool = True,
        use_deconv: bool = False,
        phase_pool: bool = True,
    ) -> None:
        super().__init__()
        self.shortcut = shortcut
        if use_deconv and stride == 1:
            self.branch2a: nn.Module = DenseDEConv3x3(c_in, c_out, act=True)
        else:
            self.branch2a = ConvNormLayer(c_in, c_out, 3, stride, act="relu")
        self.branch2b = ConvNormLayer(c_out, c_out, 3, 1, act=None)
        if not shortcut:
            if stride == 2:
                pool = (
                    nn.AvgPool2d(3, 2, 1, count_include_pad=False)
                    if phase_pool
                    else nn.AvgPool2d(2, 2, 0, ceil_mode=True)
                )
                self.short = nn.Sequential(OrderedDict([("pool", pool), ("conv", ConvNormLayer(c_in, c_out, 1, 1))]))
            else:
                self.short = ConvNormLayer(c_in, c_out, 1, 1)

    def forward(self, x: torch.Tensor, residual_input: torch.Tensor | None = None) -> torch.Tensor:
        h_in = x if residual_input is None else residual_input
        h = self.branch2a(h_in)
        if self.training and isinstance(self.branch2a, ConvNormLayer):
            # Guard against Ultralytics forcing inplace=True on registered nn.ReLU during training
            h = h.clone()
        u = self.branch2b(h)
        s = x if self.shortcut else self.short(x)
        return F.relu(s + u, inplace=False)


class StarContextModulator(nn.Module):
    """CVPR'25 OverLoCK + CVPR'24 StarNet smooth 4x dyadic multiplicative+additive context gate."""

    def __init__(self, c_coarse: int = 256, c_fine: int = 64) -> None:
        super().__init__()
        self.proj = ConvNormLayer(c_coarse, 2 * c_fine, 1, 1, act=None)
        nn.init.zeros_(self.proj.norm.weight)
        nn.init.zeros_(self.proj.norm.bias)

    def forward(self, fine: torch.Tensor, coarse: torch.Tensor) -> torch.Tensor:
        gb = self.proj(coarse)
        g, b = gb.chunk(2, dim=1)
        g_up = dyadic_upsample_4x(g)
        b_up = dyadic_upsample_4x(b)
        return fine * (1.0 + 0.5 * torch.tanh(g_up)) + b_up


class TriDRFDDown(nn.Module):
    """IEEE TGRS'24 DRFD + AAAI'25 RemDet CED tri-complementary stride-2 downsampler.

    Combines:
      1. Exact 2x2 sub-cell phase readout (Conv k=2, s=2, p=0, 1/2 channels);
      2. Peak-envelope impulse preservation (MaxPool 3x3 s=2 -> Conv 1x1, 1/4 channels);
      3. Overlapping neighborhood continuity (Conv 3x3 s=2 p=1, 1/4 channels);
    Uses 50% fewer MACs than a full 3x3 stride-2 conv while preserving sub-cell phase + tiny-UAV peaks.
    """

    def __init__(self, c_in: int, c_out: int, act: str | None = "relu") -> None:
        super().__init__()
        c_half = c_out // 2
        c_quar = c_out // 4
        self.s2d_phase = ConvNormLayer(c_in, c_half, 2, 2, act=None)
        self.s2d_phase.conv.padding = (0, 0)
        self.max_pool = nn.MaxPool2d(3, 2, 1)
        self.max_proj = ConvNormLayer(c_in, c_quar, 1, 1, act=None)
        self.ctx_conv = ConvNormLayer(c_in, c_out - c_half - c_quar, 3, 2, act=None)
        self.use_act = act is not None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.cat(
            (self.s2d_phase(x), self.max_proj(self.max_pool(x)), self.ctx_conv(x)),
            dim=1,
        )
        return F.relu(y, inplace=False) if self.use_act else y


class TriDRFDTransitionBlock(nn.Module):
    """Full stride-2 residual stage entry built around TriDRFDDown + Star-Gated channel mixing."""

    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.down = TriDRFDDown(c_in, c_out, act="relu")
        self.refine = ConvNormLayer(c_out, c_out, 3, 1, act=None)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_out, c_out // 4, 1, bias=True),
            nn.ReLU(inplace=False),
            nn.Conv2d(c_out // 4, c_out, 1, bias=True),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        self.short = nn.Sequential(
            OrderedDict(
                [
                    ("pool", nn.AvgPool2d(3, 2, 1, count_include_pad=False)),
                    ("conv", ConvNormLayer(c_in, c_out, 1, 1, act=None)),
                ]
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.refine(self.down(x))
        u = u * (1.0 + 0.5 * torch.tanh(self.gate(u)))
        return F.relu(self.short(x) + u, inplace=False)


class SpatialFBMModulator(nn.Module):
    """CVPR'25 FDConv-inspired FFT-Free Disjoint Frequency-Band Dynamic Modulator.

    Splits input into exact disjoint radial bands (B_L, B_M, B_H) with B_L + B_M + B_H == x,
    and modulates each band spatially & channel-wise from local high/mid energy + global DC statistics.
    """

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(16, channels // reduction)
        self.local_gate = nn.Sequential(
            nn.Conv2d(2 * channels, mid, 1, bias=True),
            nn.ReLU(inplace=False),
            nn.Conv2d(mid, 3 * channels, 1, bias=True),
        )
        nn.init.zeros_(self.local_gate[-1].weight)
        # Initial bias prioritizes mid/high tiny-UAV bands slightly above smooth background DC
        with torch.no_grad():
            b = self.local_gate[-1].bias.view(3, channels)
            b[0].fill_(-0.2)  # B_L initial gain ~ 0.90
            b[1].fill_(0.2)   # B_M initial gain ~ 1.10
            b[2].fill_(0.2)   # B_H initial gain ~ 1.10

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b_l, b_m, b_h = smooth_bands(x)
        e_m = F.avg_pool2d(b_m.abs(), kernel_size=5, stride=1, padding=2, count_include_pad=False)
        e_h = F.avg_pool2d(b_h.abs(), kernel_size=5, stride=1, padding=2, count_include_pad=False)
        gains = 2.0 * torch.sigmoid(self.local_gate(torch.cat((e_m, e_h), dim=1)))
        g_l, g_m, g_h = gains.chunk(3, dim=1)
        modulated = g_l * b_l + g_m * b_m + g_h * b_h
        return modulated, b_h + 0.5 * b_m


class SplitScaleLWGABlock(nn.Module):
    """AAAI'26 Oral LWGANet-inspired Split-Scale Dense Residual Block (zero tiny depthwise starvation).

    Splits channels into two dense half-width pathways:
      - Fine local pathway (C/2 -> C/2 dense 3x3): sharp point/edge details;
      - Surrounding context pathway (S3 smooth -> C/2 -> C/2 dense 3x3): broader context contrast;
    Fuses both pathways with a full-width dense 3x3/1x1 transform onto the full C identity skip.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        half = channels // 2
        self.fine = ConvNormLayer(half, half, 3, 1, act="relu")
        self.surr = ConvNormLayer(half, half, 3, 1, act="relu")
        self.fuse = ConvNormLayer(channels, channels, 3, 1, act=None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f, x_s = x.chunk(2, dim=1)
        s_smooth = F.avg_pool2d(x_s, kernel_size=3, stride=1, padding=1, count_include_pad=False)
        f_out = self.fine(x_f).clone()
        s_out = self.surr(x_s - 0.5 * s_smooth).clone()
        u = self.fuse(torch.cat((f_out, s_out), dim=1))
        return F.relu(x + u, inplace=False)


class SCSACalibrator(nn.Module):
    """SCSA (Spatial-Channel Synergistic Attention) tailored to suppress 1D aerial horizon/line clutter.

    SMSA: Decomposes 2D feature maps into 1D Horizontal (H x 1) and Vertical (1 x W) profiles,
          applies multi-semantic 1D strip convolutions (k = 3, 5, 7, 9 across 4 channel groups)
          to locate compact 2D (y, x) target intersections while suppressing 1D row/col clutter.
    PCSA: Lightweight channel recalibration conditioned on the spatially calibrated map.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        if channels % 4 != 0:
            raise ValueError(f"channels must be divisible by 4, got {channels}")
        g = channels // 4
        ks = (3, 5, 7, 9)
        self.h_convs = nn.ModuleList(
            [nn.Conv1d(g, g, k, padding=k // 2, groups=g, bias=False) for k in ks]
        )
        self.w_convs = nn.ModuleList(
            [nn.Conv1d(g, g, k, padding=k // 2, groups=g, bias=False) for k in ks]
        )
        self.h_norm = nn.GroupNorm(4, channels)
        self.w_norm = nn.GroupNorm(4, channels)
        mid = max(16, channels // 4)
        self.pcsa = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, 1, bias=True),
            nn.ReLU(inplace=False),
            nn.Conv2d(mid, channels, 1, bias=True),
        )
        nn.init.zeros_(self.pcsa[-1].weight)
        nn.init.zeros_(self.pcsa[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_h = x.mean(dim=3)  # (B, C, H)
        x_w = x.mean(dim=2)  # (B, C, W)
        gh = torch.cat([conv(part) for conv, part in zip(self.h_convs, x_h.chunk(4, dim=1))], dim=1)
        gw = torch.cat([conv(part) for conv, part in zip(self.w_convs, x_w.chunk(4, dim=1))], dim=1)
        attn_h = torch.sigmoid(self.h_norm(gh)).unsqueeze(3)
        attn_w = torch.sigmoid(self.w_norm(gw)).unsqueeze(2)
        y = x * (0.5 + attn_h * attn_w)
        ch_gate = 1.0 + 0.5 * torch.tanh(self.pcsa(y))
        return y * ch_gate


def make_p5_realloc(phase_pool: bool = True) -> nn.Sequential:
    """Reallocated Stage 5 (256 -> 384 -> 384 -> 512 out): saves 3.23M params & 2.58 GFLOPs vs R18."""
    return nn.Sequential(
        SafeBasicBlock(256, 384, stride=2, shortcut=False, phase_pool=phase_pool),
        SafeBasicBlock(384, 384, stride=1, shortcut=True, phase_pool=phase_pool),
        ConvNormLayer(384, 512, 1, 1, act="relu"),
    )


class FrontierR18Pyramid(nn.Module):
    """Unified registry backbone producing [P3(128, /8), P4(256, /16), P5(512, /32)] for native RT-DETR."""

    out_channels = (128, 256, 512)
    out_strides = (8, 16, 32)

    def __init__(self, variant: str = "R18") -> None:
        super().__init__()
        key = str(variant).strip().upper()
        if key not in FRONTIER_VARIANTS:
            raise ValueError(f"Unknown FrontierR18Pyramid variant {variant!r}; expected one of {FRONTIER_VARIANTS}")
        self.variant = key
        self.channel = list(self.out_channels)

        # Neck/Decoder byte-identity across all 8 models is enforced in model.build() by
        # transplanting the native seed-0 RT-DETR-R18 head, independent of backbone RNG usage.
        if key == "R18":
            self.stem = nn.Sequential(
                ConvNormLayer(3, 32, 3, 2, act="relu"),
                ConvNormLayer(32, 32, 3, 1, act="relu"),
                ConvNormLayer(32, 64, 3, 1, act="relu"),
                nn.MaxPool2d(3, 2, 1),
            )
            self.p2 = Blocks(64, 64, BasicBlock, 2, 2, "relu")
            self.p3 = Blocks(64, 128, BasicBlock, 2, 3, "relu")
            self.p4 = Blocks(128, 256, BasicBlock, 2, 4, "relu")
            self.p5 = Blocks(256, 512, BasicBlock, 2, 5, "relu")
            return

        self._build_frontier_variant(key)

    def _build_frontier_variant(self, key: str) -> None:
        self.stem = nn.Sequential(
            ConvNormLayer(3, 32, 3, 2, act="relu"),
            ConvNormLayer(32, 32, 3, 1, act="relu"),
            ConvNormLayer(32, 64, 3, 1, act="relu"),
            nn.MaxPool2d(3, 2, 1),
        )
        self.p2_b0 = SafeBasicBlock(64, 64, stride=1, shortcut=False, phase_pool=True)
        use_de = key in ("F3", "F7")
        self.p2_b1 = SafeBasicBlock(64, 64, stride=1, shortcut=True, use_deconv=use_de, phase_pool=True)

        if key == "F4":
            self.p3_b0: nn.Module = TriDRFDTransitionBlock(64, 128)
            self.p4_b0: nn.Module = TriDRFDTransitionBlock(128, 256)
        elif key == "F2":
            # Anti-aliased pre-decimated carrier transitions (stride=1 on smoothed 2x-decimated carrier)
            self.p3_b0 = SafeBasicBlock(64, 128, stride=2, shortcut=False, phase_pool=True)
            self.p4_b0 = SafeBasicBlock(128, 256, stride=1, shortcut=False, phase_pool=True)
        else:
            self.p3_b0 = SafeBasicBlock(64, 128, stride=2, shortcut=False, phase_pool=True)
            self.p4_b0 = SafeBasicBlock(128, 256, stride=2, shortcut=False, phase_pool=True)

        if key == "F6":
            self.p3_b1: nn.Module = SplitScaleLWGABlock(128)
            self.p4_b1: nn.Module = SplitScaleLWGABlock(256)
        else:
            self.p3_b1 = SafeBasicBlock(128, 128, stride=1, shortcut=True, use_deconv=use_de, phase_pool=True)
            self.p4_b1 = SafeBasicBlock(256, 256, stride=1, shortcut=True, use_deconv=use_de, phase_pool=True)

        if key == "F2":
            self.p5 = nn.Sequential(
                SafeBasicBlock(256, 384, stride=1, shortcut=False, phase_pool=True),
                SafeBasicBlock(384, 384, stride=1, shortcut=True, phase_pool=True),
                ConvNormLayer(384, 512, 1, 1, act="relu"),
            )
        else:
            self.p5 = make_p5_realloc(phase_pool=True)

        # Variant-specific structural modules
        if key in ("F1", "F7"):
            self.vcycle_gate = StarContextModulator(256, 64)
            if key == "F1":
                self.down23: nn.Module = ConvNormLayer(64, 128, 3, 2, act=None)
            else:
                self.down23 = TriDRFDDown(64, 128, act=None)
            self.down34 = ConvNormLayer(128, 256, 3, 2, act=None)

        if key in ("F2", "F7"):
            if key == "F2":
                self.hbs2 = IsoHBSExtractor(64, init_mid=0.5)
                self.p2_relay = ConvNormLayer(64, 128, 2, 2, act=None)
                self.p2_relay.conv.padding = (0, 0)
            self.hbs3 = IsoHBSExtractor(128, init_mid=0.5)
            self.hbs4 = IsoHBSExtractor(256, init_mid=0.5)

        if key in ("F3", "F4", "F6"):
            # Sub-cell 2x2 phase-preserving P2 -> P3 detail relay
            self.p2_relay = ConvNormLayer(64, 128, 2, 2, act=None)
            self.p2_relay.conv.padding = (0, 0)
            nn.init.zeros_(self.p2_relay.norm.weight)

        if key == "F5":
            self.fbm2 = SpatialFBMModulator(64)
            self.fbm3 = SpatialFBMModulator(128)
            self.fbm4 = SpatialFBMModulator(256)
            self.p2_relay = ConvNormLayer(64, 128, 2, 2, act=None)
            self.p2_relay.conv.padding = (0, 0)
            nn.init.zeros_(self.p2_relay.norm.weight)

        if key == "F6":
            self.scsa3 = SCSACalibrator(128)
            self.scsa4 = SCSACalibrator(256)

    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if m is not self and hasattr(m, "switch_to_deploy") and callable(m.switch_to_deploy):
                m.switch_to_deploy()

    def fuse(self) -> "FrontierR18Pyramid":
        self.switch_to_deploy()
        return self

    def forward(self, image: torch.Tensor):
        v = self.variant
        if v == "R18":
            p2 = self.p2(self.stem(image))
            p3 = self.p3(p2)
            p4 = self.p4(p3)
            p5 = self.p5(p4)
            return p3, p4, p5

        h0 = self.p2_b0(self.stem(image))

        if v == "F1":
            # Smooth Dyadic Star-Gated V-Cycle (OverLoCK CVPR'25 + StarNet CVPR'24)
            x0 = self.p3_b0(h0)
            u0 = self.p4_b0(x0)
            h_mod = self.vcycle_gate(h0, u0)
            p2 = self.p2_b1(h_mod)
            p3 = self.p3_b1(F.relu(x0 + self.down23(p2), inplace=False))
            p4 = self.p4_b1(F.relu(u0 + self.down34(p3), inplace=False))
            return p3, p4, self.p5(p4)

        if v == "F2":
            # Shift-Invariant SET Spectral Background Smoothing Pyramid (SET CVPR'25)
            d2, _ = self.hbs2(h0)
            p2 = self.p2_b1(h0, residual_input=d2)
            x0 = F.relu(self.p3_b0(p2) + self.p2_relay(d2), inplace=False)
            d3, l3 = self.hbs3(x0)
            p3 = self.p3_b1(x0, residual_input=d3)
            u0 = self.p4_b0(F.avg_pool2d(l3, 3, 2, 1, count_include_pad=False))
            d4, l4 = self.hbs4(u0)
            p4 = self.p4_b1(u0, residual_input=d4)
            p5 = self.p5(F.avg_pool2d(l4, 3, 2, 1, count_include_pad=False))
            return p3, p4, p5

        if v in ("F3", "F4"):
            # F3: Full-Rank DenseDEConv3x3 (TIP'24) | F4: TriDRFD Peak+Phase Downsampling (TGRS'24 + AAAI'25)
            p2 = self.p2_b1(h0)
            _, b_m2, b_h2 = smooth_bands(p2)
            x0 = F.relu(self.p3_b0(p2) + self.p2_relay(b_h2 + 0.5 * b_m2), inplace=False)
            p3 = self.p3_b1(x0)
            p4 = self.p4_b1(self.p4_b0(p3))
            return p3, p4, self.p5(p4)

        if v == "F5":
            # CVPR'25 FDConv-inspired Disjoint Frequency-Band Dynamic Modulation
            m2, hi2 = self.fbm2(h0)
            p2 = self.p2_b1(m2)
            x0 = F.relu(self.p3_b0(p2) + self.p2_relay(hi2), inplace=False)
            m3, _ = self.fbm3(x0)
            p3 = self.p3_b1(m3)
            u0 = self.p4_b0(p3)
            m4, _ = self.fbm4(u0)
            p4 = self.p4_b1(m4)
            return p3, p4, self.p5(p4)

        if v == "F6":
            # AAAI'26 Oral LWGANet Split-Scale Dense + SCSA 1D Directional Clutter Calibration
            p2 = self.p2_b1(h0)
            _, b_m2, b_h2 = smooth_bands(p2)
            x0 = F.relu(self.p3_b0(p2) + self.p2_relay(b_h2 + 0.5 * b_m2), inplace=False)
            p3 = self.scsa3(self.p3_b1(x0))
            p4 = self.scsa4(self.p4_b1(self.p4_b0(p3)))
            return p3, p4, self.p5(p4)

        # v == "F7": AeroVSetNet (Unified Flagship: Star-Gated V-Cycle + TriDRFD P2->P3 + IsoSET + DenseDEConv)
        x0 = self.p3_b0(h0)
        u0 = self.p4_b0(x0)
        h_mod = self.vcycle_gate(h0, u0)
        p2 = self.p2_b1(h_mod)
        x_ret = F.relu(x0 + self.down23(p2), inplace=False)
        d3, _ = self.hbs3(x_ret)
        p3 = self.p3_b1(x_ret, residual_input=d3)
        u_ret = F.relu(u0 + self.down34(p3), inplace=False)
        d4, _ = self.hbs4(u_ret)
        p4 = self.p4_b1(u_ret, residual_input=d4)
        return p3, p4, self.p5(p4)
