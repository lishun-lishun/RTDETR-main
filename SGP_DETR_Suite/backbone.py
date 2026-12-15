"""Innovation 1: Homomorphic Retro-Refocusing & Zero-Phase Polyphase-Clamped Backbone (HRPC-R18)."""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.block import BasicBlock, ConvNormLayer


def _fuse_conv_and_bn_fp64(
    weight: torch.Tensor,
    bn: nn.BatchNorm2d,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fuse Conv2d weight (no bias) and BatchNorm2d in FP64 for exact deploy equivalence."""
    w = weight.detach().to(torch.float64)
    gamma = bn.weight.detach().to(torch.float64)
    beta = bn.bias.detach().to(torch.float64)
    mean = bn.running_mean.detach().to(torch.float64)
    var = bn.running_var.detach().to(torch.float64)
    scale = gamma / torch.sqrt(var + float(bn.eps))
    w_fused = w * scale.view(-1, 1, 1, 1)
    b_fused = beta - mean * scale
    return w_fused, b_fused


def _make_haar_2x2_init(c_out: int, c_in: int) -> torch.Tensor:
    """Deterministic orthonormal 2x2 Haar polyphase filter bank initialization."""
    haar = torch.tensor(
        [
            [[0.5, 0.5], [0.5, 0.5]],      # LL
            [[-0.5, 0.5], [-0.5, 0.5]],    # LH
            [[-0.5, -0.5], [0.5, 0.5]],    # HL
            [[0.5, -0.5], [-0.5, 0.5]],    # HH
        ],
        dtype=torch.float32,
    )  # [4, 2, 2]
    n_basis = c_in * 4
    gen = torch.Generator(device="cpu").manual_seed(2026)
    mat = torch.randn(max(c_out, n_basis), min(c_out, n_basis), generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(mat, mode="reduced")
    if c_out <= n_basis:
        proj = q.T[:c_out, :n_basis]  # [c_out, c_in * 4], orthonormal rows
    else:
        # Repeat orthonormal blocks if c_out > 4 * c_in
        repeats = (c_out + n_basis - 1) // n_basis
        proj = q[:n_basis, :n_basis].repeat(repeats, 1)[:c_out]
    proj = proj.view(c_out, c_in, 4)
    return torch.einsum("ocb,bhw->ochw", proj, haar).contiguous()


def _make_surround_clamp_template() -> torch.Tensor:
    """Zero-DC 4x4 surround-clamp spatial kernel centered at (1.5, 1.5)."""
    k = torch.full((1, 1, 4, 4), -1.0 / 12.0, dtype=torch.float32)
    k[:, :, 1:3, 1:3] = 0.25
    return k


class ZeroPhasePolyphaseClampReadout(nn.Module):
    """P2 (160x160) -> P3 (80x80) collapsible zero-phase readout.

    Combines an inner 2x2 polyphase Haar branch (k=2, s=2, p=0) and an outer
    zero-DC 4x4 surround-clamp branch (k=4, s=2, p=1), both geometrically centered
    at 8*(i + 0.5) px to eliminate the -2.0 px phase offset of 3x3 s=2 convs.
    At deploy time, both fold algebraically into a single Conv2d(k=4, s=2, p=1).
    """

    def __init__(self, c_in: int = 64, c_out: int = 128, mode: str = "full"):
        super().__init__()
        if mode not in ("full", "haar2x2_only", "conv3x3_control"):
            raise ValueError(f"Unsupported readout mode: {mode!r}")
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.mode = mode
        self.deployed = False

        if mode == "conv3x3_control":
            self.conv3 = ConvNormLayer(c_in, c_out, 3, 2, act=None)
            with torch.no_grad():
                self.conv3.norm.weight.fill_(0.25)
                self.conv3.norm.bias.zero_()
            return

        self.conv_poly = nn.Conv2d(c_in, c_out, kernel_size=2, stride=2, padding=0, bias=False)
        self.bn_poly = nn.BatchNorm2d(c_out, eps=1e-5)
        with torch.no_grad():
            self.conv_poly.weight.copy_(_make_haar_2x2_init(c_out, c_in))
            self.bn_poly.weight.fill_(0.25)
            self.bn_poly.bias.zero_()

        if mode == "full":
            self.register_buffer("clamp_template", _make_surround_clamp_template())
            self.mix_clamp = nn.Parameter(torch.empty(c_out, c_in, 1, 1))
            self.bn_clamp = nn.BatchNorm2d(c_out, eps=1e-5)
            with torch.no_grad():
                nn.init.kaiming_normal_(self.mix_clamp, mode="fan_out", nonlinearity="relu")
                self.bn_clamp.weight.fill_(0.10)
                self.bn_clamp.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deployed:
            return self.reparam_conv(x)
        if self.mode == "conv3x3_control":
            return self.conv3(x)

        y = self.bn_poly(self.conv_poly(x))
        if self.mode == "full":
            w_clamp = self.mix_clamp * self.clamp_template.to(dtype=self.mix_clamp.dtype)
            y = y + self.bn_clamp(F.conv2d(x, w_clamp, bias=None, stride=2, padding=1))
        return y

    def switch_to_deploy(self) -> None:
        if self.deployed:
            return
        if self.mode == "conv3x3_control":
            # ConvNormLayer is fused by BaseModel.fuse; avoid premature stripping if called before it.
            if hasattr(self.conv3, "norm"):
                w_f, b_f = _fuse_conv_and_bn_fp64(self.conv3.conv.weight, self.conv3.norm)
                dtype = self.conv3.conv.weight.dtype
                device = self.conv3.conv.weight.device
                reparam = nn.Conv2d(
                    self.c_in, self.c_out, kernel_size=3, stride=2, padding=1, bias=True, device=device, dtype=dtype
                )
                with torch.no_grad():
                    reparam.weight.copy_(w_f.to(dtype))
                    reparam.bias.copy_(b_f.to(dtype))
                self.reparam_conv = reparam
                delattr(self, "conv3")
            else:
                self.reparam_conv = self.conv3.conv
                delattr(self, "conv3")
            self.deployed = True
            return

        dtype = self.conv_poly.weight.dtype
        device = self.conv_poly.weight.device
        w_poly_f, b_poly_f = _fuse_conv_and_bn_fp64(self.conv_poly.weight, self.bn_poly)

        w_4x4 = torch.zeros((self.c_out, self.c_in, 4, 4), dtype=torch.float64, device=device)
        w_4x4[:, :, 1:3, 1:3] = w_poly_f
        b_total = b_poly_f

        if self.mode == "full":
            w_clamp_raw = self.mix_clamp.detach().to(torch.float64) * self.clamp_template.detach().to(torch.float64)
            w_clamp_f, b_clamp_f = _fuse_conv_and_bn_fp64(w_clamp_raw, self.bn_clamp)
            w_4x4 = w_4x4 + w_clamp_f
            b_total = b_total + b_clamp_f

        reparam = nn.Conv2d(
            self.c_in, self.c_out, kernel_size=4, stride=2, padding=1, bias=True, device=device, dtype=dtype
        )
        with torch.no_grad():
            reparam.weight.copy_(w_4x4.to(dtype))
            reparam.bias.copy_(b_total.to(dtype))
        self.reparam_conv = reparam

        for attr in ("conv_poly", "bn_poly", "mix_clamp", "bn_clamp", "clamp_template"):
            if hasattr(self, attr):
                delattr(self, attr)
        self.deployed = True


class HRPCBackbone(nn.Module):
    """Homomorphic Retro-Refocusing & Zero-Phase Polyphase-Clamped ResNet-18 Backbone.

    Preserves native 3xConv3x3 + MaxPool Stem and full-rank Stage 2..4 BasicBlocks
    for 100% homomorphic ImageNet-1K resnet18d inheritance, shrinks redundant Stage 5
    to 256 channels, defers Stage 2 Block 2 behind a t=0 identity-preserving P4->P2
    bilinear retro-foveal gate, and writes back via ZeroPhasePolyphaseClampReadout.
    """

    def __init__(
        self,
        p5_channels: int = 256,
        upsample_mode: str = "bilinear",
        readout_mode: str = "full",
    ):
        super().__init__()
        if upsample_mode not in ("bilinear", "nearest"):
            raise ValueError(f"Unsupported upsample_mode: {upsample_mode!r}")
        self.p5_channels = int(p5_channels)
        self.upsample_mode = upsample_mode
        self.readout_mode = readout_mode
        self.out_channels = (128, 256, self.p5_channels)

        self.stem = nn.Sequential(
            ConvNormLayer(3, 32, 3, 2, act="relu"),
            ConvNormLayer(32, 32, 3, 1, act="relu"),
            ConvNormLayer(32, 64, 3, 1, act="relu"),
        )
        self.pool = nn.MaxPool2d(3, 2, 1)

        # Stage 2 (P2, stride 4)
        self.p2_b0 = BasicBlock(64, 64, stride=1, shortcut=False, act="relu", variant="d")
        self.p2_b1 = BasicBlock(64, 64, stride=1, shortcut=True, act="relu", variant="d")

        # Stage 3 (P3, stride 8)
        self.p3_b0 = BasicBlock(64, 128, stride=2, shortcut=False, act="relu", variant="d")
        self.p3_b1 = BasicBlock(128, 128, stride=1, shortcut=True, act="relu", variant="d")

        # Stage 4 (P4, stride 16)
        self.p4_b0 = BasicBlock(128, 256, stride=2, shortcut=False, act="relu", variant="d")
        self.p4_b1 = BasicBlock(256, 256, stride=1, shortcut=True, act="relu", variant="d")

        # Stage 5 (P5, stride 32)
        self.p5_b0 = BasicBlock(256, self.p5_channels, stride=2, shortcut=False, act="relu", variant="d")
        self.p5_b1 = BasicBlock(self.p5_channels, self.p5_channels, stride=1, shortcut=True, act="relu", variant="d")

        # P4 -> P2 prior-preserving bilinear retro-foveal gate
        self.sem_4to2 = ConvNormLayer(256, 64, 1, 1, act=None)
        self.fovea_alpha = nn.Parameter(torch.zeros(1, 64, 1, 1))

        # P2 -> P3 zero-phase polyphase-clamped readout + zero-phase P3 -> P4 bottom-up carry
        self.readout_23 = ZeroPhasePolyphaseClampReadout(64, 128, mode=readout_mode)
        self.down_34 = ConvNormLayer(128, 256, 2, 2, act=None)
        with torch.no_grad():
            self.down_34.conv.weight.copy_(_make_haar_2x2_init(256, 128))
            self.down_34.norm.weight.fill_(0.25)
            self.down_34.norm.bias.zero_()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Pass 1: initial detail & coarse semantic overview
        h1 = self.p2_b0(self.pool(self.stem(x)))
        x1 = self.p3_b0(h1)
        u1 = self.p4_b0(x1)

        # Retro-foveation at P2 (scale by tanh(fovea_alpha) before 4x upsample by linearity)
        s4 = self.sem_4to2(u1) * torch.tanh(self.fovea_alpha)
        if self.upsample_mode == "bilinear":
            s4_up = F.interpolate(s4, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        else:
            s4_up = F.interpolate(s4, size=h1.shape[-2:], mode="nearest")

        h_mod = torch.addcmul(h1, h1, s4_up)
        h2 = self.p2_b1(h_mod)

        # Pass 2: bottom-up phase-aligned refinement
        p3 = self.p3_b1(F.relu(x1 + self.readout_23(h2), inplace=True))
        p4 = self.p4_b1(F.relu(u1 + self.down_34(p3), inplace=True))
        p5 = self.p5_b1(self.p5_b0(p4))
        return p3, p4, p5
