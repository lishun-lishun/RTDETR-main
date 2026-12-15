"""Innovation 2: Decoupled Sub-Grid Phase-Protected & Anisotropic Deconvolution Neck (DPAD-Neck)."""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.block import RepC3
from ultralytics.nn.modules.conv import Conv


def _fuse_conv_and_bn_fp64(
    weight: torch.Tensor,
    bn: nn.BatchNorm2d,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fuse Conv2d weight (no bias) and BatchNorm2d in FP64."""
    w = weight.detach().to(torch.float64)
    gamma = bn.weight.detach().to(torch.float64)
    beta = bn.bias.detach().to(torch.float64)
    mean = bn.running_mean.detach().to(torch.float64)
    var = bn.running_var.detach().to(torch.float64)
    scale = gamma / torch.sqrt(var + float(bn.eps))
    w_fused = w * scale.view(-1, 1, 1, 1)
    b_fused = beta - mean * scale
    return w_fused, b_fused


def _make_aniso_kernels() -> Tuple[torch.Tensor, torch.Tensor]:
    """2nd-order directional sharpening kernels (zero sum, zero 1st moment)."""
    k_xx = torch.tensor(
        [[[
            [0.0, 0.0, 0.0],
            [-0.5, 1.0, -0.5],
            [0.0, 0.0, 0.0],
        ]]],
        dtype=torch.float32,
    )
    k_yy = torch.tensor(
        [[[
            [0.0, -0.5, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -0.5, 0.0],
        ]]],
        dtype=torch.float32,
    )
    return k_xx, k_yy


def _make_iso_cdc_kernel() -> torch.Tensor:
    """Isotropic 3x3 zero-DC center-difference kernel (for C4 control)."""
    k = torch.full((1, 1, 3, 3), -1.0 / 8.0, dtype=torch.float32)
    k[:, :, 1, 1] = 1.0
    return k


class AnisoDeconvRepBlock(nn.Module):
    """Collapsible 2nd-order anisotropic Wiener-Mach curvature deconvolution block.

    Fuses 3x3, 1x1, horizontal 2nd-order D_xx, and vertical 2nd-order D_yy branches
    into a single standard 3x3 Conv2d + SiLU at deploy time.
    """

    def __init__(self, c: int = 128, mode: str = "aniso2nd"):
        super().__init__()
        if mode not in ("aniso2nd", "iso_cdc", "plain_rep"):
            raise ValueError(f"Unsupported deconv mode: {mode!r}")
        self.c = int(c)
        self.mode = mode
        self.deployed = False

        self.conv3 = nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(c)
        self.conv1 = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(c)

        if mode == "aniso2nd":
            k_xx, k_yy = _make_aniso_kernels()
            self.register_buffer("k_xx", k_xx)
            self.register_buffer("k_yy", k_yy)
            self.mix_xx = nn.Parameter(torch.empty(c, c, 1, 1))
            self.bn_xx = nn.BatchNorm2d(c)
            self.mix_yy = nn.Parameter(torch.empty(c, c, 1, 1))
            self.bn_yy = nn.BatchNorm2d(c)
            with torch.no_grad():
                nn.init.kaiming_normal_(self.mix_xx, mode="fan_out", nonlinearity="relu")
                nn.init.kaiming_normal_(self.mix_yy, mode="fan_out", nonlinearity="relu")
                self.bn_xx.weight.fill_(0.15)
                self.bn_xx.bias.zero_()
                self.bn_yy.weight.fill_(0.15)
                self.bn_yy.bias.zero_()
        elif mode == "iso_cdc":
            self.register_buffer("k_cdc", _make_iso_cdc_kernel())
            self.mix_cdc = nn.Parameter(torch.empty(c, c, 1, 1))
            self.bn_cdc = nn.BatchNorm2d(c)
            with torch.no_grad():
                nn.init.kaiming_normal_(self.mix_cdc, mode="fan_out", nonlinearity="relu")
                self.bn_cdc.weight.fill_(0.15)
                self.bn_cdc.bias.zero_()

        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deployed:
            return self.act(self.reparam_conv(x))

        out = self.bn3(self.conv3(x)) + self.bn1(self.conv1(x))
        if self.mode == "aniso2nd":
            w_xx = self.mix_xx * self.k_xx.to(dtype=self.mix_xx.dtype)
            w_yy = self.mix_yy * self.k_yy.to(dtype=self.mix_yy.dtype)
            out = out + self.bn_xx(F.conv2d(x, w_xx, bias=None, stride=1, padding=1))
            out = out + self.bn_yy(F.conv2d(x, w_yy, bias=None, stride=1, padding=1))
        elif self.mode == "iso_cdc":
            w_cdc = self.mix_cdc * self.k_cdc.to(dtype=self.mix_cdc.dtype)
            out = out + self.bn_cdc(F.conv2d(x, w_cdc, bias=None, stride=1, padding=1))
        return self.act(out)

    def switch_to_deploy(self) -> None:
        if self.deployed:
            return
        dtype = self.conv3.weight.dtype
        device = self.conv3.weight.device

        w_total, b_total = _fuse_conv_and_bn_fp64(self.conv3.weight, self.bn3)
        w1_f, b1_f = _fuse_conv_and_bn_fp64(self.conv1.weight, self.bn1)
        w_total[:, :, 1:2, 1:2] += w1_f
        b_total += b1_f

        if self.mode == "aniso2nd":
            w_xx_raw = self.mix_xx.detach().to(torch.float64) * self.k_xx.detach().to(torch.float64)
            w_xx_f, b_xx_f = _fuse_conv_and_bn_fp64(w_xx_raw, self.bn_xx)
            w_yy_raw = self.mix_yy.detach().to(torch.float64) * self.k_yy.detach().to(torch.float64)
            w_yy_f, b_yy_f = _fuse_conv_and_bn_fp64(w_yy_raw, self.bn_yy)
            w_total += w_xx_f + w_yy_f
            b_total += b_xx_f + b_yy_f
        elif self.mode == "iso_cdc":
            w_cdc_raw = self.mix_cdc.detach().to(torch.float64) * self.k_cdc.detach().to(torch.float64)
            w_cdc_f, b_cdc_f = _fuse_conv_and_bn_fp64(w_cdc_raw, self.bn_cdc)
            w_total += w_cdc_f
            b_total += b_cdc_f

        reparam = nn.Conv2d(self.c, self.c, kernel_size=3, stride=1, padding=1, bias=True, device=device, dtype=dtype)
        with torch.no_grad():
            reparam.weight.copy_(w_total.to(dtype))
            reparam.bias.copy_(b_total.to(dtype))
        self.reparam_conv = reparam

        for attr in (
            "conv3", "bn3", "conv1", "bn1",
            "k_xx", "k_yy", "mix_xx", "bn_xx", "mix_yy", "bn_yy",
            "k_cdc", "mix_cdc", "bn_cdc",
        ):
            if hasattr(self, attr):
                delattr(self, attr)
        self.deployed = True


class AnisoDeconvStage(nn.Module):
    """Lightweight RepC3-like stage using AnisoDeconvRepBlock without Concat bloat."""

    def __init__(self, c_in: int, c_out: int, c_mid: int = 128, n: int = 2, mode: str = "aniso2nd"):
        super().__init__()
        self.cv1 = Conv(c_in, c_mid, 1, 1)
        self.cv2 = Conv(c_in, c_mid, 1, 1)
        self.m = nn.Sequential(*(AnisoDeconvRepBlock(c_mid, mode=mode) for _ in range(n)))
        self.cv3 = Conv(c_mid, c_out, 1, 1) if c_mid != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))


class DPADNeck(nn.Module):
    """Decoupled Sub-Grid Phase-Protected & Anisotropic Deconvolution Neck.

    Expects inputs [P3, P4, AIFI_P5] and outputs (F3, F4, F5) each with out_ch=256 channels.
    - Eliminates 512ch Concat memory bottlenecks via pre-upsample 128ch projections.
    - Splits F3 into a zero-3x3 phase-protected geometric stream (f3_geo, 128ch) and
      a 2nd-order anisotropic deconvolution context stream (f3_ctx, 128ch).
    - Decouples PAN bottom-up path so it reads ONLY f3_ctx (when pan_decoupled=True).
    """

    def __init__(
        self,
        in_channels: List[int] | Tuple[int, ...],
        out_ch: int = 256,
        mid_ch: int = 128,
        n_blocks: int = 2,
        drop_prob: float = 0.15,
        num_drop_groups: int = 4,
        pan_decoupled: bool = True,
        deconv_mode: str = "aniso2nd",
    ):
        super().__init__()
        if len(in_channels) != 3:
            raise ValueError(f"DPADNeck expects 3 input scales [P3, P4, AIFI_P5], got {in_channels}")
        c3, c4, c5 = (int(c) for c in in_channels)
        self.out_ch = int(out_ch)
        self.mid_ch = int(mid_ch)
        if self.out_ch != 2 * self.mid_ch:
            raise ValueError(f"Expected out_ch == 2 * mid_ch, got {out_ch} vs {mid_ch}")
        if self.mid_ch % int(num_drop_groups) != 0:
            raise ValueError(f"mid_ch={mid_ch} must be divisible by num_drop_groups={num_drop_groups}")

        self.drop_prob = float(drop_prob)
        self.num_drop_groups = int(num_drop_groups)
        self.pan_decoupled = bool(pan_decoupled)

        # Compact variance-calibrated projections (signed linear projections on P3/P4)
        self.proj3 = Conv(c3, self.mid_ch, 1, 1, act=False)
        self.proj4 = Conv(c4, self.mid_ch, 1, 1, act=False)
        self.lat5 = Conv(c5, self.mid_ch, 1, 1, act=True)

        # Top-down P5 -> P4
        self.fpn4 = AnisoDeconvStage(self.mid_ch, self.mid_ch, c_mid=self.mid_ch, n=n_blocks, mode=deconv_mode)

        # Top-down P4 -> P3 orthogonal geometry-context split
        self.gate_proj = Conv(self.mid_ch, self.mid_ch, 1, 1, act=False)
        self.geo_beta = nn.Parameter(torch.full((1, self.mid_ch, 1, 1), 0.5))
        self.fpn3_ctx = AnisoDeconvStage(self.mid_ch, self.mid_ch, c_mid=self.mid_ch, n=n_blocks, mode=deconv_mode)

        # Readout-PAN isolation
        if self.pan_decoupled:
            self.down34 = Conv(self.mid_ch, self.mid_ch, 3, 2)
        else:
            self.down34_coupled = Conv(self.out_ch, self.mid_ch, 3, 2)
        self.pan4 = RepC3(self.mid_ch, self.out_ch, n=n_blocks, e=0.5)
        self.down45 = Conv(self.out_ch, self.mid_ch, 3, 2)
        self.pan5 = RepC3(self.mid_ch, self.out_ch, n=n_blocks, e=0.5)

    def forward(self, x: List[torch.Tensor] | Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p3, p4, p5 = x
        z3 = self.proj3(p3)
        z4 = self.proj4(p4)
        y5 = self.lat5(p5)

        y5_up = F.interpolate(y5, size=z4.shape[-2:], mode="bilinear", align_corners=False)
        y4 = self.fpn4(z4 + y5_up)

        # Coarse semantic gate computed on 40x40 before upsampling
        g4_raw = self.gate_proj(y4)
        g43_centered = torch.sigmoid(F.interpolate(g4_raw, size=z3.shape[-2:], mode="bilinear", align_corners=False)) - 0.5
        y4_up = F.interpolate(y4, size=z3.shape[-2:], mode="bilinear", align_corners=False)

        if self.training and self.drop_prob > 0.0:
            bs = z3.shape[0]
            group_keep = (
                torch.rand((bs, self.num_drop_groups, 1, 1), device=z3.device) >= self.drop_prob
            ).to(z3.dtype)
            keep = group_keep.repeat_interleave(self.mid_ch // self.num_drop_groups, dim=1)
            scale_mask = keep / (1.0 - self.drop_prob)
            g43_eff = g43_centered * keep
            y4_up_eff = y4_up * scale_mask
        else:
            g43_eff = g43_centered
            y4_up_eff = y4_up

        # Subspace 1: Zero-3x3 phase-protected geometric stream
        f3_geo = torch.addcmul(z3, z3, g43_eff * torch.tanh(self.geo_beta))
        # Subspace 2: 2nd-order anisotropic deconvolution context stream
        f3_ctx = self.fpn3_ctx(z3 + y4_up_eff)
        f3 = torch.cat((f3_geo, f3_ctx), dim=1)

        # Readout-PAN structural & gradient isolation
        pan_in3 = self.down34(f3_ctx) if self.pan_decoupled else self.down34_coupled(f3)
        f4 = self.pan4(y4 + pan_in3)
        f5 = self.pan5(y5 + self.down45(f4))
        return f3, f4, f5
