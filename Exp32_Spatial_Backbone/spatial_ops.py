# -*- coding: utf-8 -*-
"""
Spatial-Fidelity Operators for `Exp32_Spatial_Backbone` (Pure PyTorch; zero Ultralytics coupling):
  1. `haar` / `inverse_haar` / `phase_code`: Orthogonal 2D Haar & 4-phase polyphase decompositions (SIPT: B1, B2)
  2. `SpatialPreservingStem`: Lossless `PixelUnshuffle(4)` 48-phase + 16-ch learned context Stem (SPS: B4, B7)
  3. `PhaseRepDown`: 3x3/s2 ConvBN + Zero-Init 2D Haar 2x2 subband branch -> single 3x3/s2 Conv2d at deploy (SPRD: B5, B6, B8, B9)

Bug-Fixed vs Raw Package:
  - `switch_to_deploy()` uses exact running-statistics folding (`fuse_conv_bn_running`) safely under `torch.no_grad()`
    without throwing `RuntimeError('Call eval() before fusion')` when Ultralytics `AutoBackend` / `BaseModel.fuse()`
    invokes `.fuse()` prior to `.eval()`, and freezes deployed parameters (`requires_grad_(False)`).
"""

from __future__ import annotations

import copy
from typing import List, Sequence

import torch
from torch import nn
from torch.nn import functional as F


def fuse_conv_bn_running(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """
    Mathematically exact Conv2d + BatchNorm2d folding using `running_mean` and `running_var`,
    safe regardless of whether `.eval()` was called before or after `.fuse()`.
    """
    fused = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    ).to(device=conv.weight.device, dtype=conv.weight.dtype)

    with torch.no_grad():
        std = torch.sqrt(bn.running_var + bn.eps)
        scale = (bn.weight / std).reshape(-1, 1, 1, 1)
        b_conv = torch.zeros_like(bn.running_mean) if conv.bias is None else conv.bias
        fused.weight.copy_(conv.weight * scale)
        fused.bias.copy_((b_conv - bn.running_mean) * (bn.weight / std) + bn.bias)
    return fused.requires_grad_(False)


def phases(x: torch.Tensor, pad_mode: str = "replicate") -> List[torch.Tensor]:
    h, w = x.shape[-2:]
    if h % 2 or w % 2:
        x = F.pad(x, (0, w % 2, 0, h % 2), mode=pad_mode)
    return [x[..., i::2, j::2] for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))]


def haar_from_phases(p: Sequence[torch.Tensor]) -> torch.Tensor:
    a, b, c, d = p
    return torch.cat(
        [
            0.5 * (a + b + c + d),
            0.5 * (a + b - c - d),
            0.5 * (a - b + c - d),
            0.5 * (a - b - c + d),
        ],
        dim=1,
    )


def haar(x: torch.Tensor) -> torch.Tensor:
    return haar_from_phases(phases(x))


def inverse_haar(z: torch.Tensor) -> torch.Tensor:
    a, b, c, d = z.chunk(4, dim=1)
    # `F.pixel_shuffle` expects channel-major ordering of the four 2x2 sub-phases.
    p = torch.stack(
        [
            0.5 * (a + b + c + d),
            0.5 * (a + b - c - d),
            0.5 * (a - b + c - d),
            0.5 * (a - b - c + d),
        ],
        dim=2,
    )
    return F.pixel_shuffle(p.flatten(1, 2), 2)


def phase_code(p: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.stack(list(p), dim=2).flatten(1, 2)


class SpatialPreservingStem(nn.Module):
    """Raw RGB phases (`PixelUnshuffle(4)` -> 48ch) + learned 3x3 context (`16ch`) -> fixed `64ch` @ `1/4` resolution."""

    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(
            nn.Conv2d(48, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        nn.init.kaiming_normal_(self.context[0].weight, mode="fan_out", nonlinearity="relu")
        self.deployed = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        if h % 4 or w % 4:
            x = F.pad(x, (0, (-w) % 4, 0, (-h) % 4), mode="replicate")
        z = F.pixel_unshuffle(x, 4)
        return torch.cat((z, self.context(z)), dim=1)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.deployed:
            return
        fused_conv = fuse_conv_bn_running(self.context[0], self.context[1])
        self.context = nn.Sequential(fused_conv, self.context[2])
        self.deployed = True

    def fuse(self) -> "SpatialPreservingStem":
        self.switch_to_deploy()
        return self


class PhaseRepDown(nn.Module):
    """
    Structural Phase-Reparameterized Downsampling (`SPRD`):
      - Training: `BN(K_{3x3, s=2, p=1}(X)) + BN_zero(W_{1x1}(Haar_2(ZeroPadOdd(X))))` (no inner activation).
      - The `2x2` Haar support aligns exactly with indices `[1:3, 1:3]` of a `3x3, stride=2, padding=1` kernel;
        zero-padding odd bottom/right boundaries matches `Conv2d(..., padding=1, padding_mode='zeros')` on odd & even sizes!
      - Deploy (`switch_to_deploy()`): Contracts `W_{1x1}` with the 4 Haar bases into `[1:3, 1:3]` of the fused `3x3/s2`
        `Conv2d` (`FP64` error `< 1e-12` on both even and odd spatial dimensions), leaving 0 extra deploy layers/params!
    """

    def __init__(self, conv: nn.Conv2d, bn: nn.BatchNorm2d):
        super().__init__()
        assert conv.kernel_size == (3, 3) and conv.stride == (2, 2) and conv.padding == (1, 1)
        assert conv.groups == 1 and conv.dilation == (1, 1) and conv.padding_mode == "zeros"
        self.main = copy.deepcopy(conv)
        self.main_bn = copy.deepcopy(bn)
        self.phase_proj = nn.Conv2d(4 * conv.in_channels, conv.out_channels, kernel_size=1, bias=False)
        self.phase_bn = nn.BatchNorm2d(conv.out_channels, eps=bn.eps, momentum=bn.momentum)
        nn.init.kaiming_normal_(self.phase_proj.weight, mode="fan_out", nonlinearity="linear")
        nn.init.zeros_(self.phase_bn.weight)
        nn.init.zeros_(self.phase_bn.bias)
        self.to(device=conv.weight.device, dtype=conv.weight.dtype)
        self.deployed = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deployed:
            return self.conv(x)
        return self.main_bn(self.main(x)) + self.phase_bn(
            self.phase_proj(haar_from_phases(phases(x, pad_mode="constant")))
        )

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.deployed:
            return
        c = fuse_conv_bn_running(self.main, self.main_bn)
        p = fuse_conv_bn_running(self.phase_proj, self.phase_bn)
        w = p.weight[:, :, 0, 0].reshape(c.out_channels, 4, c.in_channels)
        basis = (
            w.new_tensor(
                [
                    [1.0, 1.0, 1.0, 1.0],
                    [1.0, 1.0, -1.0, -1.0],
                    [1.0, -1.0, 1.0, -1.0],
                    [1.0, -1.0, -1.0, 1.0],
                ]
            )
            * 0.5
        )
        k = torch.einsum("obc,bs->ocs", w, basis).reshape(c.out_channels, c.in_channels, 2, 2)
        c.weight[:, :, 1:3, 1:3].add_(k)
        c.bias.add_(p.bias)
        self.conv = c.requires_grad_(False)
        del self.main, self.main_bn, self.phase_proj, self.phase_bn
        self.deployed = True

    def fuse(self) -> "PhaseRepDown":
        self.switch_to_deploy()
        return self
