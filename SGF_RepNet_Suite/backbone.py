"""Shared trunk. Variants differ only in how P2 contributes to the output P3."""
import torch
from torch import nn
import torch.nn.functional as F

from UAV_Q2_8Backbones_Suite.q2_backbones import (
    FusableConvBNAct, PretrainedTrimmedHRStem, RepConv3x3, _load_hrnet_sd_safe,
)

from . import SGF_VARIANTS


class HaarFold(nn.Module):
    """A block Haar transform followed by linear mixing, fused for deployment."""

    def __init__(self, channels, out_channels):
        super().__init__()
        self.channels = channels
        basis = torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1],
                              [1, 1, -1, -1], [1, -1, -1, 1]]) * 0.5
        self.register_buffer("basis", basis)
        self.mix = nn.Conv2d(channels * 4, out_channels, 1, bias=False)
        self.deploy_conv = None

    def forward(self, x):
        if self.deploy_conv is not None:
            return self.deploy_conv(x)
        kernels = self.basis.reshape(4, 1, 2, 2).repeat(self.channels, 1, 1, 1)
        return self.mix(F.conv2d(x, kernels, stride=2, groups=self.channels))

    @torch.no_grad()
    def switch_to_deploy(self):
        if self.deploy_conv is not None:
            return
        weights = self.mix.weight.flatten(1).reshape(self.mix.out_channels, self.channels, 4)
        conv = nn.Conv2d(self.channels, self.mix.out_channels, 2, stride=2, bias=False).to(weights)
        conv.weight.copy_((weights @ self.basis).reshape_as(conv.weight))
        self.deploy_conv = conv
        del self.mix


class TileFold(nn.Module):
    """Pack selected P2 tiles, refine them as one dense batch, then scatter into P3."""

    def __init__(self, width):
        super().__init__()
        self.score = nn.Conv2d(width, 1, 1)
        self.refine = nn.Sequential(RepConv3x3(18, 18), HaarFold(18, width))

    def forward(self, p2, p3):
        b, c, h, w = p2.shape
        tile = 8
        rows, cols = (h + tile - 1) // tile, (w + tile - 1) // tile
        logits = F.avg_pool2d(self.score(p3), 4, 4, ceil_mode=True).flatten(1)
        values, idx = logits.topk(max(1, rows * cols // 4), dim=1)
        padded = F.pad(p2, (0, cols * tile - w, 0, rows * tile - h))
        grid = padded.unfold(2, tile, tile).unfold(3, tile, tile).permute(0, 2, 3, 1, 4, 5)
        batch = torch.arange(b, device=p2.device)[:, None]
        selected = grid[batch, idx // cols, idx % cols].reshape(-1, c, tile, tile)
        updates = self.refine(selected).reshape(b, idx.shape[1], -1, 4, 4)
        updates = updates * values.sigmoid()[:, :, None, None, None]
        out = p3.new_zeros(b, rows, cols, p3.shape[1], 4, 4)
        out[batch, idx // cols, idx % cols] = updates
        return out.permute(0, 3, 1, 4, 2, 5).reshape(b, -1, rows * 4, cols * 4)[:, :, :p3.shape[2], :p3.shape[3]]


class PhaseMix(nn.Module):
    """A dense 3x3 on four phases plus a train-only phase-difference branch."""

    def __init__(self, channels, width):
        super().__init__()
        self.dense = nn.Conv2d(4 * channels, width, 3, padding=1)
        self.difference = nn.Conv2d(4 * channels, width, 1, bias=False)

    def forward(self, detail):
        if detail.shape[-1] % 2 or detail.shape[-2] % 2:
            detail = F.pad(detail, (0, detail.shape[-1] % 2, 0, detail.shape[-2] % 2))
        phases = F.pixel_unshuffle(detail, 2)
        out = self.dense(phases)
        if self.difference is not None:
            grouped = phases.unflatten(1, (-1, 4))
            out = out + self.difference((grouped - grouped.mean(2, keepdim=True)).flatten(1, 2))
        return F.relu(out)

    @torch.no_grad()
    def switch_to_deploy(self):
        if self.difference is not None:
            weights = self.difference.weight[:, :, 0, 0].unflatten(1, (-1, 4))
            self.dense.weight[:, :, 1, 1].add_((weights - weights.mean(2, keepdim=True)).flatten(1, 2))
            self.difference = None


class HGDetailReturn(nn.Module):
    """Keep native HGNet stages; add a gated P2 residual only at the P3 output."""

    def __init__(self, encoder, channels, reductions):
        super().__init__()
        self.encoder = encoder
        self.i2, self.i3, self.i4 = [reductions.index(s) for s in (4, 8, 16)]
        self.gate = nn.Conv2d(channels[self.i4], 1, 1)
        self.fold = HaarFold(channels[self.i2], channels[self.i3])
        self.gain = nn.Parameter(torch.tensor(0.05))

    def forward(self, x):
        levels = list(self.encoder(x))
        detail = levels[self.i2]
        gate = F.interpolate(self.gate(levels[self.i4]), size=detail.shape[-2:], mode="nearest").sigmoid()
        levels[self.i3] = levels[self.i3] + self.gain * self.fold(detail * gate)
        return levels


class SGFBackbone(nn.Module):
    output_channels = (128, 256, 512)

    def __init__(self, variant, pretrained=False):
        super().__init__()
        if variant not in SGF_VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.stem = PretrainedTrimmedHRStem()
        if variant == "phase":
            self.stem.trans_p3 = nn.Identity()
            self.p3 = nn.Sequential(PhaseMix(18, 80), RepConv3x3(80, 80))
        else:
            self.p3 = nn.Sequential(RepConv3x3(36, 80), RepConv3x3(80, 80))
        self.p4 = nn.Sequential(RepConv3x3(80, 144, 2), RepConv3x3(144, 144))
        self.p5 = nn.Sequential(RepConv3x3(144, 192, 2), RepConv3x3(192, 192))
        self.exits = nn.ModuleList(FusableConvBNAct(c, out, k=1) for c, out in
                                   zip((80, 144, 192), self.output_channels))
        self.fold = HaarFold(18, 80) if variant in ("s1", "s2", "shrink") else None
        if variant == "s2":
            self.gate3 = nn.Conv2d(80, 1, 1)
            self.gate4 = nn.Conv2d(144, 1, 1)
            for gate in (self.gate3, self.gate4):
                nn.init.zeros_(gate.weight)
                nn.init.zeros_(gate.bias)
        elif variant == "shrink":
            self.log_threshold = nn.Parameter(torch.full((1, 18, 1, 1), -4.0))
        elif variant == "tiles":
            self.tiles = TileFold(80)
        if pretrained:
            state, path = _load_hrnet_sd_safe(True, None)
            count = self.stem.load_from_hrnet_sd(state)
            if not count:
                raise RuntimeError(f"No stem weights matched {path}")

    def forward(self, x):
        detail, coarse = self.stem(x)
        p3 = self.p3(detail if self.variant == "phase" else coarse)
        p4 = self.p4(p3)
        p5 = self.p5(p4)
        if self.variant == "s2":
            scores = self.gate3(p3) + F.interpolate(self.gate4(p4), size=p3.shape[-2:], mode="nearest")
            detail = detail * (2 * F.interpolate(scores, size=detail.shape[-2:], mode="nearest").sigmoid())
        elif self.variant == "shrink":
            residual = detail - F.avg_pool2d(detail, 3, 1, 1, count_include_pad=False)
            detail = residual.sign() * F.relu(residual.abs() - F.softplus(self.log_threshold))
        if self.fold is not None:
            # Match the stride-2 trunk's ceil rounding for odd feature grids.
            if detail.shape[-1] % 2 or detail.shape[-2] % 2:
                detail = F.pad(detail, (0, detail.shape[-1] % 2, 0, detail.shape[-2] % 2))
            p3 = p3 + self.fold(detail)
        elif self.variant == "tiles":
            p3 = p3 + self.tiles(detail, p3)
        return tuple(proj(feat) for proj, feat in zip(self.exits, (p3, p4, p5)))
