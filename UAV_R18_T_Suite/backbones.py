"""R18-scale, scratch-only feature pyramids. All cross-scale edges live inside the backbone."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ultralytics.nn.modules.block import BasicBlock, ConvNormLayer


def _stem():
    return nn.Sequential(ConvNormLayer(3, 32, 3, 2, act="relu"),
                         ConvNormLayer(32, 32, 3, 1, act="relu"),
                         ConvNormLayer(32, 64, 3, 1, act="relu"))


def _down(cin, cout):
    return BasicBlock(cin, cout, stride=2, shortcut=False)


def _same(c):
    return BasicBlock(c, c, stride=1, shortcut=True)


def _last(cin=256):
    return nn.Sequential(_down(cin, 512), _same(512))


def _up(cin, cout, factor=2):
    # The projection and its BN stay on the small grid.
    return nn.Sequential(ConvNormLayer(cin, cout, 1, 1), nn.Upsample(scale_factor=factor, mode="nearest"))


class _SingleResidual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.mix = ConvNormLayer(c, c, 3, 1)

    def forward(self, x):
        return F.relu(x + self.mix(x))


class _DepthTransition(nn.Module):
    """Two independent samplers, then full-width channel mixing."""

    def __init__(self, c):
        super().__init__()
        self.early = ConvNormLayer(c, c, 3, 2)
        self.late = ConvNormLayer(c, c, 3, 2)
        self.mix = _SingleResidual(2 * c)

    def forward(self, early, late):
        return self.mix(torch.cat((self.early(early), self.late(late)), dim=1))


class _DetailResidual(BasicBlock):
    """Process only zero-mean offsets inside the transform. Preserve the full identity."""

    def __init__(self, c):
        super().__init__(c, c, stride=1, shortcut=True)

    def forward(self, x, detail):
        return self.act(x + self.branch2b(self.branch2a(detail)))


class R18TPyramid(nn.Module):
    """Three output grids at strides 8/16/32. Channel layout matches native RT-DETR R18."""

    out_channels = (128, 256, 512)
    out_strides = (8, 16, 32)
    exchange_variants = ("T4", "T4_none", "T4_up", "T4_down")

    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        stem = _stem()
        pool = nn.MaxPool2d(3, 2, 1)
        first = BasicBlock(64, 64, stride=1, shortcut=False)
        if variant == "T6":
            self.stem = stem
            self.h0 = nn.Sequential(pool, first)
        else:
            self.h0 = nn.Sequential(stem, pool, first)

        # Match R18's P2 block depth unless the second block is deferred or reallocated.
        if variant in ("T2", "T3", "T5", "T8"):
            self.r2 = _same(64)
        self.d3 = _down(64, 128)

        if variant == "T1":
            self.d4 = _down(128, 256)
            self.up42 = _up(256, 64, 4)
            self.r2 = _same(64)
            self.down23 = ConvNormLayer(64, 128, 3, 2)
            self.r3 = _same(128)
            self.down34 = ConvNormLayer(128, 256, 3, 2)
            self.r4 = _same(256)
            self.f5 = _last()
        elif variant == "T2":
            self.d4 = _down(128, 256)
            self.f5 = _last()
            self.up54 = _up(512, 256)
            self.r4 = _same(256)
            self.up43 = _up(256, 128)
            self.r3 = _same(128)
        elif variant == "T3":
            self.plane = nn.Sequential(ConvNormLayer(128, 256, 2, 2, padding=0, act="relu"),
                                       _same(256), _same(256), _same(256))
            self.readout = nn.Sequential(ConvNormLayer(256, 512, 1, 1), nn.PixelShuffle(2))
            self.f5 = _last()
        elif variant in self.exchange_variants:
            self.y3 = _same(128)
            self.d4 = _down(128, 256)
            self.r4 = _same(256)
            self.r3 = _same(128)
            self.f5 = _last()
            # Same seed gives identical common weights, even for a one-edge control.
            up, down = _up(256, 128), ConvNormLayer(128, 256, 3, 2)
            self.up43 = up if variant in ("T4", "T4_up") else None
            self.down34 = down if variant in ("T4", "T4_down") else None
        elif variant == "T5":
            self.r3 = _same(128)
            self.to4 = _DepthTransition(128)
            self.r4 = _same(256)
            self.to5 = _DepthTransition(256)
            self.r5 = _same(512)
        elif variant == "T6":
            self.r3 = _same(128)
            self.bypass = ConvNormLayer(64, 128, 5, 4, padding=2, act="relu")
            self.d4 = _down(128, 256)
            self.down34 = ConvNormLayer(128, 256, 3, 2)
            self.r4 = _same(256)
            self.f5 = _last()
        elif variant == "T7":
            self.r3 = nn.Sequential(_same(128), _same(128))
            self.to4 = nn.Sequential(ConvNormLayer(64, 256, 5, 4, padding=2, act="relu"),
                                     _same(256), _same(256))
            self.to5 = nn.Sequential(nn.AvgPool2d(7, 4, padding=3, count_include_pad=False),
                                     _last(64))
        elif variant == "T8":
            self.r3 = _DetailResidual(128)
            # Means are already on the destination grid. Do not reduce twice.
            self.d4 = BasicBlock(128, 256, stride=1, shortcut=False)
            self.r4 = _DetailResidual(256)
            self.f5 = nn.Sequential(BasicBlock(256, 512, stride=1, shortcut=False), _same(512))
        else:
            raise ValueError(f"Unknown topology {variant!r}")

    @staticmethod
    def split_detail(x):
        mean = F.avg_pool2d(x, 2, 2)
        return mean, x - F.interpolate(mean, scale_factor=2, mode="nearest")

    def forward(self, image):
        variant = self.variant
        if variant == "T6":
            before_pool = self.stem(image)
            q = self.bypass(before_pool)
            p3 = self.r3(self.d3(self.h0(before_pool)))
            p4 = self.r4(F.relu(self.d4(q) + self.down34(p3)))
            return p3, p4, self.f5(p4)

        h = self.h0(image)
        if variant == "T1":
            x = self.d3(h)
            u = self.d4(x)
            b = self.r2(F.relu(h + self.up42(u)))
            p3 = self.r3(F.relu(x + self.down23(b)))
            p4 = self.r4(F.relu(u + self.down34(p3)))
            return p3, p4, self.f5(p4)
        if variant in self.exchange_variants:
            x = self.d3(h)
            y, v = self.y3(x), self.r4(self.d4(x))
            # Both edges read pre-exchange tensors. Never overwrite y or v in-place.
            p3 = self.r3(F.relu(y + self.up43(v)) if self.up43 is not None else y)
            p4 = F.relu(v + self.down34(y)) if self.down34 is not None else v
            return p3, p4, self.f5(p4)
        if variant == "T7":
            return self.r3(self.d3(h)), self.to4(h), self.to5(h)

        x = self.d3(self.r2(h))
        if variant == "T2":
            u = self.d4(x)
            p5 = self.f5(u)
            p4 = self.r4(F.relu(u + self.up54(p5)))
            p3 = self.r3(F.relu(x + self.up43(p4)))
            return p3, p4, p5
        if variant == "T3":
            p4 = self.plane(x)
            return F.relu(x + self.readout(p4)), p4, self.f5(p4)
        if variant == "T5":
            p3 = self.r3(x)
            v = self.to4(x, p3)
            p4 = self.r4(v)
            return p3, p4, self.r5(self.to5(v, p4))

        # T8: neither coarse-scale branch can read the post-detail residuals.
        low3, high3 = self.split_detail(x)
        p3 = self.r3(x, high3)
        u = self.d4(low3)
        low4, high4 = self.split_detail(u)
        return p3, self.r4(u, high4), self.f5(low4)
