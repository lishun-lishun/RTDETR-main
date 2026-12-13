"""R18-D with one controlled change per variant. No pretrained model factories."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ultralytics.nn.modules.block import BasicBlock, Blocks, ConvNormLayer


class PairedStem(nn.Module):
    """A7: 32 free + 16 post-BN signed pairs. Materialize the 64 filters once at deployment."""

    def __init__(self, source):
        super().__init__()
        # Keep the same random draws as R18 for all remaining layers.
        with torch.random.fork_rng(devices=[]):
            self.conv = nn.Conv2d(32, 48, 3, padding=1, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(source.conv.weight[:48])
        self.norm = nn.BatchNorm2d(48)
        self.act = source.act

    @staticmethod
    def paired(x, dim):
        return torch.cat((x, -x.narrow(dim, 32, 16)), dim=dim)

    def forward(self, x):
        x = self.conv(x)
        if self.norm is not None:
            x = self.paired(self.norm(x), 1)
        return self.act(x)

    @torch.no_grad()
    def switch_to_deploy(self):
        if self.norm is None:
            return
        conv = nn.utils.fuse_conv_bn_eval(self.conv.eval(), self.norm.eval())
        # The negative of a normalized output also negates its folded bias.
        conv.weight = nn.Parameter(self.paired(conv.weight, 0), requires_grad=False)
        conv.bias = nn.Parameter(self.paired(conv.bias, 0), requires_grad=False)
        conv.out_channels = 64
        self.conv, self.norm = conv, None


class DirectionalConv(nn.Module):
    """A8: a full-rank change of coordinates in each spatial 3x3 kernel."""

    def __init__(self, source):
        super().__init__()
        self.conv, self.norm, self.act = source.conv, source.norm, source.act
        # Integer constants avoid EMA drift. These two orthogonal masks have squared norm 12.
        self.register_buffer("dx", torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.int8))
        with torch.no_grad():
            self.conv.weight.sub_(self.project(self.conv.weight) / 3)

    def project(self, w):
        dx = self.dx.to(dtype=w.dtype)
        return sum((w * d).sum((-2, -1), keepdim=True) * d for d in (dx, dx.T)) / 12

    def effective_weight(self):
        w = self.conv.weight
        return w if self.norm is None else w + 0.5 * self.project(w)

    def forward(self, x):
        if self.norm is None:
            return self.act(self.conv(x))
        return self.act(self.norm(F.conv2d(x, self.effective_weight(), stride=2, padding=1)))

    @torch.no_grad()
    def switch_to_deploy(self):
        if self.norm is None:
            return
        self.conv.weight.copy_(self.effective_weight())
        self.conv = nn.utils.fuse_conv_bn_eval(self.conv.eval(), self.norm.eval())
        self.norm = None
        del self.dx


class R18APyramid(nn.Module):
    """Preserve native R18 block depth, widths and initialization order; return only C3/C4/C5."""

    out_channels = (128, 256, 512)
    out_strides = (8, 16, 32)

    def __init__(self, variant):
        super().__init__()
        if variant not in ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"):
            raise ValueError(f"Unknown R18 experiment {variant!r}")
        self.variant = variant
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
        transition = self.p3.blocks[0]
        if variant == "A5":
            # Both projections have fan-in 64. Reuse the same random draws, with no pool.
            projection = transition.short.conv
            with torch.random.fork_rng(devices=[]):
                grouped = nn.Conv2d(64, 128, 2, stride=2, groups=4, bias=False)
            with torch.no_grad():
                grouped.weight.copy_(projection.conv.weight.reshape_as(grouped.weight))
            projection.conv = grouped
            transition.short = projection
        elif variant == "A6":
            transition.short.pool = nn.AvgPool2d(3, 2, 1, count_include_pad=False)
        elif variant == "A7":
            self.stem[2] = PairedStem(self.stem[2])
        elif variant == "A8":
            transition.branch2a = DirectionalConv(transition.branch2a)

    def exchange_input(self, low, x, upper):
        if self.variant == "A1":
            return x
        left = F.pixel_unshuffle(low[:, :16], 2) if self.variant in ("A2", "A4") else x[:, :64]
        right = F.pixel_shuffle(upper, 2) if self.variant in ("A3", "A4") else x[:, 64:]
        return torch.cat((left, right), 1)

    def forward(self, image):
        low = self.p2(self.stem(image))
        if self.variant in ("A1", "A2", "A3", "A4"):
            x = self.p3.blocks[0](low)
            upper = self.p4.blocks[0](x)
            # Only the residual transform sees the exchange. Preserve the whole 128-channel skip.
            v = self.exchange_input(low, x, upper)
            block = self.p3.blocks[1]
            p3 = block.act(block.branch2b(block.branch2a(v)) + x)
            p4 = self.p4.blocks[1](upper)
        else:
            p3 = self.p3(low)
            p4 = self.p4(p3)
        return p3, p4, self.p5(p4)
