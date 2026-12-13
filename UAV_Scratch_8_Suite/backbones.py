"""Randomly initialized stride-8/16/32 backbones. No weight loaders or external backbone factories."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def _fold(conv, bn, weight, gain=1.0):
    """Materialize a constrained kernel and its frozen affine transform once."""
    conv.weight.copy_(weight)
    conv = nn.utils.fuse_conv_bn_eval(conv, bn)
    if gain != 1:
        conv.weight.mul_(gain)
        conv.bias.mul_(gain)
    return conv


class Layer(nn.Module):
    def __init__(self, cin, cout, kernel=3, stride=1, *, relu=True, gain=1.0, constraint=None):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, kernel, stride, (kernel - 1) // 2, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.relu, self.gain, self.constraint = relu, gain, constraint

    def effective_weight(self):
        w = self.conv.weight
        if self.constraint == "quadrants":
            # Each of the four 2x2 quadrants of the 4x4 skip rejects its own DC component.
            q = w.reshape(*w.shape[:2], 2, 2, 2, 2)
            return (q - q.mean((3, 5), keepdim=True)).reshape_as(w)
        if self.constraint == "rows_columns":
            free, k = w.split((96, 32))
            k = k - k.mean(-1, keepdim=True)
            k = k - k.mean(-2, keepdim=True)
            return torch.cat((free, k), 0)
        return w

    def forward(self, x):
        if self.constraint is None:
            y = self.conv(x)
        else:
            y = F.conv2d(x, self.effective_weight(), stride=self.conv.stride, padding=self.conv.padding)
        if self.bn is not None:
            y = self.bn(y)
            if self.gain != 1:
                y = y * self.gain
        return F.relu(y, inplace=True) if self.relu else y

    @torch.no_grad()
    def switch_to_deploy(self):
        if self.bn is not None:
            self.conv = _fold(self.conv, self.bn, self.effective_weight(), self.gain)
            self.bn = self.constraint = None
            self.gain = 1.


class Residual(nn.Module):
    def __init__(self, channels, hidden=None, signed=False):
        super().__init__()
        hidden = hidden or channels
        self.a = Layer(channels, hidden)
        self.b = Layer(hidden, channels, relu=False, gain=0.2 if signed else 1.)
        self.signed = signed

    def forward(self, x):
        y = x + self.b(self.a(x))
        return y if self.signed else F.relu(y, inplace=True)


def blocks(c, count, hidden=None, signed=False):
    return nn.Sequential(*(Residual(c, hidden, signed) for _ in range(count)))


class IsoFold(nn.Module):
    """Z2. Cayley transform of a real skew matrix on each 32x2x2 patch. No BN or ReLU."""
    def __init__(self):
        super().__init__()
        self.raw = nn.Parameter(torch.empty(128, 128))
        nn.init.kaiming_uniform_(self.raw, a=math.sqrt(5))
        self.conv = None

    def matrix(self):
        skew = self.raw - self.raw.T
        eye = torch.eye(128, device=skew.device, dtype=skew.dtype)
        return torch.linalg.solve(eye + skew, eye - skew)

    def forward(self, x):
        if self.conv is not None:
            return self.conv(x)
        return F.conv2d(x, self.matrix().reshape(128, 32, 2, 2), stride=2)

    @torch.no_grad()
    def switch_to_deploy(self):
        if self.conv is None:
            self.conv = nn.Conv2d(32, 128, 2, 2, bias=False).to(self.raw).eval()
            self.conv.weight.copy_(self.matrix().reshape_as(self.conv.weight))
            del self.raw


class ScaleKernel(nn.Module):
    """Z4. A single shared spatial parameter with two independent DC responses and BN states."""
    def __init__(self):
        super().__init__()
        self.spatial = nn.Parameter(torch.empty(128, 128, 3, 3))
        nn.init.kaiming_uniform_(self.spatial, a=math.sqrt(5))
        self.dc = nn.Parameter(torch.empty(2, 128, 128, 1, 1))
        nn.init.uniform_(self.dc, -1 / math.sqrt(128), 1 / math.sqrt(128))
        self.norms = nn.ModuleList(nn.BatchNorm2d(128) for _ in range(2))
        self.convs = None

    def kernel(self, scale):
        return self.spatial - self.spatial.mean((-2, -1), keepdim=True) + self.dc[scale] / 9

    def forward(self, x, scale):
        if self.convs is not None:
            return self.convs[scale](x)
        return self.norms[scale](F.conv2d(x, self.kernel(scale), padding=1))

    @torch.no_grad()
    def switch_to_deploy(self):
        if self.convs is None:
            self.convs = nn.ModuleList(
                _fold(nn.Conv2d(128, 128, 3, padding=1, bias=False).to(self.spatial).eval(), norm, self.kernel(i))
                for i, norm in enumerate(self.norms)
            )
            del self.spatial, self.dc, self.norms


class ScratchPyramid(nn.Module):
    """All internal exit projections belong to the backbone. The detector sees the exact R18 interface."""
    out_channels = (128, 256, 512)
    out_strides = (8, 16, 32)

    def __init__(self, variant):
        super().__init__()
        if variant not in {"compact", "bridge", "iso", "null", "share", "dual", "plain"}:
            raise ValueError(f"Unknown scratch variant: {variant}")
        self.variant = variant
        self.stem = Layer(3, 32, stride=2)
        if variant == "dual":
            self.stem = nn.Sequential(self.stem, Layer(32, 32))
            self.p2 = nn.Sequential(Layer(32, 64, stride=2), blocks(64, 1))
            self.entries = nn.ModuleList(Layer(a, b, stride=2) for a, b in ((64, 64), (64, 128), (128, 256)))
            self.stages = nn.ModuleList([blocks(64, 3, 128), blocks(128, 2, 192), blocks(256, 1)])
            return
        if variant == "share":
            self.p2 = nn.Sequential(Layer(32, 64, stride=2), blocks(64, 1))
            self.down3 = Layer(64, 128, stride=2)
            self.down4 = Layer(128, 128, stride=2)
            self.shared = nn.ModuleList(ScaleKernel() for _ in range(4))
            c4, c5 = 128, 256
        else:
            if variant == "iso":
                self.p2 = nn.Sequential(Layer(32, 32, stride=2), blocks(32, 2))
                self.p3 = nn.Sequential(IsoFold(), blocks(128, 3, signed=True))
            else:
                k = 4 if variant in ("bridge", "plain") else 3
                self.p2 = nn.Sequential(Layer(32, 64, k, 2), blocks(64, 1))
                self.p3 = nn.Sequential(Layer(64, 128, k, 2, constraint="rows_columns" if variant == "null" else None),
                                        blocks(128, 2))
            c4, c5 = 192, 224
            self.p4 = nn.Sequential(Layer(128, c4, stride=2), blocks(c4, 2))
        self.p5 = nn.Sequential(Layer(c4, c5, stride=2), blocks(c5, 1))
        self.exit4 = Layer(c4, 256, 1)
        self.exit5 = Layer(c5, 512, 1)
        if variant in ("bridge", "plain"):
            self.bridge = Layer(32, 128, 4, 4, relu=False, gain=0.25,
                                constraint="quadrants" if variant == "bridge" else None)
            self.bridge.conv.padding = (0, 0)

    def _shared_stage(self, x, scale):
        for i in (0, 2):
            delta = self.shared[i + 1](F.relu(self.shared[i](x, scale)), scale)
            x = F.relu(x + delta, inplace=True)
        return x

    def forward(self, image):
        x1 = self.stem(image)
        x2 = self.p2(x1)
        if self.variant == "dual":
            out = []
            for entry, stage in zip(self.entries, self.stages):
                early = entry(x2)
                x2 = stage(early)
                out.append(torch.cat((early, x2), 1))
            return tuple(out)
        if self.variant == "share":
            x3 = self._shared_stage(self.down3(x2), 0)
            x4 = self._shared_stage(self.down4(x3), 1)
        else:
            x3 = self.p3(x2)
            x4 = self.p4(x3)
        # The skip augments only the P3 readout. Neither P4 nor P5 consumes it.
        if self.variant in ("bridge", "plain"):
            x3 = x3 + self.bridge(x1)
        return x3, self.exit4(x4), self.exit5(self.p5(x4))
