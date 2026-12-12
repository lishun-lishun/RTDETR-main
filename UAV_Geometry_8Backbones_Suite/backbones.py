"""K01–K08. Backbones are independent of ultralytics to keep parser imports acyclic."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class CenteredKernel(nn.Conv2d):
    """Project every 4x4 input/output kernel onto the two zero-moment constraints."""

    def __init__(self, cin, cout):
        super().__init__(cin, cout, 4, stride=2, padding=1, bias=False)
        axis = torch.arange(4, dtype=torch.float32) - 1.5
        xy = torch.stack((axis.repeat(4), axis.repeat_interleave(4)))
        # Rows are orthogonal, each has squared norm 20.
        self.register_buffer("projection", torch.eye(16) - (xy.T @ xy) / 20)

    def projected(self):
        return (self.weight.flatten(2) @ self.projection).view_as(self.weight)

    def forward(self, x):
        return F.conv2d(x, self.projected(), stride=2, padding=1)

    def materialize(self):
        conv = nn.Conv2d(self.in_channels, self.out_channels, 4, 2, 1, bias=False).to(self.weight)
        conv.weight.copy_(self.projected())
        return conv.eval()


class Layer(nn.Module):
    def __init__(self, cin, cout, k=3, stride=1, act=True, centered=False):
        super().__init__()
        self.conv = (CenteredKernel(cin, cout) if centered else
                     nn.Conv2d(cin, cout, k, stride, k // 2, bias=False))
        self.norm = nn.BatchNorm2d(cout)
        self.act = nn.ReLU() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))

    @torch.no_grad()
    def switch_to_deploy(self):
        if isinstance(self.norm, nn.Identity):
            return
        if self.training:
            raise RuntimeError("Call eval() before fusion")
        conv = self.conv.materialize() if isinstance(self.conv, CenteredKernel) else self.conv
        self.conv = nn.utils.fuse_conv_bn_eval(conv, self.norm)
        self.norm = nn.Identity()


def pair(c):
    return nn.Sequential(Layer(c, c), Layer(c, c, act=False))


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.delta = pair(c)

    def forward(self, x):
        return F.relu(x + self.delta(x))


def stage(cin, cout, depth, centered=False):
    return nn.Sequential(Layer(cin, cout, stride=2, centered=centered),
                         *(Residual(cout) for _ in range(depth)))


class GeometryBody(nn.Module):
    out_channels = (128, 256, 512)
    out_strides = (8, 16, 32)

    def __init__(self, widths=(96, 160, 256)):
        super().__init__()
        self.stem = nn.Sequential(Layer(3, 32, stride=2), Layer(32, 32), Layer(32, 64),
                                  nn.MaxPool2d(3, 2, 1), Residual(64))
        # Linear readout preserves within-cell differences under additive updates.
        self.exits = nn.ModuleList(nn.Conv2d(c, o, 1) if c != o else nn.Identity()
                                   for c, o in zip(widths, self.out_channels))

    def forward(self, x):
        return tuple(layer(t) for layer, t in zip(self.exits, self.features(self.stem(x))))

    def features(self, p2):
        p3 = self.s3(p2)
        p4 = self.s4(p3)
        return p3, p4, self.s5(p4)

    @torch.no_grad()
    def switch_to_deploy(self):
        for m in list(self.modules()):
            if isinstance(m, Layer):
                m.switch_to_deploy()

    def fuse(self):
        self.eval()
        self.switch_to_deploy()
        return self


class K01_LatePyramidNet(GeometryBody):
    """Derive both coarse exits independently from a deep stride-8 grid."""

    def __init__(self):
        super().__init__()
        self.s3 = stage(64, 96, 3)
        self.s4 = stage(96, 160, 1)
        self.s5 = nn.Sequential(nn.AvgPool2d(2), stage(96, 256, 1))

    def features(self, p2):
        x = self.s3(p2)
        return x, self.s4(x), self.s5(x)


class K02_MeanConsistentNet(GeometryBody):
    """Move the 2x2 cell means toward the semantic projection, keeping relative differences."""

    def __init__(self):
        super().__init__()
        self.s3 = stage(64, 96, 2)
        self.s4 = nn.Sequential(Layer(96, 160), Residual(160), Residual(160))
        self.s5 = stage(160, 256, 1)
        self.semantic = nn.Conv2d(160, 96, 1)
        self.alpha = nn.Parameter(torch.full((1, 96, 1, 1), -2.0))

    def correct(self, x, mean, target):
        delta = self.alpha.sigmoid() * (target - mean)
        return x + F.interpolate(delta, scale_factor=2, mode="nearest")

    def features(self, p2):
        x = self.s3(p2)
        mean = F.avg_pool2d(x, 2)
        p4 = self.s4(mean)
        return self.correct(x, mean, self.semantic(p4)), p4, self.s5(p4)


class K03_BipolarNet(GeometryBody):
    """Concatenate signed local extrema deviations to an ordered strided path."""

    def __init__(self):
        super().__init__((128, 160, 256))
        self.ordered = Layer(64, 96, stride=2)
        self.signed = nn.Conv2d(64, 16, 1, bias=False)
        self.s3 = nn.Sequential(Residual(128), Residual(128))
        self.s4 = stage(128, 160, 1)
        self.s5 = stage(160, 256, 1)

    @staticmethod
    def extrema(z):
        mean = F.avg_pool2d(z, 2)
        return F.max_pool2d(z, 2) - mean, mean + F.max_pool2d(-z, 2)

    def features(self, p2):
        p3 = self.s3(torch.cat((self.ordered(p2), *self.extrema(self.signed(p2))), dim=1))
        p4 = self.s4(p3)
        return p3, p4, self.s5(p4)


class Coupling(nn.Module):
    """Only the same-resolution transform is invertible."""

    def __init__(self, c):
        super().__init__()
        self.f, self.g = pair(c // 2), pair(c // 2)

    def forward(self, x):
        a, b = x.chunk(2, 1)
        a = a + self.f(b)
        return torch.cat((a, b + self.g(a)), 1)

    def inverse(self, y):
        a, b = y.chunk(2, 1)
        b = b - self.g(a)
        return torch.cat((a - self.f(b), b), 1)


class K04_RevStageNet(GeometryBody):
    def __init__(self):
        super().__init__((128, 192, 256))
        self.s3 = nn.Sequential(Layer(64, 128, stride=2), Coupling(128), Coupling(128))
        self.s4 = nn.Sequential(Layer(128, 192, stride=2), Coupling(192), Coupling(192))
        self.s5 = stage(192, 256, 1)


class K05_CovarianceNet(GeometryBody):
    """Attenuate common directions with a trace-normalized 16x16 covariance."""

    def __init__(self):
        super().__init__()
        self.s3 = stage(64, 96, 2)
        self.s4 = stage(96, 160, 2)
        self.s5 = stage(160, 256, 1)
        self.reduce = nn.Conv2d(96, 16, 1, bias=False)
        self.expand = nn.Conv2d(16, 96, 1, bias=False)
        self.strength = nn.Parameter(torch.zeros(()))

    def suppress(self, z):
        x = z.flatten(2)
        x = x - x.mean(-1, keepdim=True)
        # Normalize before bmm to avoid overflowing the FP16 Gram matrix.
        scaled = x / math.sqrt(x.shape[-1])
        gram = torch.bmm(scaled, scaled.transpose(1, 2))
        trace = gram.diagonal(dim1=1, dim2=2).sum(1).view(-1, 1, 1)
        cov = gram / trace.clamp_min(1e-6)
        return (x - self.strength.sigmoid() * torch.bmm(cov, x)).view_as(z)

    def features(self, p2):
        x = self.s3(p2)
        p3 = x + self.expand(self.suppress(self.reduce(x)))
        p4 = self.s4(p3)
        return p3, p4, self.s5(p4)


class K06_ScaleCommutatorNet(GeometryBody):
    def __init__(self):
        super().__init__()
        self.s3 = stage(64, 96, 2)
        # One shared function at both scales. No scale-dependent BN running statistics.
        self.phi = nn.Sequential(nn.Conv2d(96, 96, 3, padding=1), nn.ReLU())
        self.s4 = nn.Sequential(Layer(192, 160, 1), Residual(160), Residual(160))
        self.s5 = stage(160, 256, 1)

    def commutator(self, x, down):
        return F.avg_pool2d(self.phi(x), 2) - self.phi(down)

    def features(self, p2):
        p3 = self.s3(p2)
        down = F.avg_pool2d(p3, 2)
        p4 = self.s4(torch.cat((down, self.commutator(p3, down)), 1))
        return p3, p4, self.s5(p4)


class K07_MomentAlignedNet(GeometryBody):
    def __init__(self):
        super().__init__()
        self.s3 = stage(64, 96, 2, centered=True)
        self.s4 = stage(96, 160, 2, centered=True)
        self.s5 = stage(160, 256, 1, centered=True)


class K08_TransportNet(GeometryBody):
    """Conservative local transport on a 16-channel branch, no scatter operations."""

    def __init__(self):
        super().__init__()
        self.s3 = stage(64, 96, 2)
        self.s4 = stage(96, 160, 2)
        self.s5 = stage(160, 256, 1)
        self.propose = nn.Conv2d(96, 21, 1)
        self.read = nn.Conv2d(16, 96, 1, bias=False)

    @staticmethod
    def transport(values, logits):
        # Disallow outbound moves crossing any image boundary before softmax.
        center, up, down, left, right = logits.split(1, 1)
        invalid = float("-inf")
        prob = torch.cat((center,
                          F.pad(up[:, :, 1:], (0, 0, 1, 0), value=invalid),
                          F.pad(down[:, :, :-1], (0, 0, 0, 1), value=invalid),
                          F.pad(left[:, :, :, 1:], (1, 0, 0, 0), value=invalid),
                          F.pad(right[:, :, :, :-1], (0, 1, 0, 0), value=invalid)), 1).softmax(1)
        c, u, d, l, r = (values * p for p in prob.split(1, 1))
        return (c + F.pad(u[:, :, 1:], (0, 0, 0, 1)) + F.pad(d[:, :, :-1], (0, 0, 1, 0))
                + F.pad(l[:, :, :, 1:], (0, 1, 0, 0)) + F.pad(r[:, :, :, :-1], (1, 0, 0, 0)))

    def features(self, p2):
        x = self.s3(p2)
        values, logits = self.propose(x).split((16, 5), 1)
        p3 = x + self.read(self.transport(values, logits))
        p4 = self.s4(p3)
        return p3, p4, self.s5(p4)
