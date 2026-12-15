"""Three R18 interventions. Equations, controls and source links are in RESEARCH.md."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

from ultralytics.nn.modules.block import BasicBlock, Blocks, ConvNormLayer


class PairedDown(nn.Module):
    """A. Replace only the P2->P3 shortcut by paired responses (M+D, M-D).

    Each pair shares its DC component. The other three 2x2 basis vectors have
    zero sum. This holds before BN; the mapping 4C -> 2C is not lossless.
    """

    def __init__(self, channels):
        super().__init__()
        self.coeff = nn.Parameter(torch.empty(channels, channels, 4))
        nn.init.kaiming_uniform_(self.coeff, a=math.sqrt(5))
        self.register_buffer("basis", torch.tensor([
            [1.,  1.,  1.,  1.],
            [1., -1.,  1., -1.],
            [1.,  1., -1., -1.],
            [1., -1., -1.,  1.],
        ]) / 2)
        self.bn = nn.BatchNorm2d(2 * channels)

    def kernel(self):
        w = self.coeff
        low = w[:, :, :1] * self.basis[0]
        high = w[:, :, 1:] @ self.basis[1:]
        return torch.stack((low + high, low - high), dim=1).reshape(-1, w.size(1), 2, 2)

    def forward(self, x):
        if hasattr(self, "deploy"):
            return self.deploy(x)
        return self.bn(F.conv2d(x, self.kernel(), stride=2))

    @torch.no_grad()
    def switch_to_deploy(self):
        if hasattr(self, "deploy"):
            return
        weight = self.kernel()
        conv = nn.Conv2d(weight.size(1), weight.size(0), 2, stride=2, bias=False)
        conv.weight = nn.Parameter(weight, requires_grad=False)
        self.deploy = fuse_conv_bn_eval(conv.eval(), self.bn.eval())
        del self.coeff, self.basis, self.bn


class ScaleLift(nn.Module):
    """B. Pair fine and coarse grids by two triangular updates.

    K is a non-overlapping 2x2 analysis convolution, K* its adjoint. No
    orthogonality requirement on K. Only this two-input map is invertible.
    """

    def __init__(self, channels, *, tied=True):
        super().__init__()
        self.analysis = nn.Conv2d(channels, 2 * channels, 2, 2, bias=False)
        with torch.no_grad():
            self.analysis.weight.mul_(0.25)
        if not tied:
            # Same initial functions; two independent trainable weights.
            self.independent = nn.Parameter(self.analysis.weight.detach().clone())

    def predict(self, coarse):
        w = getattr(self, "independent", self.analysis.weight)
        return F.conv_transpose2d(coarse, w, stride=2)

    def forward(self, fine, coarse):
        detail = fine - self.predict(coarse)
        return detail, coarse + self.analysis(detail)

    def inverse(self, detail, updated):
        coarse = updated - self.analysis(detail)
        return detail + self.predict(coarse), coarse


class ContextRotation(nn.Module):
    """C. Use a P5 descriptor to rotate adjacent P3 channel pairs per image."""

    def __init__(self, *, gain_only=False):
        super().__init__()
        self.angle = nn.Linear(512, 64, bias=False)
        nn.init.zeros_(self.angle.weight)
        self.gain_only = gain_only

    def forward(self, p3, p5):
        b, c, h, w = p3.shape
        t = self.angle(p5.mean(dim=(2, 3)))
        pairs = p3.reshape(b * (c // 2), 2, h * w)
        if self.gain_only:
            # Parameter-matched scalar-gate control with identity initialization.
            return (pairs * (1 + t.tanh()).reshape(-1, 1, 1)).reshape_as(p3)
        co, si = t.cos(), t.sin()
        matrix = torch.stack((co, -si, si, co), dim=-1).reshape(-1, 2, 2)
        return torch.bmm(matrix, pairs).reshape_as(p3)


class R18LiftPyramid(nn.Module):
    """Two-column B route: collect both scales first, then refine separately."""

    out_channels = (128, 256, 512)
    out_strides = (8, 16, 32)

    def __init__(self, variant):
        super().__init__()
        if variant not in ("A", "B", "C", "AB", "AC", "BC", "ABC", "route", "untied", "gain", "free"):
            raise ValueError(f"Unknown R18Lift variant {variant!r}")
        self.variant = variant
        # Construct in precisely the same RNG order as the original R18 YAML.
        self.stem = nn.Sequential(ConvNormLayer(3, 32, 3, 2, act="relu"),
                                  ConvNormLayer(32, 32, 3, 1, act="relu"),
                                  ConvNormLayer(32, 64, 3, 1, act="relu"),
                                  nn.MaxPool2d(3, 2, 1))
        self.p2 = Blocks(64, 64, BasicBlock, 2, 2)
        self.p3 = Blocks(64, 128, BasicBlock, 2, 3)
        self.p4 = Blocks(128, 256, BasicBlock, 2, 4)
        self.p5 = Blocks(256, 512, BasicBlock, 2, 5)
        # Construct optional pieces in fixed order, registering only active ones.
        # Thus B starts from identical weights in B, AB, BC and ABC.
        paired = PairedDown(64)
        lift = ScaleLift(128, tied=variant != "untied")
        if "A" in variant:
            self.p3.blocks[0].short = paired
        elif variant == "free":
            # Start from the very same 2x2 filter as A, then untie every entry.
            free = ConvNormLayer(64, 128, 2, 2, padding=0)
            with torch.no_grad():
                free.conv.weight.copy_(paired.kernel())
            self.p3.blocks[0].short = free
        self.parallel = "B" in variant or variant in ("route", "untied")
        self.lift = lift if "B" in variant or variant == "untied" else None
        self.rotate = (ContextRotation(gain_only=variant == "gain")
                       if "C" in variant or variant == "gain" else None)

    def forward(self, image):
        x2 = self.p2(self.stem(image))
        if self.parallel:
            x3 = self.p3.blocks[0](x2)
            x4 = self.p4.blocks[0](x3)
            if self.lift is not None:
                x3, x4 = self.lift(x3, x4)
            p3 = self.p3.blocks[1](x3)
            p4 = self.p4.blocks[1](x4)
        else:
            p3 = self.p3(x2)
            p4 = self.p4(p3)
        p5 = self.p5(p4)
        if self.rotate is not None:
            p3 = self.rotate(p3, p5)
        return p3, p4, p5
