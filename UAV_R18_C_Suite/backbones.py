"""Three independent R18 controls for scratch training with the native RT-DETR head."""
from __future__ import annotations

from torch import nn
from torch.nn import functional as F

from ultralytics.nn.modules.block import BasicBlock, ConvNormLayer


class _SignedCarry(BasicBlock):
    """Keep the unrectified state on the shortcut, even between stages."""

    def __init__(self, cin, cout, stride, shortcut):
        super().__init__(cin, cout, stride, shortcut)
        # Ultralytics forces registered ReLUs to inplace=True during detector
        # initialization. Use functional ReLU so both readers see the same state.
        self.act = nn.Identity()

    def forward(self, x):
        carry = x if self.shortcut else self.short(x)
        return carry + self.branch2b(self.branch2a(F.relu(x, inplace=False)))


class _LateStride(nn.Module):
    """Process all input locations before decimating the residual transform."""

    def __init__(self, cin):
        super().__init__()
        # In units of 3x3 * cin^2 * output_area, 4 + 2 MACs replace 2 + 4.
        # The original R18-D shortcut and both 3x3 spatial supports are retained.
        self.short = nn.Sequential(nn.AvgPool2d(2, 2, ceil_mode=True), ConvNormLayer(cin, 2 * cin, 1, 1))
        self.fine = ConvNormLayer(cin, cin, 3, 1, act="relu")
        self.reduce = ConvNormLayer(cin, 2 * cin, 3, 2)

    def forward(self, x):
        return F.relu(self.short(x) + self.reduce(self.fine(x)))


def _stage(variant, cin, cout):
    transition = cin != cout
    stride = 2 if transition else 1
    middle = cout in (128, 256)
    block = _SignedCarry if variant == "C1" else BasicBlock
    if variant == "C2" and middle:
        first = _LateStride(cin)
    else:
        first = block(cin, cout, stride=stride, shortcut=False)
    second = block(cout, cout, stride=1, shortcut=True)
    if variant == "C3" and middle:
        # Leave the sampler dense. On its output grid, the longest path uses
        # dilations 2, 1, 3. Their summed offsets cover every integer in [-6, 6].
        # Neither transition stride nor parameter initialization changes.
        for layer, rate in ((first.branch2b, 2), (second.branch2b, 3)):
            layer.conv.padding = layer.conv.dilation = (rate, rate)
    return nn.Sequential(first, second)


class R18CPyramid(nn.Module):
    """C1 signed shortcuts, C2 delayed decimation, C3 interleaved context sampling."""

    out_channels = (128, 256, 512)
    out_strides = (8, 16, 32)

    def __init__(self, variant):
        super().__init__()
        if variant not in ("C1", "C2", "C3"):
            raise ValueError(f"Unknown R18 C variant {variant!r}")
        self.variant = variant
        self.stem = nn.Sequential(
            ConvNormLayer(3, 32, 3, 2, act="relu"),
            ConvNormLayer(32, 32, 3, 1, act="relu"),
            ConvNormLayer(32, 64, 3, 1, act="relu"),
            nn.MaxPool2d(3, 2, 1),
        )
        self.p2 = _stage(variant, 64, 64)
        self.p3 = _stage(variant, 64, 128)
        self.p4 = _stage(variant, 128, 256)
        self.p5 = _stage(variant, 256, 512)

    def forward(self, image):
        p2 = self.p2(self.stem(image))
        p3 = self.p3(p2)
        p4 = self.p4(p3)
        return p3, p4, self.p5(p4)
