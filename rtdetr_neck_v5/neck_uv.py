"""Foldable parameterizations for top-down fusion and bottom-up downsampling."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval


class _SumDiffProjection(nn.Module):
    """A 1x1 projection of [coarse, lateral] with two trainable correction kernels."""

    def __init__(self, projection):
        super().__init__()
        self.conv, self.bn, self.act = projection.conv, projection.bn, projection.act
        coarse_channels = self.conv.in_channels // 2
        if 2 * coarse_channels != self.conv.in_channels:
            raise ValueError("SumDiffRepC3 requires two equally wide input streams")
        shape = (self.conv.out_channels, coarse_channels, 1, 1)
        self.common = nn.Parameter(self.conv.weight.new_zeros(shape))
        self.difference = nn.Parameter(self.conv.weight.new_zeros(shape))

    def _effective_weight(self):
        # Project .5*(coarse+lateral) and (lateral-coarse) on top of the
        # native kernel. The difference term has twice the common coefficient.
        shared = 0.5 * self.common
        return self.conv.weight + torch.cat((shared - self.difference, shared + self.difference), 1)

    def forward(self, x):
        if not hasattr(self, "common"):
            return self.act(self.conv(x))
        return self.act(self.bn(F.conv2d(x, self._effective_weight())))

    @torch.no_grad()
    def convert_to_deploy(self):
        if hasattr(self, "common"):
            self.conv.weight.copy_(self._effective_weight())
            self.conv = fuse_conv_bn_eval(self.conv.eval(), self.bn.eval()).requires_grad_(False)
            del self.common, self.difference, self.bn
        return self

    switch_to_deploy = convert_to_deploy


class SumDiffRepC3(nn.Module):
    """Use sum/difference corrections on each input arm of a native top-down RepC3."""

    def __init__(self, c1, c2, n=3, e=0.5):
        super().__init__()
        # Preserve native RNG order and shared checkpoint key names.
        from ultralytics.nn.modules.block import RepC3

        base = RepC3(c1, c2, n=n, e=e)
        self.cv1 = _SumDiffProjection(base.cv1)
        self.cv2 = _SumDiffProjection(base.cv2)
        self.m, self.cv3 = base.m, base.cv3

    def forward(self, x):
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))

    @torch.no_grad()
    def convert_to_deploy(self):
        self.cv1.convert_to_deploy()
        self.cv2.convert_to_deploy()
        for block in self.m:
            block.fuse_convs()
            block.forward = block.forward_fuse
        if hasattr(self.cv3, "bn"):
            self.cv3.conv = fuse_conv_bn_eval(self.cv3.conv.eval(), self.cv3.bn.eval()).requires_grad_(False)
            del self.cv3.bn
            self.cv3.forward = self.cv3.forward_fuse
        return self

    switch_to_deploy = convert_to_deploy


class PhasePriorDown(nn.Module):
    """Learn one four-phase distribution per output channel of a stride-two convolution.

    Redistribute the sum of the lower-right 2x2 kernel coefficients across
    the four phases. This preserves each input/output kernel's DC response.
    The equal initial distribution leaves the native weight exactly intact.
    """

    def __init__(self, c1, c2):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv

        base = Conv(c1, c2, k=3, s=2)
        self.conv, self.bn, self.act = base.conv, base.bn, base.act
        self.phase_logits = nn.Parameter(self.conv.weight.new_zeros(c2, 4))

    def _effective_weight(self):
        weight = self.conv.weight
        phase_delta = (self.phase_logits.softmax(dim=1) - 0.25).reshape(-1, 1, 2, 2)
        cell_sum = weight[:, :, 1:, 1:].sum(dim=(-2, -1), keepdim=True)
        return weight + F.pad(cell_sum * phase_delta, (1, 0, 1, 0))

    def forward(self, x):
        if not hasattr(self, "phase_logits"):
            return self.act(self.conv(x))
        return self.act(self.bn(F.conv2d(x, self._effective_weight(), stride=2, padding=1)))

    @torch.no_grad()
    def convert_to_deploy(self):
        if hasattr(self, "phase_logits"):
            self.conv.weight.copy_(self._effective_weight())
            self.conv = fuse_conv_bn_eval(self.conv.eval(), self.bn.eval()).requires_grad_(False)
            del self.phase_logits, self.bn
        return self

    switch_to_deploy = convert_to_deploy
