"""Neck ablations for P3 gradient routing and spatial convolution weights."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval


class PANGradientDown(nn.Module):
    """The native first PAN downsample, with half of its input gradient returned to P3."""

    def __init__(self, c1, c2):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv

        down = Conv(c1, c2, k=3, s=2)
        self.conv, self.bn, self.act = down.conv, down.bn, down.act

    def forward(self, x):
        if not hasattr(self, "bn"):
            return self.act(self.conv(x))
        if self.training and x.requires_grad:
            base = x.detach()
            x = base + 0.5 * (x - base)
        return self.act(self.bn(self.conv(x)))

    @torch.no_grad()
    def convert_to_deploy(self):
        if hasattr(self, "bn"):
            self.conv = fuse_conv_bn_eval(self.conv.eval(), self.bn.eval()).requires_grad_(False)
            del self.bn
        return self

    switch_to_deploy = convert_to_deploy


class _CentroidKernel(nn.Module):
    """A native P3 3x3 kernel with an antisymmetric correction tied to the center tap."""

    def __init__(self, conv):
        super().__init__()
        if (conv.kernel_size, conv.stride, conv.padding, conv.dilation, conv.groups, conv.bias) != (
            (3, 3), (1, 1), (1, 1), (1, 1), 1, None
        ):
            raise ValueError("Expected a dense, unit-stride, bias-free 3x3 convolution")
        self.weight = conv.weight
        self.shift_xy = nn.Parameter(self.weight.new_zeros(conv.out_channels, 2))

    def effective_weight(self):
        # For each input/output pair, the correction sums to zero. Its first
        # spatial moment is the original center coefficient times tanh(shift).
        dx, dy = (0.5 * self.shift_xy.tanh()).unbind(dim=1)
        zero = torch.zeros_like(dx)
        pattern = torch.stack((zero, -dy, zero, -dx, zero, dx, zero, dy, zero), dim=1)
        center = self.weight[:, :, 1:2, 1:2]
        return self.weight + center * pattern.reshape(-1, 1, 3, 3)

    def forward(self, x):
        return F.conv2d(x, self.effective_weight(), padding=1)

    @torch.no_grad()
    def to_conv(self):
        out_channels, in_channels = self.weight.shape[:2]
        conv = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        conv.weight = nn.Parameter(self.effective_weight(), requires_grad=False)
        return conv


class CentroidShiftRepC3(nn.Module):
    """Learn a tied two-axis kernel correction in the first P3 spatial block only."""

    def __init__(self, c1, c2, n=3, e=0.5):
        super().__init__()
        from ultralytics.nn.modules.block import RepC3

        base = RepC3(c1, c2, n=n, e=e)
        self.cv1, self.cv2, self.m, self.cv3 = base.cv1, base.cv2, base.m, base.cv3
        self.m[0].conv1.conv = _CentroidKernel(self.m[0].conv1.conv)

    def forward(self, x):
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))

    @torch.no_grad()
    def convert_to_deploy(self):
        first = self.m[0]
        if hasattr(first, "conv1") and isinstance(first.conv1.conv, _CentroidKernel):
            first.conv1.conv = first.conv1.conv.to_conv()
        for block in self.m:
            block.fuse_convs()
            block.forward = block.forward_fuse
        for proj in (self.cv1, self.cv2, self.cv3):
            if hasattr(proj, "bn"):
                proj.conv = fuse_conv_bn_eval(proj.conv.eval(), proj.bn.eval()).requires_grad_(False)
                del proj.bn
                proj.forward = proj.forward_fuse
        return self

    switch_to_deploy = convert_to_deploy
