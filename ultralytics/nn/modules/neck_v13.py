"""R18 P3 lateral projection and RepC3 ablations."""

import torch
from torch import nn
from torch.nn import functional as F

from .block import RepC3
from .conv import Conv


class PartialSpatialProjection(nn.Module):
    """N25. Expand a subset of the original 1x1 projection kernels to 3x3."""

    def __init__(self, c1, c2, spatial_channels=72):
        super().__init__()
        if not 0 < spatial_channels < c2:
            raise ValueError("PartialSpatialProjection needs both spatial and pointwise outputs")
        # Match the parent projection exactly at initialization, including the
        # random draws seen by all later layers. The two BNs fuse independently.
        parent = Conv(c1, c2, 1, act=False)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            self.spatial = Conv(c1, spatial_channels, 3, act=False)
            self.pointwise = Conv(c1, c2 - spatial_channels, 1, act=False)
            self.spatial.conv.weight.zero_()
            self.spatial.conv.weight[:, :, 1:2, 1:2].copy_(parent.conv.weight[:spatial_channels])
            self.pointwise.conv.weight.copy_(parent.conv.weight[spatial_channels:])

    def forward(self, x):
        return torch.cat((self.spatial(x), self.pointwise(x)), dim=1)


class _AxialKernel(nn.Module):
    """Keep a free kernel bank and learn DC, horizontal and vertical coefficients for the rest."""

    def __init__(self, weight, axial_channels):
        super().__init__()
        if not 0 < axial_channels < weight.size(0):
            raise ValueError("Expect both free and axial output channels")
        w = weight.detach()
        self.free = nn.Parameter(w[:-axial_channels].clone())
        w = w[-axial_channels:]
        a = (w[:, :, 1, 0] + w[:, :, 1, 2]) / 2
        b = (w[:, :, 0, 1] + w[:, :, 2, 1]) / 2
        self.coefficients = nn.Parameter(torch.stack((w[:, :, 1, 1] + 2 * (a + b), a, b)))

    def kernel(self):
        dc, a, b = self.coefficients.unbind()
        center = dc - 2 * (a + b)
        zero = torch.zeros_like(a)
        axial = torch.stack((zero, b, zero, a, center, a, zero, b, zero), dim=-1)
        return torch.cat((self.free, axial.unflatten(-1, (3, 3))))

    def forward(self, x):
        return F.conv2d(x, self.kernel(), padding=1)


class AxialMomentRepC3(RepC3):
    """N27. Constrain only the first spatial kernel of F3, before RepConv fusion."""

    def __init__(self, c1, c2, n=3, e=0.5, axial_channels=32):
        super().__init__(c1, c2, n, e)
        spatial = self.m[0].conv1
        spatial.conv = _AxialKernel(spatial.conv.weight, axial_channels)

    @torch.no_grad()
    def switch_to_deploy(self):
        # BaseModel.fuse subsequently folds the ordinary RepConv and both BNs.
        first = self.m[0]
        if hasattr(first, "conv1") and isinstance(first.conv1.conv, _AxialKernel):
            weight = first.conv1.conv.kernel()
            conv = nn.Conv2d(weight.size(1), weight.size(0), 3, padding=1, bias=False).to(weight)
            conv.weight.copy_(weight)
            first.conv1.conv = conv.requires_grad_(False)
        return self


class LateralBypassRepC3(RepC3):
    """N28. Spatial arm reads [coarse, lateral], shortcut reads only the lateral tensor."""

    def __init__(self, c1, c2, n=3, e=0.5):
        super().__init__(c1, c2, n, e)
        # Keep the native scale and initialization of the surviving coefficients.
        original = self.cv2.conv
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            self.cv2.conv = nn.Conv2d(c1 // 2, original.out_channels, 1, bias=False)
            self.cv2.conv.weight.copy_(original.weight[:, c1 // 2:])

    def forward(self, inputs):
        merged, lateral = inputs
        return self.cv3(self.m(self.cv1(merged)) + self.cv2(lateral))


class NativeP3ReadoutRepC3(RepC3):
    """Keep the native fusion parameters and reserve half the output for raw P3."""

    def forward(self, inputs):
        merged, p3 = inputs
        a, b = super().forward(merged).chunk(2, dim=1)
        return torch.cat((p3, torch.lerp(a, b, 0.5)), dim=1)
