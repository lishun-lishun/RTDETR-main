"""Equal-parameter R18 neck experiments at the P4/P3 interface."""

import torch
from torch import nn
from torch.nn import functional as F

from rtdetr_neck_v6.neck_yz import CoarseDropConcat

from .block import RepC3
from .conv import Concat


class BypassDropRepC3(RepC3):
    """N37. Keep full context on the spatial arm and mask P4 only on the shortcut."""

    def __init__(self, c1, c2, n=3, e=0.5, drop_prob=0.15):
        super().__init__(c1, c2, n, e)
        self.drop = CoarseDropConcat(drop_prob=drop_prob)

    def forward(self, x):
        if not self.training:
            return super().forward(x)
        shortcut = self.drop(x.chunk(2, dim=1))
        return self.cv3(self.m(self.cv1(x)) + self.cv2(shortcut))


class TileDropConcat(Concat):
    """N38. Mask contiguous tiles of upsampled P4 with a shared mask across channels."""

    def __init__(self, tile_size=8, drop_prob=0.15):
        super().__init__(dimension=1)
        if not isinstance(tile_size, int) or tile_size < 1 or not 0 <= drop_prob < 1:
            raise ValueError("Expected positive integer tile_size and drop_prob in [0, 1)")
        self.tile_size = tile_size
        self.keep = 1.0 - drop_prob

    def forward(self, inputs):
        if not self.training or self.keep == 1:
            return super().forward(inputs)
        coarse, lateral = inputs
        batch, _, h, w = coarse.shape
        size = self.tile_size
        grid = coarse.new_empty(batch, 1, (h + size - 1) // size, (w + size - 1) // size)
        gain = grid.bernoulli_(self.keep).div_(self.keep)
        gain = F.interpolate(gain, scale_factor=size, mode="nearest")
        return torch.cat((coarse * gain[:, :, :h, :w], lateral), dim=1)


class SplitNormRepC3(RepC3):
    """N39. Standardize the two sources of the shortcut before their shared BN."""

    def __init__(self, c1, c2, n=3, e=0.5):
        super().__init__(c1, c2, n, e)
        self.source_norm = nn.BatchNorm2d(2 * self.cv2.conv.out_channels, affine=False)

    def forward(self, x):
        if not hasattr(self, "source_norm"):
            return super().forward(x)
        # Two groups project the sources independently, using the original coefficients.
        weights = torch.cat(self.cv2.conv.weight.chunk(2, dim=1), dim=0)
        sources = self.source_norm(F.conv2d(x, weights, groups=2))
        coarse, lateral = sources.chunk(2, dim=1)
        shortcut = self.cv2.act(self.cv2.bn(coarse + lateral))
        return self.cv3(self.m(self.cv1(x)) + shortcut)

    @torch.no_grad()
    def switch_to_deploy(self):
        if not hasattr(self, "source_norm"):
            return
        norm = self.source_norm
        scale = (norm.running_var + norm.eps).rsqrt()
        for weight, factor in zip(self.cv2.conv.weight.chunk(2, dim=1), scale.chunk(2)):
            weight.mul_(factor[:, None, None, None])
        # Move both source offsets into the following BN before normal Conv-BN fusion.
        offset = (norm.running_mean * scale).view(2, -1).sum(0)
        self.cv2.bn.running_mean.add_(offset)
        del self.source_norm


class DCTransferRepC3(RepC3):
    """N40. Transfer half the 3x3 kernel sum to the parallel 1x1 before their BNs."""

    def _kernels(self):
        first = self.m[0]
        spatial = first.conv1.conv.weight
        pointwise = first.conv2.conv.weight
        transfer = 0.5 * spatial.sum((2, 3), keepdim=True)
        # The sum of the two linear kernels is invariant, including at image borders.
        return spatial - F.pad(transfer, (1, 1, 1, 1)), pointwise + transfer

    def forward(self, x):
        first = self.m[0]
        if hasattr(first, "conv"):
            return super().forward(x)
        h = self.cv1(x)
        spatial, pointwise = self._kernels()
        a = first.conv1.bn(F.conv2d(h, spatial, padding=1))
        b = first.conv2.bn(F.conv2d(h, pointwise))
        h = first.act(a + b)
        for i in range(1, len(self.m)):
            h = self.m[i](h)
        return self.cv3(h + self.cv2(x))

    @torch.no_grad()
    def switch_to_deploy(self):
        first = self.m[0]
        if hasattr(first, "conv"):
            return
        spatial, pointwise = self._kernels()
        first.conv1.conv.weight.copy_(spatial)
        first.conv2.conv.weight.copy_(pointwise)
        first.fuse_convs()
        first.forward = first.forward_fuse
