"""Detail readout and locally mean-preserving top-down fusion for full HRNet-W18."""

import torch
from torch import nn
from torch.nn import functional as F

from .hrnet_lite_suite import BaseHRNetV2W18


class P2DetailReadout(nn.Module):
    def __init__(self, fine, out):
        super().__init__()
        self.coefficients = nn.Parameter(torch.zeros(out, fine, 3))

    def kernel(self):
        w = self.coefficients
        # Each input/output channel pair has a zero-sum 2x2 kernel.
        return torch.cat((w, -w.sum(-1, keepdim=True)), -1).unflatten(-1, (2, 2))

    @torch.no_grad()
    def switch_to_deploy(self):
        if hasattr(self, "coefficients"):
            out, fine, _ = self.coefficients.shape
            self.projection = nn.Conv2d(fine, out, 2, stride=2, bias=False).to(self.coefficients)
            self.projection.weight.copy_(self.kernel())
            self.projection.requires_grad_(False)
            del self.coefficients

    def forward(self, feats):
        p2, p3, p4, p5 = feats
        if p2.shape[-2] % 2 or p2.shape[-1] % 2:
            p2 = F.pad(p2, (0, p2.shape[-1] % 2, 0, p2.shape[-2] % 2), mode="replicate")
        detail = self.projection(p2) if hasattr(self, "projection") else F.conv2d(p2, self.kernel(), stride=2)
        return [feats[0], p3 + detail, p4, p5]


class DetailReadoutHRNet(BaseHRNetV2W18):
    def __init__(self, pretrained=True, pretrained_path=None):
        super().__init__(pretrained, pretrained_path)
        self.stage4.append(P2DetailReadout(18, self.out_channels[0]))


class GuidedCellUpsample(nn.Module):
    def __init__(self, coarse_channels, fine_channels, groups):
        super().__init__()
        if groups < 1 or coarse_channels % groups:
            raise ValueError("groups must divide the coarse feature width")
        self.guide = nn.Parameter(torch.zeros(groups, fine_channels, 1, 1))
        self.groups = groups

    def forward(self, features):
        coarse, fine = features
        h, w = fine.shape[-2:]
        scores = F.conv2d(fine, self.guide).tanh()
        mean = F.avg_pool2d(scores, 2, 2, ceil_mode=True, count_include_pad=False)
        # Each group has mean gain one inside every parent cell, including partial edges.
        mean = F.interpolate(mean, scale_factor=2, mode="nearest")[..., :h, :w]
        gain = 1 + 0.5 * (scores - mean)
        up = F.interpolate(coarse, scale_factor=2, mode="nearest")[..., :h, :w]
        return (up.unflatten(1, (self.groups, -1)) * gain.unsqueeze(2)).flatten(1, 2)
