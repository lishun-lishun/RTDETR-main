"""P4-to-P3 training perturbations for the native RT-DETR feature pyramid."""

import torch
from torch import nn
from torch.nn import functional as F

from rtdetr_neck_v6.neck_wx import PANGradientDown


class CoarseDropGain(nn.Module):
    """Draw inverted Bernoulli gains per image and channel group."""

    def __init__(self, drop_prob=0.15, groups=1):
        super().__init__()
        if not 0 <= drop_prob < 1:
            raise ValueError(f"drop_prob must be in [0, 1), got {drop_prob}")
        if not isinstance(groups, int) or groups < 1:
            raise ValueError(f"groups must be a positive integer, got {groups}")
        self.drop_prob = drop_prob
        self.groups = groups
        self.register_buffer("unit_gain", torch.ones(1, groups, 1, 1), persistent=False)

    def forward(self, coarse):
        if not self.training:
            return self.unit_gain
        shape = (coarse.shape[0], self.groups, 1, 1)
        if self.drop_prob == 0:
            return coarse.new_ones(shape)
        keep_prob = 1 - self.drop_prob
        return coarse.new_empty(shape).bernoulli_(keep_prob).div_(keep_prob)


class GroupedCoarseDropConcat(nn.Module):
    """Mask equal groups of coarse channels independently before concatenating P3."""

    def __init__(self, groups=4, drop_prob=0.15):
        super().__init__()
        self.gain = CoarseDropGain(drop_prob, groups)

    def forward(self, inputs):
        coarse, lateral = inputs
        if self.training and self.gain.drop_prob:
            batch, channels, height, width = coarse.shape
            groups = self.gain.groups
            if channels % groups:
                raise ValueError(f"{channels} coarse channels cannot be divided into {groups} equal groups")
            grouped = coarse.reshape(batch, groups, channels // groups, height, width)
            coarse = (grouped * self.gain(coarse).unsqueeze(2)).reshape_as(coarse)
        return torch.cat((coarse, lateral), dim=1)


class MaskedUpsampleConcat(nn.Module):
    """Use the gain sampled on the P4 grid, then perform the native nearest-upsample and concat."""

    def __init__(self):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, inputs):
        coarse, lateral, gain = inputs
        if self.training:
            coarse = coarse * gain
        return torch.cat((self.upsample(coarse), lateral), dim=1)


class ConditionalPANDown(PANGradientDown):
    """Scale only the first PAN input gradient using the same per-image decision as P3 fusion."""

    def __init__(self, c1, c2, dropped_scale=0.5, kept_scale=1.0):
        super().__init__(c1, c2)
        self.dropped_scale = dropped_scale
        self.kept_scale = kept_scale

    def forward(self, inputs):
        fine, gain = inputs
        if self.training and fine.requires_grad:
            kept = (gain != 0).to(fine.dtype)
            scale = self.dropped_scale + (self.kept_scale - self.dropped_scale) * kept
            base = fine.detach()
            fine = base + scale * (fine - base)
        output = self.conv(fine)
        if hasattr(self, "bn"):
            output = self.bn(output)
        return self.act(output)


class LowPassDropUpsample(nn.Module):
    """Randomly attenuate the smooth P4 component before 2x nearest upsampling."""

    def __init__(self, drop_prob=0.15):
        super().__init__()
        self.gain = CoarseDropGain(drop_prob)
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, coarse):
        if self.training and self.gain.drop_prob:
            smooth = F.avg_pool2d(coarse, 3, stride=1, padding=1, count_include_pad=False)
            coarse = coarse + (self.gain(coarse) - 1) * smooth
        return self.upsample(coarse)
