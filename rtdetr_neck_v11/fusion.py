"""Constrained projection pairs for the top-down RepC3 input."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


class CSCRRepC3(nn.Module):
    """Tie the two pre-BN 1x1 projections of a RepC3 across two equally wide scales.

    The input order is [upsampled coarse, lateral]. The free kernel [-B, A]
    produces A*lateral - B*coarse. Its partner [A, B] produces
    B*lateral + A*coarse. The symmetric control only changes the second sign.
    """

    def __init__(self, c1, c2, n=3, e=0.5, pairing="complex"):
        super().__init__()
        from ultralytics.nn.modules.block import RepC3

        if c1 % 2:
            raise ValueError("CSCRRepC3 needs two equal-width channel groups")
        if pairing not in ("complex", "symmetric"):
            raise ValueError(f"Unsupported projection pairing: {pairing}")
        # Construct the full parent once to preserve its RNG sequence, including
        # the spatial blocks and all subsequently initialized decoder weights.
        base = RepC3(c1, c2, n, e)
        self.cv1, self.m, self.cv3 = base.cv1, base.m, base.cv3
        self.pair_bn, self.pair_act = base.cv2.bn, base.cv2.act
        self.pairing = pairing

    def paired_weight(self):
        negative_b, a = self.cv1.conv.weight.chunk(2, dim=1)
        lateral = -negative_b if self.pairing == "complex" else negative_b
        return torch.cat((a, lateral), dim=1)

    def forward(self, x):
        if hasattr(self, "cv2"):
            return self.cv3(self.m(self.cv1(x)) + self.cv2(x))
        real = self.cv1(x)
        paired = self.pair_act(self.pair_bn(F.conv2d(x, self.paired_weight())))
        return self.cv3(self.m(real) + paired)

    @torch.no_grad()
    def switch_to_deploy(self):
        """Materialize the second kernel before BaseModel.fuse folds the two distinct BNs."""
        if not hasattr(self, "cv2"):
            self.cv2 = deepcopy(self.cv1)
            self.cv2.conv.weight.copy_(self.paired_weight())
            self.cv2.bn, self.cv2.act = self.pair_bn, self.pair_act
            del self.pair_bn, self.pair_act
        return self
