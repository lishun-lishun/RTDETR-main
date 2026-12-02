"""Training-time regularization for the P4-to-P3 top-down fusion."""

import torch
from torch import nn


class CoarseDropConcat(nn.Module):
    """Concatenate the coarse and lateral streams, occasionally dropping only the coarse one."""

    def __init__(self, dim=1, drop_prob=0.15):
        super().__init__()
        if not 0 <= drop_prob < 1:
            raise ValueError(f"drop_prob must be in [0, 1), got {drop_prob}")
        self.dim = dim
        self.drop_prob = drop_prob

    def forward(self, inputs):
        if self.training and self.drop_prob:
            coarse, lateral = inputs
            keep_prob = 1.0 - self.drop_prob
            # One shared decision per image; spatial coordinates and channel relationships stay intact.
            mask = coarse.new_empty((coarse.shape[0], 1, 1, 1)).bernoulli_(keep_prob)
            coarse = coarse * mask.div_(keep_prob)
            return torch.cat((coarse, lateral), self.dim)
        return torch.cat(inputs, self.dim)
