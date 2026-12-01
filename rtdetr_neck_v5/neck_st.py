"""Channel split used by the Neck T fusion stages."""

import torch
from torch import nn

from rtdetr_neck_v4.common import ConvBNAct


class PackedSplitStage(nn.Module):
    """Project both input scales once. Spatially refine 3/8 of the output channels."""

    def __init__(self, c1: int, c2: int, n: int = 1):
        super().__init__()
        if c2 < 8 or n < 1:
            raise ValueError("PackedSplitStage requires at least 8 channels and 1 spatial layer")
        self.spatial_channels = (3 * c2) // 8
        self.bypass_channels = c2 - self.spatial_channels
        self.project = ConvBNAct(c1, c2, k=1)
        self.spatial = nn.Sequential(*(
            ConvBNAct(self.spatial_channels, self.spatial_channels, k=3) for _ in range(n)
        ))

    def forward(self, x):
        spatial, bypass = self.project(x).split((self.spatial_channels, self.bypass_channels), dim=1)
        return torch.cat((spatial + self.spatial(spatial), bypass), dim=1)

    def convert_to_deploy(self):
        self.project.switch_to_deploy()
        for layer in self.spatial:
            layer.switch_to_deploy()
        return self

    switch_to_deploy = convert_to_deploy
