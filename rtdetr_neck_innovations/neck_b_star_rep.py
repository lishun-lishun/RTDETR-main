import torch
import torch.nn as nn
import torch.nn.functional as F
from .common import ConvNormAct, fuse_conv_bn


class AsymRepConv(nn.Module):
    """Asymmetric Reparameterized Convolution (3x3 + 1x3 + 3x1 + 1x1).
    Captures cross-shaped UAV arm/wing structures during training and fuses
    losslessly into a single 3x3 Conv2d at inference time.
    """

    def __init__(self, c: int):
        super().__init__()
        self.c = c
        self.conv3x3 = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))
        self.conv1x3 = nn.Sequential(nn.Conv2d(c, c, (1, 3), 1, (0, 1), bias=False), nn.BatchNorm2d(c))
        self.conv3x1 = nn.Sequential(nn.Conv2d(c, c, (3, 1), 1, (1, 0), bias=False), nn.BatchNorm2d(c))
        self.conv1x1 = nn.Sequential(nn.Conv2d(c, c, 1, 1, 0, bias=False), nn.BatchNorm2d(c))
        self.deployed_conv = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deployed_conv is not None:
            return self.deployed_conv(x)
        return self.conv3x3(x) + self.conv1x3(x) + self.conv3x1(x) + self.conv1x1(x)

    def convert_to_deploy(self):
        if self.deployed_conv is not None or not hasattr(self, "conv3x3"):
            return self
        with torch.no_grad():
            k33, b33 = fuse_conv_bn(self.conv3x3[0], self.conv3x3[1])
            k13, b13 = fuse_conv_bn(self.conv1x3[0], self.conv1x3[1])
            k31, b31 = fuse_conv_bn(self.conv3x1[0], self.conv3x1[1])
            k11, b11 = fuse_conv_bn(self.conv1x1[0], self.conv1x1[1])
            k = k33 + F.pad(k13, [0, 0, 1, 1]) + F.pad(k31, [1, 1, 0, 0]) + F.pad(k11, [1, 1, 1, 1])
            b = b33 + b13 + b31 + b11
            fused = nn.Conv2d(self.c, self.c, 3, 1, 1, bias=True).to(
                device=k.device, dtype=k.dtype
            )
            fused.weight.copy_(k)
            fused.bias.copy_(b)
            self.deployed_conv = fused.requires_grad_(False)
            for attr in ("conv3x3", "conv1x3", "conv3x1", "conv1x1"):
                if hasattr(self, attr):
                    delattr(self, attr)
        return self

    def switch_to_deploy(self):
        return self.convert_to_deploy()


class StarRepC3(nn.Module):
    """Star-gated Asymmetric Reparameterized C3 block (cohesive with HRNetStarFast)."""

    def __init__(self, in_channels: int, out_channels: int, num_blocks: int = 2, expansion: float = 0.5):
        super().__init__()
        hid = int(out_channels * expansion)
        self.conv1 = ConvNormAct(in_channels, hid, k=1)
        self.conv2 = ConvNormAct(in_channels, hid, k=1, act=False)
        self.blocks = nn.Sequential(*[
            nn.Sequential(AsymRepConv(hid), nn.SiLU(inplace=False)) for _ in range(num_blocks)
        ])
        self.conv3 = ConvNormAct(hid, out_channels, k=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.blocks(self.conv1(x))
        gate = torch.sigmoid(self.conv2(x))
        return self.conv3(feat * gate + feat)

    def convert_to_deploy(self):
        self.conv1.convert_to_deploy()
        self.conv2.convert_to_deploy()
        for block in self.blocks:
            for m in block:
                if hasattr(m, "convert_to_deploy"):
                    m.convert_to_deploy()
        self.conv3.convert_to_deploy()
        return self

    def switch_to_deploy(self):
        return self.convert_to_deploy()
