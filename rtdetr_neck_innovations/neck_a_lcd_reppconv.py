import torch
import torch.nn as nn
import torch.nn.functional as F
from .common import ConvNormAct, fuse_conv_bn


class LocalContrastEnhance(nn.Module):
    """Zero-conv-param Local Contrast Differential Enhancement (LCDE).
    Highlights tiny UAV targets against uniform sky/cluttered backgrounds.
    """

    def __init__(self, channels: int, kernel_size: int = 3, init_gamma: float = 0.1):
        super().__init__()
        self.pool = nn.AvgPool2d(kernel_size, stride=1, padding=kernel_size // 2)
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), init_gamma))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.gamma * (x - self.pool(x))


class RepPConvBlock(nn.Module):
    """Reparameterized Partial Convolution Block.
    Applies Rep3x3+1x1 on 50% channels while keeping 50% channels as identity
    to preserve high-resolution backbone details (e.g., HRNetStarFast).
    """

    def __init__(self, c: int, ratio: float = 0.5):
        super().__init__()
        self.c_p = int(c * ratio)
        self.c_id = c - self.c_p
        self.conv3x3 = nn.Sequential(
            nn.Conv2d(self.c_p, self.c_p, 3, 1, 1, bias=False),
            nn.BatchNorm2d(self.c_p),
        )
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(self.c_p, self.c_p, 1, 1, 0, bias=False),
            nn.BatchNorm2d(self.c_p),
        )
        self.pw = ConvNormAct(c, c, k=1, s=1, act=True)
        self.act = nn.SiLU(inplace=False)
        self.deployed_conv = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = torch.split(x, [self.c_p, self.c_id], dim=1)
        if self.deployed_conv is not None:
            y1 = self.act(self.deployed_conv(x1))
        else:
            y1 = self.act(self.conv3x3(x1) + self.conv1x1(x1))
        return self.pw(torch.cat([y1, x2], dim=1)) + x

    def convert_to_deploy(self):
        if self.deployed_conv is None and hasattr(self, "conv3x3") and hasattr(self, "conv1x1"):
            with torch.no_grad():
                k3, b3 = fuse_conv_bn(self.conv3x3[0], self.conv3x3[1])
                k1, b1 = fuse_conv_bn(self.conv1x1[0], self.conv1x1[1])
                k1_pad = F.pad(k1, [1, 1, 1, 1])
                fused = nn.Conv2d(self.c_p, self.c_p, 3, 1, 1, bias=True).to(
                    device=k3.device, dtype=k3.dtype
                )
                fused.weight.copy_(k3 + k1_pad)
                fused.bias.copy_(b3 + b1)
                self.deployed_conv = fused.requires_grad_(False)
                delattr(self, "conv3x3")
                delattr(self, "conv1x1")
        self.pw.convert_to_deploy()
        return self

    def switch_to_deploy(self):
        return self.convert_to_deploy()


class LCDRepPConvC3(nn.Module):
    """Drop-in replacement for RT-DETR CCFM RepC3."""

    def __init__(self, in_channels: int, out_channels: int, num_blocks: int = 2,
                 expansion: float = 0.5, use_lcde: bool = True):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.lcde = LocalContrastEnhance(in_channels) if use_lcde else nn.Identity()
        self.conv1 = ConvNormAct(in_channels, hidden_channels, k=1)
        self.conv2 = ConvNormAct(in_channels, hidden_channels, k=1)
        self.bottlenecks = nn.Sequential(*[RepPConvBlock(hidden_channels) for _ in range(num_blocks)])
        self.conv3 = (
            ConvNormAct(hidden_channels, out_channels, k=1)
            if hidden_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.lcde(x)
        x_1 = self.bottlenecks(self.conv1(x))
        x_2 = self.conv2(x)
        return self.conv3(x_1 + x_2)

    def convert_to_deploy(self):
        self.conv1.convert_to_deploy()
        self.conv2.convert_to_deploy()
        for m in self.bottlenecks:
            if hasattr(m, "convert_to_deploy"):
                m.convert_to_deploy()
        if hasattr(self.conv3, "convert_to_deploy"):
            self.conv3.convert_to_deploy()
        return self

    def switch_to_deploy(self):
        return self.convert_to_deploy()
