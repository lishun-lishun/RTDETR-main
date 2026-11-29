import torch
import torch.nn as nn
from .common import ConvNormAct, fuse_conv_bn


class MaxConvDown(nn.Module):
    """Lossless peak-preserving downsampling (replaces strided 3x3 Conv or Haar in PAN)."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        mid = out_channels // 2
        self.branch_pool = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            ConvNormAct(in_channels, mid, k=1),
        )
        self.branch_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, stride=2, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            ConvNormAct(in_channels, out_channels - mid, k=1),
        )
        self.fused = False

    def convert_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        self.branch_pool[1].convert_to_deploy()
        if len(self.branch_conv) == 3 and isinstance(self.branch_conv[0], nn.Conv2d) and isinstance(self.branch_conv[1], nn.BatchNorm2d):
            with torch.no_grad():
                conv_dw, bn_dw, pw = self.branch_conv[0], self.branch_conv[1], self.branch_conv[2]
                w, b = fuse_conv_bn(conv_dw, bn_dw)
                fused_dw = nn.Conv2d(
                    conv_dw.in_channels,
                    conv_dw.out_channels,
                    kernel_size=conv_dw.kernel_size,
                    stride=conv_dw.stride,
                    padding=conv_dw.padding,
                    groups=conv_dw.groups,
                    bias=True,
                ).to(device=w.device, dtype=w.dtype)
                fused_dw.weight.copy_(w)
                fused_dw.bias.copy_(b)
                fused_dw.requires_grad_(False)
                pw.convert_to_deploy()
                self.branch_conv = nn.Sequential(fused_dw, pw)
        else:
            for m in self.branch_conv:
                if hasattr(m, "convert_to_deploy"):
                    m.convert_to_deploy()
        self.fused = True
        return self

    def switch_to_deploy(self):
        return self.convert_to_deploy()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.branch_pool(x), self.branch_conv(x)], dim=1)
