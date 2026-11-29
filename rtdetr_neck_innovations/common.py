import torch
import torch.nn as nn


def fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d):
    """Fuse Conv2d and BatchNorm2d weights/bias for deployment (dtype-safe & no_grad)."""
    with torch.no_grad():
        w = conv.weight
        std = (bn.running_var + bn.eps).sqrt()
        t = (bn.weight / std).reshape(-1, 1, 1, 1)
        fused_w = w * t
        b_conv = (
            torch.zeros(conv.out_channels, device=w.device, dtype=w.dtype)
            if conv.bias is None
            else conv.bias
        )
        fused_b = (b_conv - bn.running_mean) * (bn.weight / std) + bn.bias
        return fused_w, fused_b


class ConvNormAct(nn.Module):
    """Standard Conv2d + BatchNorm2d + SiLU block with lossless deploy BN fusion."""

    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1, p=None, g: int = 1, act: bool = True):
        super().__init__()
        p = k // 2 if p is None else p
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=False) if act else nn.Identity()
        self.fused = False

    def convert_to_deploy(self):
        if getattr(self, "fused", False) or not hasattr(self, "bn"):
            self.fused = True
            return self
        with torch.no_grad():
            w, b = fuse_conv_bn(self.conv, self.bn)
            fused_conv = nn.Conv2d(
                self.conv.in_channels,
                self.conv.out_channels,
                kernel_size=self.conv.kernel_size,
                stride=self.conv.stride,
                padding=self.conv.padding,
                dilation=self.conv.dilation,
                groups=self.conv.groups,
                bias=True,
            ).to(device=w.device, dtype=w.dtype)
            fused_conv.weight.copy_(w)
            fused_conv.bias.copy_(b)
            self.conv = fused_conv.requires_grad_(False)
            delattr(self, "bn")
        self.fused = True
        return self

    def switch_to_deploy(self):
        return self.convert_to_deploy()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "fused", False) or not hasattr(self, "bn"):
            return self.act(self.conv(x))
        return self.act(self.bn(self.conv(x)))
