import torch
import torch.nn as nn
from .common import ConvNormAct


class DynamicTanh(nn.Module):
    """Dynamic Tanh (DyT) replacing LayerNorm to remove mean/var sync overhead."""

    def __init__(self, channels: int, init_alpha: float = 0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1, 1) * init_alpha)
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * torch.tanh(self.alpha * x) + self.bias


class DyTStripAIFI(nn.Module):
    """O(H+W) Axial Strip Global Context Encoder replacing heavy S5 AIFI Transformer."""

    def __init__(self, d_model: int = 256, expand: int = 2):
        super().__init__()
        self.norm1 = DynamicTanh(d_model)
        self.h_conv = nn.Conv2d(d_model, d_model, (1, 5), padding=(0, 2), groups=d_model)
        self.v_conv = nn.Conv2d(d_model, d_model, (5, 1), padding=(2, 0), groups=d_model)
        self.proj = ConvNormAct(d_model, d_model, k=1, act=False)

        self.norm2 = DynamicTanh(d_model)
        hid = d_model * expand
        self.ffn = nn.Sequential(
            nn.Conv2d(d_model, hid, 1, bias=False),
            nn.SiLU(inplace=False),
            nn.Conv2d(hid, hid, 3, padding=1, groups=hid, bias=False),
            nn.SiLU(inplace=False),
            nn.Conv2d(hid, d_model, 1, bias=False),
        )

    def convert_to_deploy(self):
        self.proj.convert_to_deploy()
        return self

    def switch_to_deploy(self):
        return self.convert_to_deploy()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_n = self.norm1(x)
        h_ctx = self.h_conv(x_n.mean(dim=2, keepdim=True))
        v_ctx = self.v_conv(x_n.mean(dim=3, keepdim=True))
        attn = torch.sigmoid(self.proj(h_ctx + v_ctx))
        x = x + x_n * attn
        x = x + self.ffn(self.norm2(x))
        return x
