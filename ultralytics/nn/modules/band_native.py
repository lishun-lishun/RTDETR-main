"""Exp32 variants for independent P2 transfer and P3 fusion ablations."""

import torch
from torch import nn
from torch.nn import functional as F

from .conv import Conv, RepConv
from .exp28_plus import HRNetRepStarFast


class BandFold(nn.Module):
    """Normalize each Haar band independently, then fold the four linear paths at deployment."""

    def __init__(self, projection):
        super().__init__()
        out, packed = projection.weight.shape[:2]
        self.mix = nn.Parameter(projection.weight.detach().reshape(out, 4, packed // 4).transpose(0, 1).contiguous())
        basis = torch.tensor([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]])
        self.register_buffer("basis", basis.reshape(4, 1, 1, 2, 2).float() * 0.5)
        self.norm = nn.BatchNorm2d(4 * out)
        nn.init.zeros_(self.norm.weight)

    def kernels(self):
        return self.mix[..., None, None] * self.basis

    @torch.no_grad()
    def switch_to_deploy(self):
        if hasattr(self, "deploy"):
            return
        _, out, inputs = self.mix.shape
        bn = self.norm
        scale = bn.weight * torch.rsqrt(bn.running_var + bn.eps)
        bias = bn.bias - scale * bn.running_mean
        kernel = self.kernels() * scale.view(4, out, 1, 1, 1)
        self.deploy = nn.Conv2d(inputs, out, 2, stride=2).to(self.mix)
        self.deploy.weight.copy_(kernel.sum(0))
        self.deploy.bias.copy_(bias.view(4, out).sum(0))
        self.deploy.requires_grad_(False)
        del self.mix, self.basis, self.norm

    def forward(self, p2, p3):
        h, w = p2.shape[-2:]
        if h % 2 or w % 2:
            p2 = F.pad(p2, (0, w % 2, 0, h % 2), mode="replicate")
        if hasattr(self, "deploy"):
            delta = self.deploy(p2)
        else:
            bands = F.conv2d(p2, self.kernels().flatten(0, 1), stride=2)
            delta = self.norm(bands).unflatten(1, (4, -1)).sum(1)
        if delta.shape[-2:] != p3.shape[-2:]:
            delta = F.interpolate(delta, size=p3.shape[-2:], mode="nearest")
        return F.relu(p3 + delta)


class BandRepStarFast(HRNetRepStarFast):
    def __init__(self, pretrained=True, pretrained_path=None):
        super().__init__(pretrained, pretrained_path)
        self.p2_fold_to_p3 = BandFold(self.p2_fold_to_p3.fold_proj[0])


class NativeResidualFusion(nn.Module):
    """Keep the native P3 slice and use a local residual around the mixed-scale path."""

    def __init__(self, channels, out=256, evidence=64, width=96, repeats=2):
        super().__init__()
        fine, coarse = channels
        if not fine < evidence < out:
            raise ValueError("Expected P3 channels < evidence channels < output channels")
        self.extra = evidence - fine
        self.fine = Conv(fine, self.extra + width, 1, act=False)
        self.coarse = Conv(coarse, width, 1, act=False)
        self.refine = nn.Sequential(*(RepConv(width, width) for _ in range(repeats)))
        self.out = Conv(width, out - evidence, 1)

    def forward(self, inputs):
        p3, y4 = inputs
        projected = self.fine(p3)
        extra, local = projected.split((self.extra, projected.size(1) - self.extra), dim=1)
        context = F.interpolate(self.coarse(y4), size=p3.shape[-2:], mode="nearest")
        fused = self.out(local + self.refine(local + context))
        return torch.cat((p3, extra, fused), dim=1)
