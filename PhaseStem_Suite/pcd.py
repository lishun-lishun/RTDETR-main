"""PCD: Phase-Complete Downsampling, a drop-in replacement for a stride-2 3x3 convolution + BN + ReLU.

A stride-2 convolution evaluates one of the four sampling phases of every 2x2 cell. A target of a few pixels then lands
on a computed phase or between them, and its response changes when the image moves by one pixel. PCD evaluates every
phase and then decides, per cell, what to keep:

    z = ReLU(BN(W * x))                   dense response, stride 1 (the native kernel W, unchanged)
    P = max_{3x3, stride 2}(z)            peak branch: the strongest response in the neighbourhood, whatever its phase
    Q = B_{3x3, stride 2}(z)              smooth branch: fixed low-pass B = [1,2,1]^T [1,2,1] / 16 (anti-aliasing)
    D = P - Q >= 0                        peakedness: large on a compact bright target, about 0 on flat or textured areas
    y = Q + sigmoid(a * D + b) * D        peak-aware gate, a and b per channel, zero-initialised (y = (P + Q) / 2 at start)

mode "peak" returns P, mode "smooth" returns Q, mode "adaptive" the gated mix. The gate is a per-channel affine map of
D followed by a sigmoid: 2 parameters per channel, no convolution. Where a channel learns a > 0 it keeps the peak at
compact targets and the low-pass elsewhere.

Related work (the components are known, cite them): ConvBlurPool / anti-aliased CNNs (Zhang, ICML 2019) = mode
"smooth"; mixed and gated max/average pooling (Lee et al., AISTATS 2016) mixes the two with a gate computed from the
input window; LIP (Gao et al., ICCV 2019) and learnable polyphase sampling (Rojas-Gomez et al., NeurIPS 2022) learn
the pooling weights or the phase. PCD differs in (1) the dense, all-phase response before decimation at the stride-2
convolutions that feed P3, and (2) a gate driven by the peak-minus-low-pass difference D, i.e. by how compact the
response is, aimed at targets of a few pixels.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from PhaseFDR_Suite.core import blur_kernel
from ultralytics.nn.modules.block import ConvNormLayer

MODES = ("peak", "smooth", "adaptive")


class PCD(ConvNormLayer):
    """Created from a native stride-2 ConvNormLayer by `convert`; keeps `conv`, `norm`, `act` and their parameter names."""

    def decimate(self, z):
        if self.mode == "peak":
            return F.max_pool2d(z, 3, 2, 1)
        q = F.conv2d(z, self.pcd_kernel.to(z.dtype), stride=2, padding=1, groups=z.shape[1])
        if self.mode == "smooth":
            return q
        d = F.max_pool2d(z, 3, 2, 1) - q
        return q + torch.sigmoid(self.gate_a.to(z.dtype) * d + self.gate_b.to(z.dtype)) * d

    def forward(self, x):
        return self.decimate(self.act(self.norm(self.conv(x))))

    def forward_fuse(self, x):
        return self.decimate(self.act(self.conv(x)))

    def gate(self, x):
        """Mean gate value per channel for an input batch (analysis only; 'adaptive' mode)."""
        z = self.act(self.norm(self.conv(x))) if hasattr(self, "norm") else self.act(self.conv(x))
        q = F.conv2d(z, self.pcd_kernel.to(z.dtype), stride=2, padding=1, groups=z.shape[1])
        return torch.sigmoid(self.gate_a * (F.max_pool2d(z, 3, 2, 1) - q) + self.gate_b)


def convert(cn, mode):
    """Turn a native stride-2 3x3 ConvNormLayer with ReLU into PCD in place. Native parameters are untouched."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if type(cn) is not ConvNormLayer or cn.conv.stride != (2, 2) or cn.conv.kernel_size != (3, 3) or not isinstance(cn.act, nn.ReLU):
        raise TypeError("Expected a stride-2 3x3 ConvNormLayer with ReLU")
    c, dev = cn.conv.out_channels, cn.conv.weight.device
    cn.__class__ = PCD
    cn.conv.stride = (1, 1)
    cn.mode = mode
    cn.register_buffer("pcd_kernel", blur_kernel(c).to(dev), persistent=False)
    if mode == "adaptive":
        cn.gate_a = nn.Parameter(torch.zeros(1, c, 1, 1, device=dev))
        cn.gate_b = nn.Parameter(torch.zeros(1, c, 1, 1, device=dev))
    return cn
