"""Shapes that follow the picture: the first convolution scales the nine spatial patterns of its kernels for every image. Part of the network, the same
computation in training and at inference, no random numbers and no parameters of its own.

The first layer of FNG with learned shapes (shapes.py) is a sum over the nine cosine patterns E_ij, i along y and j along x, of order 0 (mean), 1 (slope)
and 2 (curvature). Here the size of a pattern has two factors, one learned by the filter and one computed from the image:
    y_f = c sum_ij (1 + r u_f,ij) g_i(x) h_j(x) <V_f, E_ij> (E_ij * x)
The image itself is not changed and the kernels stay 3x3.

Factors. Along each axis the rms of three responses of the luma is read: a wide slope w = [-1 -2 0 2 1] / sqrt 10, the slope s = [-1 0 1] / sqrt 2 and the
curvature k = [1 -2 1] / sqrt 6. Then
    g_0 = 1,    g_1 = w / s * e^m1,    g_2 = w / k * e^m2
so slopes and curvatures reach the filters in a fixed proportion to the coarse structure of the image, however blurred it is. Contrast leaves g alone.
Why: the affine augmentation interpolates a training image a second time, so training images are blurrier than evaluation images, and the loss never sees
an evaluation image. That is also why g is computed and not predicted by a small network as in dynamic convolutions (CondConv, ODConv, FDConv).

No target. Any other m1, m2 is the same function with other sizes u, so the network learns the proportions, one set per filter. m only decides where training
starts and where the limits lie: g = 1, the first layer of FNG, for an ideal picture with the spectrum 1 / f^2 half an interpolation later
(reports/owner_20261230/patref.py). The limits e^-1 .. e^1.5 per axis are those of the detail normalisation in arm FSN.

Form. The nine responses of each colour (27 fixed maps), one factor per image and pattern, then a 1x1 convolution with the learned coefficients. It equals one
3x3 kernel per image (`kernels`). It stays in the fused model; everything else becomes plain convolutions as before.
"""

import functools
import math

import torch
import torch.nn.functional as F

from ScaleLoop_Suite.shapes import ShapedConv2d, patterns
from ultralytics.nn.modules.block import ConvNormLayer

CHOICES = (None, "first")
MIDDLE = (-0.2536, -0.7520)  # ln(s / w), ln(k / w) of the ideal picture; halfway between no and one more bilinear interpolation
LOW, HIGH = -1.0, 1.5  # limits of ln g
STEP = 5  # every 5th line is read; no common factor with 2, 4, 8
LUMA = (0.299, 0.587, 0.114)
NOISE = sum(v * v for v in LUMA) / 12  # energy that rounding to 8 bits gives every response, grey levels squared
TAPS = ([-1 / 10**0.5, -2 / 10**0.5, 0.0, 2 / 10**0.5, 1 / 10**0.5], [0.0, -1 / 2**0.5, 0.0, 1 / 2**0.5, 0.0], [0.0, 1 / 6**0.5, -2 / 6**0.5, 1 / 6**0.5, 0.0])


@functools.lru_cache(maxsize=16)
def _reader(device, dtype):
    """RGB in 0 .. 1 -> wide slope, slope and curvature of the luma in grey levels, along x."""
    with torch.inference_mode(False):
        k = torch.tensor(TAPS, dtype=torch.float64).view(3, 1, 1, 5) * 255 * torch.tensor(LUMA, dtype=torch.float64).view(1, 3, 1, 1)
        return k.to(device, dtype)


@functools.lru_cache(maxsize=16)
def _bank(device, dtype):
    """The nine patterns for each of the three colours, (27, 1, 3, 3)."""
    with torch.inference_mode(False):
        return patterns(device, torch.float64).view(9, 1, 3, 3).repeat(3, 1, 1, 1).to(dtype)


def factors(x):
    """ln g of every image, (B, 2, 3): axis y, x; order 0, 1, 2."""
    out = []
    for lines in (x[:, :, :, 1::STEP].transpose(2, 3), x[:, :, 1::STEP]):
        lines = lines if lines.dtype == torch.float64 else lines.float()  # the squares need FP32 also in an FP16 model
        e = (F.conv2d(lines, _reader(lines.device, lines.dtype)).square().mean((2, 3)) + NOISE).log() / 2
        out.append(torch.stack([torch.zeros_like(e[:, 0]), e[:, 0] - e[:, 1] + MIDDLE[0], e[:, 0] - e[:, 2] + MIDDLE[1]], 1))
    return torch.stack(out, 1).clamp(LOW, HIGH)


def pattern_gains(x):
    """Factor of each of the nine patterns, (B, 9)."""
    with torch.no_grad(), torch.autocast(x.device.type, enabled=False):
        g = factors(x).exp()
        return (g[:, 0, :, None] * g[:, 1, None, :]).flatten(1)


def kernels(weight, x):
    """The 3x3 kernels that every image gets, (B, filters, 3, 3, 3): the definition, used by the tests and for figures."""
    e = patterns(weight.device, weight.dtype)
    return ((weight.flatten(2) @ e.T)[None] * pattern_gains(x).to(weight.dtype)[:, None, None]).matmul(e).unflatten(3, (3, 3))


class AdaptiveShapesLayer(ConvNormLayer):
    """The first ConvNormLayer; it stays when BatchNorm is fused into the kernel."""

    def respond(self, x):
        conv, w = self.conv, self.conv.weight
        with torch.autocast(x.device.type, enabled=False):
            v = w.float() if w.dtype == torch.float16 else w
            c = (v.flatten(2) @ patterns(v.device, v.dtype).T).flatten(1).to(w.dtype)[:, :, None, None]  # size of every pattern in every filter
        z = F.conv2d(x, _bank(x.device, x.dtype), stride=conv.stride, padding=conv.padding, groups=3)
        return F.conv2d(z * pattern_gains(x).to(z.dtype).repeat(1, 3)[:, :, None, None], c, conv.bias)

    def forward(self, x):
        return self.act(self.norm(self.respond(x)))

    def forward_fuse(self, x):
        return self.act(self.respond(x))


def attach_adaptive(model):
    """After the learned sizes: they take the place of a target."""
    first = model.model[0]
    if type(first) is not ConvNormLayer or type(first.conv) is not ShapedConv2d or first.conv.in_channels != 3 or first.conv.padding != (1, 1):
        raise TypeError("Expected the native first layer with learned sizes")
    first.__class__ = AdaptiveShapesLayer
