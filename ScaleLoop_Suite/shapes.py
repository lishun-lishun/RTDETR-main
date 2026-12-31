"""Learned shapes: every filter learns how much of each spatial pattern it uses, and all scales share the content.

A 3x3 kernel is the sum of nine fixed orthonormal cosine patterns E_a (mean, two slopes, curvatures, fine structure). With the shared content V of the
balanced convolution (one V for all places that share a kernel in FNG)
    W = c sum_a (1 + r u_a) (V E_a) E_a ,      r = sqrt(4608 / 9)
the nine numbers u of a filter are trained next to V. u = 0 is FNG exactly. r is the rule of the balanced convolution, sqrt(F / fan_in), for the nine
inputs of u, so the sizes turn at the same relative speed as the kernels. For inference `plain` turns every layer into one ordinary convolution.

Why. The patterns are learned at very different speeds (largest over smallest 4 to 14 on DUT, TIB-Net and Det-Fly), and the energy a trained R18 gives to
the mean pattern against the fine ones differs by 3.9 to 13.3 between S3 and S5; a shared kernel alone cannot adjust it quickly.
The learned sizes make most filters sharper. Augmented training images are blurrier than evaluation images, so the gain is lost on DUT-Anti-UAV unless one
of two remedies is used:
  detail normalisation (detail_norm.py)   the first layer gives every image the same sharpness; the sizes stay free (arm FSN)
  locked sharpness   the nine patterns form five bands of equal order i + j, {00} {01 10} {02 11 20} {12 21} {22}. The sizes of a filter are divided by their
                     rms inside the band, so every band keeps the energy factor 1 of FNG and only the split inside a band, the orientation, is learned.
                     "locked" in all layers (arm FSL), "locked-early" in the layers of stride 2 and 4 only (arm FSQ), where the sharpness of the image enters.

Built on DBB (Ding et al., CVPR 2021) and OREPA (Hu et al., CVPR 2022), which write a kernel as a sum of patterns with learned sizes. New here: the content is
shared by all scales, the sizes follow the speed rule of the balanced convolution, and the sharpness of the input or of the filters is fixed.
"""

import functools
import math

import torch
import torch.nn as nn

from BalanceConv_Suite.core import BalancedConv2d, balance_

CHOICES = (None, "learned", "locked", "locked-early")
EARLY = range(5)  # stem and S2
BACKBONE = range(8)
BANDS = ((0,), (1, 3), (2, 4, 6), (5, 7), (8,))
PYRAMID = range(8, 26)
RATE = math.sqrt(4608 / 9)


@functools.lru_cache(maxsize=16)
def patterns(device="cpu", dtype=torch.float64):
    """The nine patterns, one per row, computed in double precision (no buffer: it would lose digits when a checkpoint is saved in half precision)."""
    with torch.inference_mode(False):
        c = torch.tensor([[math.cos(math.pi * (j + 0.5) * u / 3) for j in range(3)] for u in range(3)], dtype=torch.float64)
        c = c / c.norm(dim=1, keepdim=True)
        return torch.einsum("ua,vb->uvab", c, c).reshape(9, 9).to(device, dtype)


class ShapedConv2d(BalancedConv2d):
    """Balanced 3x3 convolution with learned sizes of the nine patterns, one set per filter."""

    def change(self, dtype):
        """Size of every pattern minus 1, (filters, 9)."""
        return RATE * self.shape.to(dtype)

    @property
    def weight(self):
        with torch.autocast(self.latent.device.type, enabled=False):
            v = self.latent if self.latent.dtype != torch.float16 else self.latent.float()
            e = patterns(v.device, v.dtype)
            w = (v + (((v.flatten(2) @ e.T) * self.change(v.dtype).unsqueeze(1)) @ e).view_as(v)) * self.scale
            return w.to(self.latent.dtype)


@functools.lru_cache(maxsize=16)
def _bands(device, dtype):
    """(9, 9) matrix that averages inside every band; a mask without the bands of one pattern, whose size cannot change (gradient exactly 0)."""
    with torch.inference_mode(False):
        mean = torch.zeros(9, 9, dtype=torch.float64)
        for b in BANDS:
            mean[[[i] for i in b], list(b)] = 1 / len(b)
        return mean.to(device, dtype), (mean.diagonal() < 1).to(device, dtype)


class LockedConv2d(ShapedConv2d):
    """The learned sizes cannot change the sharpness of a filter."""

    def change(self, dtype):
        mean, free = _bands(self.shape.device, dtype)
        s = 1 + RATE * self.shape.to(dtype) * free
        return s / (s.square() @ mean).clamp_min(1e-4).sqrt() - 1


def _is_3x3(m):
    return m.kernel_size == (3, 3) and m.groups == 1


def shape_(m, sizes=None):
    if type(m) is not BalancedConv2d or not _is_3x3(m) or m.gain:
        raise TypeError("Expected a balanced 3x3 convolution without gain")
    m.shape = nn.Parameter(torch.zeros(m.out_channels, 9, device=m.latent.device)) if sizes is None else sizes
    m.__class__ = ShapedConv2d
    return m


def attach_shapes(model, sizes="learned"):
    """After everything that shares weights: all 3x3 convolutions of the backbone and the pyramid. Places that share a kernel share its sizes."""
    layers = model.model
    first = [m for i in BACKBONE for m in layers[i].modules() if type(m) is BalancedConv2d and _is_3x3(m)]
    if not first:
        raise ValueError("sizes need the balanced backbone")
    rest = [m for part in (*(layers[i] for i in PYRAMID), layers[-1].input_proj) for m in part.modules() if type(m) is nn.Conv2d and _is_3x3(m)]
    kernels = [m.weight for m in rest]  # keeps the ids below alive
    shared = {}
    for m, w in zip(rest, kernels):
        balance_(m)  # c = 1: the pyramid keeps the start and the speed of its kernels
        m.latent = shared.setdefault(id(w), m.latent)
    own = {}
    for m in first + rest:
        k = id(m.latent)
        own[k] = shape_(m, own.get(k)).shape
    if sizes != "learned":
        early = {id(m) for i in EARLY for m in layers[i].modules()}
        for m in first + rest:
            if sizes == "locked" or id(m) in early:
                m.__class__ = LockedConv2d


def plain(model):
    """The inference form: ordinary convolutions."""
    for m in list(model.modules()):
        for n, c in list(m._modules.items()):
            if type(c) in (ShapedConv2d, LockedConv2d):
                m._modules[n] = c.merged()
    return model
