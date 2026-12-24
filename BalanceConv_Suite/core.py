"""Balanced convolution with a training-only detail gain, for a detector that is trained from scratch. No cost at inference.

Two measured defects of the native RT-DETR-R18 trained from scratch on DUT-Anti-UAV (val only, native recipe):
  * The early convolutions hardly learn. Kaiming initialisation gives a layer weights of size 1 / sqrt(3 fan_in): 0.110 in the
    first convolution, 0.0085 in S5. AdamW moves every weight by about the learning rate per step, whatever its size, so S5
    turns 13 times faster than the first convolution. After 200 epochs the first convolution still has a cosine of 0.95 with
    its random start (relative change 0.32; S5: 3.5).
  * Training images are blurrier than evaluation frames, because the affine augmentation interpolates a second time, and the
    network never sees an error signal for it. On frozen native R18 removing 40 % of the finest detail of the evaluation frame
    gives +0.37 .. +0.68 AP50:95 (6 of 6 weights, epochs 50 to 200), mostly below 16 px.

BalancedConv2d   y = (c V) * x.  V is what the optimiser sees; it starts at one common size in every layer, and the constant
                 c = sqrt(F / fan_in) (F: fan-in of the last stage) restores the native start, so the initial function is that of
                 native R18 while every layer turns at the same relative speed.
detail gain      The first convolution reads  (1 + g_x D_x)(1 + g_y D_y) x  with D = 1 - [1 2 1]/4 along one axis and one random
                 pair (g_x, g_y) per training image. By associativity this is a random expansion of its kernel to 5x5. At
                 inference g = 0.
`merge` turns both into the plain convolution c V: the deployed graph is native R18.

`attach` changes a native model in place. New random numbers come from an isolated generator; the default random stream is not
advanced. The loss, the neck and the decoder are the native ones.
"""

import math

import torch
import torch.nn as nn

from ultralytics.nn.modules.head import RTDETRDecoder
from ultralytics.nn.tasks import RTDETRDetectionModel

SCOPES = {"stem": 3, "backbone": 8}  # first layer id that is no longer balanced
DEFAULTS = dict(balance=None, gain=None)


def settings(cfg):
    cfg = dict(DEFAULTS, **(cfg or {}))
    if set(cfg) != set(DEFAULTS):
        raise ValueError(f"Unknown keys {sorted(set(cfg) - set(DEFAULTS))}")
    if cfg["balance"] not in (None, *SCOPES):
        raise ValueError(f"balance must be None or one of {tuple(SCOPES)}")
    if cfg["gain"] is not None:
        cfg["gain"] = [float(v) for v in cfg["gain"]]
        if len(cfg["gain"]) != 2 or not -1 < cfg["gain"][0] < cfg["gain"][1]:
            raise ValueError("gain must be a range (low, high) with -1 < low < high")
    if cfg["balance"] is None and cfg["gain"] is None:
        raise ValueError("Enable balance or gain; use the native model otherwise")
    return cfg


def detail(x, axis):
    """x minus its [1 2 1]/4 average along `axis` (2 or 3), replicated at the border."""
    n = x.shape[axis]
    before = torch.cat([x.narrow(axis, 0, 1), x.narrow(axis, 0, n - 1)], axis)
    after = torch.cat([x.narrow(axis, 1, n - 1), x.narrow(axis, n - 1, 1)], axis)
    return x / 2 - (before + after) / 4


def detail_gain(x, g):
    """(1 + g_x D_x)(1 + g_y D_y) x, one pair g (B, 2) per image."""
    for i, axis in enumerate((3, 2)):
        x = x + g[:, i].view(-1, 1, 1, 1).to(x.dtype) * detail(x, axis)
    return x


class BalancedConv2d(nn.Conv2d):
    """Convolution with weight c V. `weight` stays readable (fusing, export); the trained parameter is `latent`."""

    @property
    def weight(self):
        return self.latent * self.scale

    def forward(self, x):
        if self.training and self.gain:
            if self._rng is None:
                self._rng = torch.Generator(x.device).manual_seed(self.gain_seed)
            with torch.no_grad():
                r = torch.rand(len(x), 3, device=x.device, generator=self._rng)[:, :2]  # the third number keeps the stream of the first runs
                x = detail_gain(x, self.gain[0] + (self.gain[1] - self.gain[0]) * r)
        return self._conv_forward(x, self.weight, self.bias)

    def merged(self):
        m = nn.Conv2d(self.in_channels, self.out_channels, self.kernel_size, self.stride, self.padding, self.dilation, self.groups,
                      self.bias is not None, self.padding_mode, device="meta").to_empty(device=self.latent.device)
        m.weight = nn.Parameter(self.weight.detach().clone(), requires_grad=self.latent.requires_grad)
        if self.bias is not None:
            m.bias = nn.Parameter(self.bias.detach().clone(), requires_grad=self.bias.requires_grad)
        return m.train(self.training)

    def __getstate__(self):
        return dict(self.__dict__, _rng=None)  # a generator can be neither copied to the EMA nor saved


def balance_(conv, scale=1.0, gain=None, seed=0):
    """Turn a native convolution into the operator in place; the function is unchanged up to rounding."""
    if type(conv) is not nn.Conv2d or conv.padding_mode != "zeros":
        raise TypeError("Expected a plain convolution")
    w = conv._parameters.pop("weight")
    conv.latent = nn.Parameter(w.detach() / scale)
    conv.scale, conv.gain, conv.gain_seed, conv._rng = float(scale), gain, int(seed), None
    conv.__class__ = BalancedConv2d
    return conv


def fan_in(conv):
    return conv.in_channels // conv.groups * math.prod(conv.kernel_size)


def merge(model):
    """Plain convolutions with the trained weights: the graph that is deployed."""
    for m in list(model.modules()):
        for n, c in list(m.named_children()):
            if type(c) is BalancedConv2d:
                setattr(m, n, c.merged())
    return model


class BalancedModel(RTDETRDetectionModel):
    """Native loss and prediction. `balance_cfg` records the structure."""

    def fuse(self, verbose=True):
        merge(self)
        return super().fuse(verbose)


def attach(model, cfg, seed=0):
    cfg = settings(cfg)
    if type(model) is not RTDETRDetectionModel or type(model.model[-1]) is not RTDETRDecoder:
        raise TypeError("Expected the native RT-DETR-R18")
    layers = model.model
    reference = max(fan_in(m) for m in layers[7].modules() if isinstance(m, nn.Conv2d))
    if cfg["balance"]:
        for i in range(SCOPES[cfg["balance"]]):
            for m in list(layers[i].modules()):
                if type(m) is nn.Conv2d and m.groups == 1 and m.weight.abs().max() > 0:  # zero-initialised residuals stay as they are
                    balance_(m, max(1.0, math.sqrt(reference / fan_in(m))))
    if cfg["gain"]:
        first = layers[0].conv
        if type(first) is nn.Conv2d:
            balance_(first)
        first.gain, first.gain_seed = cfg["gain"], 110_000 + int(seed)
    model.__class__ = BalancedModel
    model.balance_cfg = cfg
    model.yaml["balance_conv"] = dict(cfg)  # recorded in every checkpoint
    return cfg
