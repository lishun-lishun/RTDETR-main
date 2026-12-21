"""Mirror-phase backbone front and two necks for the native RT-DETR-R18. Evidence: reports/second_view_20261221.

Front (stem, S2, S3, shared weights, two copies of the image, merged after S3)
  "shared"  the second copy is shifted by one pixel along the diagonal (D of PhaseConv_Suite, imported from there)
  "mirror"  the second copy is mirrored left-right and shifted down by one row. With an even width the stride-8 cells of the
            un-mirrored copy are centred on 8j + 7; rolled by one cell they are centred on 8j - 1, beside the cells 8j of the first
            copy. One extra pass thus gives the complementary sampling phase and a mirrored view. This holds for the convolutions;
            the 2x2 average-pool shortcut of S3 is centred on 8j + 2 in the first copy and on 8j - 3 in the second one.
            Mirroring exchanges the meaning of left-edge and right-edge channels, so out = (a + P b) / 2 with a learned 1x1 P.
            P starts as the exchange of the two channel halves (the regular representation of the mirror group): channel i + c/2
            can become the mirrored version of channel i, and no channel is forced to be mirror-symmetric.
Neck, both on top of TDN (PhaseFDR_Suite, no bottom-up PAN behind P3)
  bottom_up  the PAN blocks move in FRONT of the top-down path: S3 -> S4 -> S5 refine the laterals, then everything flows to P3,
             the only level the decoder uses. Zero-initialised residuals.
  global16   global self-attention on the stride-16 map Y4, zero-initialised residual.

`attach` changes a native model in place; every native parameter that remains keeps its name and initial value.
"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from PhaseConv_Suite.core import LiftConvNorm, PhaseMergeBlocks, _attach_front
from PhaseFDR_Suite import core as base
from ultralytics.nn.modules import AIFI, Conv
from ultralytics.nn.modules.block import Blocks, ConvNormLayer
from ultralytics.nn.tasks import RTDETRDetectionModel

FIRST, S3, S4, S5, L5, L4, Y4 = 0, 5, 6, 7, 8, 12, 15  # layer ids in rtdetr-r18.yaml
DEFAULTS = dict(front=None, tdn=False, bottom_up=False, global16=False)


def settings(cfg):
    cfg = dict(DEFAULTS, **(cfg or {}))
    if set(cfg) != set(DEFAULTS):
        raise ValueError(f"Unknown keys {sorted(set(cfg) - set(DEFAULTS))}")
    if cfg["front"] not in (None, "shared", "mirror"):
        raise ValueError("front must be None, 'shared' or 'mirror'")
    if (cfg["bottom_up"] or cfg["global16"]) and not cfg["tdn"]:
        raise ValueError("bottom_up and global16 replace the PAN, so they need tdn")
    if not (cfg["front"] or cfg["tdn"]):
        raise ValueError("Enable at least one mechanism; use the native model otherwise")
    return cfg


def shift(x, dx, dy):
    return F.pad(x, (dx, 0, dy, 0), mode="replicate")[:, :, :x.shape[2], :x.shape[3]]


def zero_conv(c, device):
    m = nn.Conv2d(c, c, 1, device=device)
    nn.init.zeros_(m.weight)
    nn.init.zeros_(m.bias)
    return m


class MirrorLift(LiftConvNorm):
    """First layer: append the mirrored image (one row down) to the batch, then convolve both with the native kernel."""

    @staticmethod
    def lift(x):
        return torch.cat([x, shift(x, 0, 1).flip(3)])


class MirrorMerge(PhaseMergeBlocks):
    """S3 stage, then the un-mirrored second copy is aligned (one cell), translated by P and averaged with the first."""

    def forward(self, x):
        a, b = Blocks.forward(self, x).chunk(2)
        return (a + self.mirror_map(shift(b.flip(3), 1, 0))) / 2


class BottomUpLateral(Conv):
    """S5 lateral (layer 8). Reads S3, S4, S5, runs the bottom-up path and leaves the refined S4 lateral for layer 12."""

    def forward(self, x):
        p3, p4, p5 = x
        l4, l5 = plain(self.lateral4[0], p4), plain(self, p5)
        f4 = self.fuse4(torch.cat([self.down3(p3), l4], 1))
        self.lateral4[0].refined = l4 + self.out4(f4)
        return l5 + self.out5(self.fuse5(torch.cat([self.down4(f4), l5], 1)))

    forward_fuse = forward


class RefinedLateral(Conv):
    """S4 lateral (layer 12): its convolution already ran inside layer 8."""

    refined = None

    def forward(self, x):
        y, self.refined = self.refined, None  # nothing stays on the module, so it can be copied and saved
        return y

    forward_fuse = forward


def plain(m, x):
    x = m.conv(x)
    return m.act(m.bn(x) if hasattr(m, "bn") else x)


class Global16(nn.Module):
    """Pre-norm self-attention and feed-forward block on a stride-16 map with a zero-initialised output."""

    def __init__(self, c=256, ff=1024, heads=8):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(c), nn.LayerNorm(c)
        self.qkv, self.proj = nn.Linear(c, 3 * c), nn.Linear(c, c)
        self.ff = nn.Sequential(nn.Linear(c, ff), nn.GELU(), nn.Linear(ff, c))
        self.out = zero_conv(c, None)
        self.pos = {}

    def __getstate__(self):  # the position table is a cache
        return dict(super().__getstate__(), pos={})

    def forward(self, x):
        b, c, h, w = x.shape
        key = (h, w, x.dtype, x.device)
        if key not in self.pos:
            self.pos = {key: AIFI.build_2d_sincos_position_embedding(w, h, c).to(x)}
        t = x.flatten(2).transpose(1, 2)
        q, k, v = self.qkv(self.n1(t) + self.pos[key]).view(b, h * w, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        t = t + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, h * w, c))
        t = t + self.ff(self.n2(t))
        return x + self.out(t.transpose(1, 2).reshape(b, c, h, w))


class GlobalLateral(Conv):
    """Y4 convolution (layer 15) followed by Global16."""

    def forward(self, x):
        return self.global16(plain(self, x))

    forward_fuse = forward


def _attach_mirror(model):
    _attach_front(model, "shared", "mean")  # the checks and the pairing of the dual-phase front
    first, stage = model.model[FIRST], model.model[S3]
    first.__class__, stage.__class__ = MirrorLift, MirrorMerge
    c = stage.blocks[-1].branch2b.conv.out_channels
    p = stage.mirror_map = nn.Conv2d(c, c, 1, bias=False, device=first.conv.weight.device)
    with torch.no_grad():
        p.weight.copy_(torch.eye(c).roll(c // 2, 0)[:, :, None, None])


def _attach_bottom_up(model, pan, seed):
    """pan: layers 20-25 of the native model, taken before TDN replaced them."""
    layers = model.model
    l5, l4 = layers[L5], layers[L4]
    if type(l5) is not Conv or type(l4) is not Conv or l4.f != S4 or l5.f != -1:
        raise TypeError("Expected the native S4 and S5 laterals")
    dev = l5.conv.weight.device
    with base.isolated_rng(70_000 + int(seed)):
        down3 = Conv(128, 256, 3, 2).to(dev)
    down3.bn.eps, down3.bn.momentum = pan[0].bn.eps, pan[0].bn.momentum
    l5.__class__, l4.__class__ = BottomUpLateral, RefinedLateral
    l5.lateral4 = [l4]  # a list, so layer 12 stays registered only once
    l5.down3, l5.fuse4, l5.down4, l5.fuse5 = down3, pan[2], pan[3], pan[5]
    l5.out4, l5.out5 = zero_conv(256, dev), zero_conv(256, dev)
    l5.f = [S3, S4, -1]
    if not {S3, S4} <= set(model.save):
        raise RuntimeError("S3 or S4 is not saved")


def _attach_global16(model, seed):
    y4 = model.model[Y4]
    if type(y4) is not Conv:
        raise TypeError("Expected the native Y4 convolution")
    with base.isolated_rng(80_000 + int(seed)):
        g = Global16(y4.conv.out_channels)
    y4.__class__ = GlobalLateral
    y4.global16 = g.to(y4.conv.weight.device)


class MirrorPhaseModel(base.PhaseFDRModel):
    """Native loss. `phase_cfg` belongs to PhaseFDR_Suite, `front_cfg` records the structure."""


def attach(model, cfg, seed=0):
    cfg = settings(cfg)
    if type(model) is not RTDETRDetectionModel:
        raise TypeError("Expected the native RT-DETR-R18")
    native = {k: v.clone() for k, v in model.state_dict().items()}
    pan = [copy.deepcopy(model.model[i]) for i in base.PAN]
    with torch.random.fork_rng(devices=[]):  # new modules must not advance the stream that later draws use
        inner = base.attach(model, dict(tdn=True), seed) if cfg["tdn"] else dict(base.DEFAULTS)
        if cfg["front"] == "shared":
            _attach_front(model, "shared", "mean")
        elif cfg["front"] == "mirror":
            _attach_mirror(model)
        if cfg["bottom_up"]:
            _attach_bottom_up(model, pan, seed)
        if cfg["global16"]:
            _attach_global16(model, seed)
    model.__class__ = MirrorPhaseModel
    model.phase_cfg, model.front_cfg = inner, cfg
    model.yaml["mirror_phase"] = dict(cfg)
    state = model.state_dict()
    may = tuple(f"model.{i}." for i in base.PAN) + (".input_proj.1.", ".input_proj.2.") if cfg["tdn"] else ()
    if any(k not in state and not any(p in k for p in may) for k in native) or any(
            not torch.equal(state[k], v) for k, v in native.items() if k in state and not k.startswith(tuple(f"model.{i}." for i in base.PAN) if cfg["tdn"] else ("-",))):
        raise RuntimeError("attach() removed or changed a native parameter")
    return cfg
