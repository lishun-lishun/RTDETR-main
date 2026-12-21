"""Phase-split convolution (PSC) front and PAN-free neck (TDN) on the native RT-DETR-R18.
Evidence and design: reports/paper_mechanisms_20261221/report_zh.md.

A stride-8 map keeps one of 64 sampling positions, so the box of a small target changes when the image moves by one pixel.
Every convolution of the front (stem, S2, S3) splits its C output channels:
  a   C - C/R channels computed on sampling phase 0, reading all channels
  b   C/R channels computed on P = 2 phases (the image and the image shifted by one pixel) with shared weights
      a' = f(Wa * [a, b_0]),   b'_p = f(Wb * b_p),   S3 = [a, mean_p b_p]
Relative to a plain convolution (the first layer differs slightly, its input has three channels):
  multiply-adds 1 - 1/R + P/R^2    parameters 1 - 1/R + 1/R^2    activations 1 + (P - 1)/R
so R = 2 keeps the multiply-adds of R18 and produces 1.5 times the activations. That is why it is not free in latency.

same_phase=True is the control: same modules, parameters and initial weights, but b sees phase 0 only. Two copies of the
same view would give the same outputs, gradients and BN statistics (up to n / (n - 1) in the running variance), so it is computed once.

TDN (PhaseFDR_Suite.core) removes the bottom-up PAN, which runs after the map that the decoder mainly reads.

`attach` changes a native model in place. S4, S5, encoder, neck and decoder keep their native initial weights. The front is new
and is initialised like every native convolution (PyTorch default) from its own seed, equal for `psc` and its control.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from PhaseFDR_Suite import core as base
from ultralytics.nn.modules.block import BasicBlock, Blocks, ConvNormLayer
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils.torch_utils import fuse_conv_and_bn, initialize_weights

FRONT = range(6)  # stem, max-pool, S2 and S3 in rtdetr-r18.yaml
PHASES = 2
SHIFT = 1  # px, along the diagonal
DEFAULTS = dict(
    psc=0,  # 0 = native front; R = 2 or 4: C / R channels see both phases
    same_phase=False,  # control of psc
    tdn=False, fdr=False, lqe=False,  # PhaseFDR_Suite.core
)


def settings(cfg):
    cfg = dict(DEFAULTS, **(cfg or {}))
    if set(cfg) != set(DEFAULTS):
        raise ValueError(f"Unknown keys {sorted(set(cfg) - set(DEFAULTS))}")
    if type(cfg["psc"]) is not int or cfg["psc"] not in (0, 2, 4) or any(type(cfg[k]) is not bool for k in cfg if k != "psc"):
        raise ValueError("psc must be 0, 2 or 4 and every other setting a boolean")
    if cfg["same_phase"] and not cfg["psc"]:
        raise ValueError("same_phase is the control of psc")
    if not (cfg["psc"] or cfg["tdn"] or cfg["fdr"]):
        raise ValueError("Enable at least one mechanism; use the native model otherwise")
    return cfg


class PhaseSplitConv(nn.Module):
    """Convolution, BN and activation on the pair (a, b); b stacks its phases along the batch axis, phase 0 first."""

    def __init__(self, ch_in, ch_out, k, stride, ratio, act=True, first=False):
        super().__init__()
        if ch_out % ratio or (not first and ch_in % ratio):
            raise ValueError(f"PSC needs channels divisible by {ratio}, got {ch_in} -> {ch_out}")
        b = ch_out // ratio
        kw = dict(kernel_size=k, stride=stride, padding=k // 2, bias=False)
        self.first, self.act = first, act
        self.conv_a, self.norm_a = nn.Conv2d(ch_in, ch_out - b, **kw), nn.BatchNorm2d(ch_out - b)
        self.conv_b, self.norm_b = nn.Conv2d(ch_in if first else ch_in // ratio, b, **kw), nn.BatchNorm2d(b)

    def forward(self, a, b):
        x = a if self.first else torch.cat([a, b[:a.shape[0]]], 1)
        a, b = self.norm_a(self.conv_a(x)), self.norm_b(self.conv_b(b))
        return (F.relu(a, inplace=True), F.relu(b, inplace=True)) if self.act else (a, b)

    def switch_to_deploy(self):  # called by model.fuse()
        if isinstance(self.norm_a, nn.Identity):
            return
        self.conv_a, self.conv_b = fuse_conv_and_bn(self.conv_a, self.norm_a), fuse_conv_and_bn(self.conv_b, self.norm_b)
        self.norm_a, self.norm_b = nn.Identity(), nn.Identity()


class PhaseSplitBlock(nn.Module):
    """The native variant-d BasicBlock on the pair (a, b)."""

    def __init__(self, ch_in, ch_out, stride, shortcut, ratio):
        super().__init__()
        self.branch2a = PhaseSplitConv(ch_in, ch_out, 3, stride, ratio)
        self.branch2b = PhaseSplitConv(ch_out, ch_out, 3, 1, ratio, act=False)
        self.pool = stride == 2
        self.short = None if shortcut else PhaseSplitConv(ch_in, ch_out, 1, 1, ratio, act=False)

    def forward(self, a, b):
        ya, yb = self.branch2b(*self.branch2a(a, b))
        if self.pool:
            a, b = (F.avg_pool2d(t, 2, 2, ceil_mode=True) for t in (a, b))
        if self.short is not None:
            a, b = self.short(a, b)
        return F.relu(ya + a), F.relu(yb + b)


class PhaseSplitFront(nn.Module):
    """Image -> S3 (128 channels, stride 8)."""

    def __init__(self, ratio, same_phase=False):
        super().__init__()
        self.same_phase = same_phase
        self.stem = nn.ModuleList([PhaseSplitConv(3, 32, 3, 2, ratio, first=True), PhaseSplitConv(32, 32, 3, 1, ratio),
                                   PhaseSplitConv(32, 64, 3, 1, ratio)])
        self.blocks = nn.ModuleList([PhaseSplitBlock(64, 64, 1, False, ratio), PhaseSplitBlock(64, 64, 1, True, ratio),
                                     PhaseSplitBlock(64, 128, 2, False, ratio), PhaseSplitBlock(128, 128, 1, True, ratio)])

    @staticmethod
    def views(x):
        h, w = x.shape[2:]
        return torch.cat([x, F.pad(x, (0, SHIFT, 0, SHIFT), mode="replicate")[:, :, SHIFT:SHIFT + h, SHIFT:SHIFT + w]])

    def forward(self, x):
        a, b = x, x if self.same_phase else self.views(x)
        for m in self.stem:
            a, b = m(a, b)
        a, b = (F.max_pool2d(t, 3, 2, 1) for t in (a, b))
        for m in self.blocks:
            a, b = m(a, b)
        return torch.cat([a, b if self.same_phase else b.view(PHASES, -1, *b.shape[1:]).mean(0)], 1)


def _attach_front(model, ratio, same_phase, seed):
    layers = model.model
    want = [ConvNormLayer] * 3 + [nn.MaxPool2d] + [Blocks] * 2
    convs = [(m.conv.in_channels, m.conv.out_channels, m.conv.stride[0]) for m in layers[:3]]
    stages = [[(type(b), b.branch2a.conv.in_channels, b.branch2a.conv.out_channels, b.branch2a.conv.stride[0], b.shortcut)
               for b in layers[i].blocks] for i in (4, 5)]
    if [type(layers[i]) for i in FRONT] != want or convs != [(3, 32, 2), (32, 32, 1), (32, 64, 1)] or stages != [
            [(BasicBlock, 64, 64, 1, False), (BasicBlock, 64, 64, 1, True)], [(BasicBlock, 64, 128, 2, False), (BasicBlock, 128, 128, 1, True)]]:
        raise TypeError("Expected the native R18 front")
    reads = [q for m in layers[len(FRONT):] for q in (m.f if isinstance(m.f, list) else [m.f])]
    if any(0 <= q < FRONT[-1] for q in reads):
        raise TypeError("A layer outside the front reads one of its inner maps")
    with base.isolated_rng(70_000 + int(seed)):
        front = PhaseSplitFront(ratio, same_phase)
    initialize_weights(front)  # BN eps and momentum of every native layer
    for i in FRONT:  # indices stay, so the neck still reads layer 5
        m = front if i == 0 else nn.Identity()
        m.i, m.f, m.type, m.np = i, -1, type(m).__name__, sum(p.numel() for p in m.parameters())
        layers[i] = m


class PhaseSplitModel(base.PhaseFDRModel):
    """The loss of PhaseFDR_Suite (native unless FDR is on). `phase_cfg` drives it, `front_cfg` records the structure."""


def attach(model, cfg, seed=0):
    cfg = settings(cfg)
    if type(model) is not RTDETRDetectionModel:
        raise TypeError("Expected the native RT-DETR-R18")
    native = {k: v.clone() for k, v in model.state_dict().items()}
    part = {k: cfg[k] for k in ("tdn", "fdr", "lqe")}
    inner = base.attach(model, part, seed) if any(part.values()) else dict(base.DEFAULTS)
    if cfg["psc"]:
        _attach_front(model, cfg["psc"], cfg["same_phase"], seed)
    model.__class__ = PhaseSplitModel
    model.phase_cfg, model.front_cfg = inner, cfg
    model.yaml["phase_split"] = dict(cfg)  # recorded in every checkpoint
    state = model.state_dict()
    may = (tuple(f"model.{i}." for i in FRONT) if cfg["psc"] else ()) \
        + (tuple(f"model.{i}." for i in base.PAN) + (".input_proj.1.", ".input_proj.2.") if cfg["tdn"] else ()) \
        + ((".dec_bbox_head.1.", ".dec_bbox_head.2.") if cfg["fdr"] else ())
    if any(k not in state and not any(k.startswith(p) or p[0] == "." and p in k for p in may) for k in native) or any(
            not torch.equal(state[k], v) for k, v in native.items() if k in state):
        raise RuntimeError("attach() removed or changed a native parameter")
    return cfg
