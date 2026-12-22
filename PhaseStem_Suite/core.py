"""Sampling-phase structures for the native RT-DETR-R18 (single path or a two-phase front).

The 36-epoch from-scratch screen on native R18 (reports/sampling_consistent_20261221, val) placed the gain at the FIRST
stride-2 sampling: making only the first convolution dense (psdc) gave +1.52 of the +1.75 of the whole PSD stem at about
half its latency, while two-phase variants that left the first convolution alone (sampling only the max-pool at two
phases) gave +0.74 to +1.03. A tiny UAV covers a few pixels, so a stride-2 convolution that sees it at one of four
phases either hits or misses its peak.

Structures (all keep the native parameters, their names and initial values; only the PCD gate adds 2 per channel):
  stem="blur"  first convolution at stride 1, BN, ReLU, then [1,2,1]^2 low-pass and stride 2 (PSDConvNorm of PhaseFDR_Suite;
               prior art: ConvBlurPool, Zhang 2019)
  stem="max"   first convolution at stride 1, BN, ReLU, then 3x3 max at stride 2: keeps the peak response of a target at
               every phase instead of averaging it
  pool="blur"  the max-pool at stride 1, then low-pass and stride 2 (the rest of PSD)
  down3=True   the stride-2 convolution that opens S3 (the stage that produces P3) dense, then low-pass and stride 2
  stem="adaptive" / down3="max" / down3="adaptive"
               PCD (pcd.py), the unified module: dense response, then a peak branch (3x3 max) and a smooth branch
               (low-pass) mixed per channel by a gate on their difference. "max" / "blur" above are its two special
               cases; they keep their own classes so that checkpoints of the first runs still load.
  dual="s21"   image and a copy shifted by one pixel along the diagonal run through the stem, the max-pool and the first
               block of S2 with shared weights (one batch), then averaged; dual="s2" averages after all of S2
               (PhaseConv_Suite's D averages after S3)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from PhaseConv_Suite.core import LiftConvNorm
from PhaseStem_Suite import pcd
from PhaseFDR_Suite.core import PSDConvNorm, PSDMaxPool, blur_kernel
from ultralytics.nn.modules.block import BasicBlock, Blocks, ConvNormLayer
from ultralytics.nn.tasks import RTDETRDetectionModel

FIRST, POOL, S2, S3 = 0, 3, 4, 5  # layer ids in rtdetr-r18.yaml
DEFAULTS = dict(stem=None, pool=None, down3=False, dual=None)


def settings(cfg):
    cfg = dict(DEFAULTS, **(cfg or {}))
    if set(cfg) != set(DEFAULTS):
        raise ValueError(f"Unknown keys {sorted(set(cfg) - set(DEFAULTS))}")
    if (cfg["stem"] not in (None, "blur", "max", "adaptive") or cfg["pool"] not in (None, "blur")
            or cfg["down3"] not in (False, True, "max", "adaptive") or cfg["dual"] not in (None, "s2", "s21")):
        raise ValueError("stem: None | 'blur' | 'max' | 'adaptive'; pool: None | 'blur'; down3: False | True (low-pass) | 'max' | 'adaptive'; "
                         "dual: None | 's2' | 's21'")
    if cfg["dual"] and (cfg["stem"] or cfg["pool"]):
        raise ValueError("The two-phase front keeps the native stem")
    if not (cfg["stem"] or cfg["pool"] or cfg["down3"] or cfg["dual"]):
        raise ValueError("Enable at least one structure; use the native model otherwise")
    return cfg


class MaxDenseConvNorm(ConvNormLayer):
    """Dense convolution, BN and ReLU, then 3x3 max at stride 2 (conv.stride is 1)."""

    def forward(self, x):
        return F.max_pool2d(self.act(self.norm(self.conv(x))), 3, 2, 1)

    def forward_fuse(self, x):
        return F.max_pool2d(self.act(self.conv(x)), 3, 2, 1)


class MergeBasicBlock(BasicBlock):
    """A residual block followed by the average of the two phases stacked along the batch."""

    def forward(self, x):
        a, b = super().forward(x).chunk(2)
        return (a + b) / 2


class MergeBlocks(Blocks):
    """A stage followed by the average of the two phases stacked along the batch."""

    def forward(self, x):
        a, b = super().forward(x).chunk(2)
        return (a + b) / 2


def _dense(cn, cls, blur=True):
    if type(cn) is not ConvNormLayer or cn.conv.stride != (2, 2) or cn.conv.kernel_size != (3, 3):
        raise TypeError("Expected a stride-2 3x3 ConvNormLayer")
    cn.__class__ = cls
    cn.conv.stride = (1, 1)
    if blur:
        cn.register_buffer("psd_kernel", blur_kernel(cn.conv.out_channels).to(cn.conv.weight.device), persistent=False)


class PhaseStemModel(RTDETRDetectionModel):
    """Native model class and loss; `stem_cfg` records the structure."""


def attach(model, cfg, seed=0):
    """Change a native model in place. `seed` is unused (the only new parameters, PCD gates, start at zero)."""
    cfg = settings(cfg)
    if type(model) is not RTDETRDetectionModel:
        raise TypeError("Expected the native RT-DETR-R18")
    L = model.model
    native = {k: v.clone() for k, v in model.state_dict().items()}
    if [type(L[i]) for i in (FIRST, POOL, S2, S3)] != [ConvNormLayer, nn.MaxPool2d, Blocks, Blocks]:
        raise TypeError("Expected the native R18 front")
    if cfg["stem"] == "adaptive":
        pcd.convert(L[FIRST], "adaptive")
    elif cfg["stem"]:
        _dense(L[FIRST], PSDConvNorm if cfg["stem"] == "blur" else MaxDenseConvNorm, cfg["stem"] == "blur")
    if cfg["pool"]:
        p = L[POOL]
        if (p.kernel_size, p.stride, p.padding) != (3, 2, 1):
            raise TypeError("Expected the native MaxPool2d(3, 2, 1)")
        p.__class__ = PSDMaxPool
        p.stride = 1
        p.register_buffer("psd_kernel", blur_kernel(64).to(L[FIRST].conv.weight.device), persistent=False)
    if cfg["down3"] in ("max", "adaptive"):
        pcd.convert(L[S3].blocks[0].branch2a, {"max": "peak", "adaptive": "adaptive"}[cfg["down3"]])
    elif cfg["down3"]:
        _dense(L[S3].blocks[0].branch2a, PSDConvNorm)
    if cfg["dual"]:
        if any(isinstance(j, int) and 0 <= j < S2 or isinstance(j, list) and any(0 <= q < S2 for q in j) for j in [m.f for m in L[S2 + 1:]]):
            raise TypeError("A layer after S2 reads an unmerged map")
        if L[FIRST].conv.stride != (2, 2) or len(L[S2].blocks) != 2:
            raise TypeError("Expected the native stem and two blocks in S2")
        L[FIRST].__class__ = LiftConvNorm
        if cfg["dual"] == "s21":
            L[S2].blocks[0].__class__ = MergeBasicBlock
        else:
            L[S2].__class__ = MergeBlocks
    model.__class__ = PhaseStemModel
    model.stem_cfg = cfg
    model.yaml["phase_stem"] = dict(cfg)  # recorded in every checkpoint
    state = model.state_dict()
    added = set(state) - set(native)
    if set(native) - set(state) or any(not k.endswith((".gate_a", ".gate_b")) for k in added) \
            or any(not torch.equal(state[k], v) for k, v in native.items()):
        raise RuntimeError("attach() removed or changed a native parameter, or added one other than a PCD gate")
    return cfg
