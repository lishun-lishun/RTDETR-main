"""ScaleLoop: one set of operators for all scales, and every target is measured by its own size. RT-DETR-R18 trained from scratch on
small targets; one forward path, native loss.

backbone  Balanced convolutions, with or without the training-only detail gain (BalanceConv_Suite).
tail      "recurrent"  S3, S4 and S5 are 128 channels wide and are ONE stage applied three times. The 3x3 kernels at stride 1 are shared; the
                       entry of every stage (stride 2) and all BatchNorms are its own. Two measurements on native R18 (val): the detector
                       uses 32 of the 512 directions of S5 and 64 of the 256 of S4, and only 12 % of the training boxes are 64 px or larger,
                       so kernels that serve the coarse stages alone are wide and see few targets.
          "narrow"     the same widths, nothing shared (control)
depth     blocks per stage (S3, S4, S5) of the recurrent tail; without it 2, 2, 2 as in R18. Every further block is one more pass through the kernels
          of the second block: it adds two BatchNorms and no convolution weights.
neck      "detail"  S2, rearranged to stride 8 (space to depth), joins the lateral of S3; "detail+shared"  one set of kernels for all
          pyramid levels as well (SizeWise_Suite)
decoder   "sizewise"  position, sampling and centre steps are measured in box sides (SizeWise_Suite)

`attach` changes a native model in place. Native parameters that remain keep their names and initial values, new ones come from isolated
generators, and the default random stream is not advanced. Shared weights appear under several names: use `unique_` for the optimiser and
`UniqueEMA` for the average, otherwise a shared kernel would be stepped or averaged once per name.
"""

import copy
import math

import torch
import torch.nn as nn

from BalanceConv_Suite.core import balance_, fan_in
from SizeWise_Suite import core as sizewise
from ultralytics.nn.modules.block import BasicBlock, Blocks
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils.torch_utils import ModelEMA, de_parallel

TAILS = (None, "recurrent", "narrow")
DEFAULTS = dict(sizewise.DEFAULTS, tail=None)
STAGES = (5, 6, 7)  # S3, S4, S5
READERS = {8: -1, 12: 6}  # projections of S5 and S4 -> the layer they read
WIDTH = 128


def settings(cfg):
    cfg = dict(DEFAULTS, **(cfg or {}))
    depth = cfg.pop("depth", None)
    if set(cfg) != set(DEFAULTS):
        raise ValueError(f"Unknown keys {sorted(set(cfg) - set(DEFAULTS))}")
    if cfg["tail"] not in TAILS:
        raise ValueError(f"tail: one of {TAILS}")
    rest = {k: cfg[k] for k in sizewise.DEFAULTS}
    if cfg["tail"] is None or any(rest.values()):
        rest = sizewise.settings(rest)
    out = dict(rest, tail=cfg["tail"])
    # depth is only recorded when it is used: the settings of the runs without it stay as they were
    if depth is not None:
        depth = list(depth)
        if cfg["tail"] != "recurrent" or len(depth) != 3 or any(type(n) is not int or n < 2 for n in depth):
            raise ValueError("depth: three whole numbers from 2 on, and only with the recurrent tail")
        out["depth"] = depth
    return out


def _attach_tail(model, seed, reference, share, depth=None):
    """`reference`: fan-in of the native S5, the same reference as in the other stages; None = plain convolutions."""
    layers = model.model
    if ([type(layers[i]) for i in STAGES] != [Blocks] * 3 or {i: layers[i].f for i in READERS} != READERS
            or layers[STAGES[0]].blocks[-1].branch2b.conv.out_channels != WIDTH):
        raise TypeError("Expected the native R18 stages")
    torch.manual_seed(150_000 + int(seed))
    for i in STAGES[1:]:
        stage = Blocks(WIDTH, WIDTH, BasicBlock, 2, i - 2, "relu")  # its BatchNorms keep the PyTorch defaults, as in the screening runs
        if reference:
            for m in list(stage.modules()):
                if type(m) is nn.Conv2d:
                    balance_(m, max(1.0, math.sqrt(reference / fan_in(m))))
        sizewise._replace(model, i, stage, -1)
    for i in READERS:
        layers[i].conv = nn.Conv2d(WIDTH, layers[i].conv.out_channels, 1, bias=False)
    if share:
        first, *others = (layers[i].blocks for i in STAGES)
        for blocks in others:
            for a, b in ((first[0].branch2b, blocks[0].branch2b), (first[1].branch2a, blocks[1].branch2a), (first[1].branch2b, blocks[1].branch2b)):
                name = "latent" if reference else "weight"
                if type(a.conv) is not type(b.conv) or getattr(a.conv, "scale", 1.0) != getattr(b.conv, "scale", 1.0):
                    raise TypeError("Convolutions to share differ")
                setattr(b.conv, name, getattr(a.conv, name))
        for i, n in zip(STAGES, depth or ()):
            blocks = layers[i].blocks
            while len(blocks) < n:
                block = copy.deepcopy(blocks[1])  # its own BatchNorms, still at their start
                for part in ("branch2a", "branch2b"):
                    setattr(block.get_submodule(part).conv, name, getattr(blocks[1].get_submodule(part).conv, name))
                blocks.append(block)


class ScaleLoopModel(sizewise.SizeWiseModel):
    """Native loss and prediction. `loop_cfg` records the structure. `fuse` gives plain convolutions: BatchNorm goes into the kernels, so the
    fused graph holds one scaled copy of a shared kernel per use."""


def attach(model, cfg, seed=0):
    cfg = settings(cfg)
    if type(model) is not RTDETRDetectionModel:
        raise TypeError("Expected the native RT-DETR-R18")
    reference = max(fan_in(m) for m in model.model[STAGES[-1]].modules() if isinstance(m, nn.Conv2d))
    rest = {k: cfg[k] for k in sizewise.DEFAULTS}
    with torch.random.fork_rng(devices=[]):
        if any(rest.values()):
            sizewise.attach(model, rest, seed)
        if "detail" in (cfg["neck"] or ""):
            bn = model.model[sizewise.S3_LATERAL].detail.bn
            bn.eps, bn.momentum = 1e-5, 0.1  # as in the screening runs
        if cfg["tail"]:
            _attach_tail(model, seed, reference if cfg["balance"] else None, cfg["tail"] == "recurrent", cfg.get("depth"))
    model.__class__ = ScaleLoopModel
    model.loop_cfg = cfg
    model.yaml["scale_loop"] = dict(cfg)  # recorded in every checkpoint
    return cfg


# ---------------------------------------------------------------- training with shared weights


def unique_(optimizer):
    """Every parameter once per group; the native optimiser builder lists a shared one under each of its names."""
    for g in optimizer.param_groups:
        g["params"] = list(dict.fromkeys(g["params"]))
    return optimizer


class UniqueEMA(ModelEMA):
    """The native average; a tensor with several names is updated once per step."""

    def update(self, model):
        if self.enabled:
            self.updates += 1
            d = self.decay(self.updates)
            source, seen = de_parallel(model).state_dict(), set()
            for k, v in self.ema.state_dict().items():
                if v.dtype.is_floating_point and v.data_ptr() not in seen:
                    seen.add(v.data_ptr())
                    v *= d
                    v += (1 - d) * source[k].detach()
