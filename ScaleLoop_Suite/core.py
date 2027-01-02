"""ScaleLoop: one set of operators for all scales, and every target is measured by its own size. RT-DETR-R18 trained from scratch on
small targets; one forward path, native loss.

backbone  Balanced convolutions, with or without the training-only detail gain (BalanceConv_Suite).
octave    target (x, y) of the detail normalisation of the first layer, the same in training and at inference (detail_norm.py). It takes the place
          of the detail gain; the two are not combined. A third number is the logarithm of the largest gain, 1 without it.
inside    True  the normalisation is done by the first convolution itself, with one 5x5 kernel per image; the image is not changed
sizes     "learned"  every 3x3 filter of the backbone and the pyramid learns the sizes of the nine spatial patterns of its kernel (shapes.py)
          "locked"  the same, but the sharpness of a filter stays that of its kernel; "locked-early"  only in the layers of stride 2 and 4
adapt     "first"  the first convolution scales the nine patterns of its learned kernels for every image, the same in training and at inference
          (adaptive.py). It takes the place of octave: the image is not changed and there is no target, the learned sizes are the target
tail      "recurrent"  S3, S4 and S5 are 128 channels wide and are ONE stage applied three times. The 3x3 kernels at stride 1 are shared; the
                       entry of every stage (stride 2) and all BatchNorms are its own. Two measurements on native R18 (val): the detector
                       uses 32 of the 512 directions of S5 and 64 of the 256 of S4, and only 12 % of the training boxes are 64 px or larger,
                       so kernels that serve the coarse stages alone are wide and see few targets.
          "narrow"     the same widths, nothing shared (control)
depth     blocks per stage (S3, S4, S5) of the recurrent tail; without it 2, 2, 2 as in R18. Every further block is one more pass through the kernels
          of the second block: it adds two BatchNorms and no convolution weights.
neck      "detail"  S2, rearranged to stride 8 (space to depth), joins the lateral of S3; "detail+shared"  one set of kernels for all
          pyramid levels as well (SizeWise_Suite)
context   without it the native encoder layer: every cell of S5 sees the whole image before the pyramid is built
          "queries"  no encoder layer. The pyramid is made of convolutions, and what is far apart is compared by the 300 queries of the decoder
                     alone. The global layer is the first to read how much an image was scaled (the grey border of the native augmentation) and
                     hands it to every cell; images without a border then get boxes that are too large.
decoder   "sizewise"  position, sampling and centre steps are measured in box sides (SizeWise_Suite)
fine, scene, steps, stem, start   parts on top of the model without encoder layer (parts.py)
coordinates   "backbone"  the balanced kernels are learned in whitened coordinates of their input; "network"  those of the pyramid and the linear
              layers of the decoder as well. No change of the layers, the number of weights or the inference graph (whiten.py)

`attach` changes a native model in place. Native parameters that remain keep their names and initial values, new ones come from isolated
generators, and the default random stream is not advanced. Shared weights appear under several names: use `unique_` for the optimiser and
`UniqueEMA` for the average, otherwise a shared kernel would be stepped or averaged once per name.
"""

import copy
import math

import torch
import torch.nn as nn

from BalanceConv_Suite.core import balance_, fan_in
from ScaleLoop_Suite import adaptive, parts, shapes, whiten
from ScaleLoop_Suite.detail_norm import attach_detail_norm
from SizeWise_Suite import core as sizewise
from ultralytics.nn.modules.block import BasicBlock, Blocks
from ultralytics.nn.modules.transformer import AIFI
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils.torch_utils import ModelEMA, de_parallel

TAILS = (None, "recurrent", "narrow")
CONTEXTS = (None, "queries")
DEFAULTS = dict(sizewise.DEFAULTS, tail=None)
STAGES = (5, 6, 7)  # S3, S4, S5
READERS = {8: -1, 12: 6}  # projections of S5 and S4 -> the layer they read
ENCODER = 9
WIDTH = 128


def settings(cfg):
    cfg = dict(DEFAULTS, **(cfg or {}))
    octave, inside, depth, context, coordinates, sizes, adapt = (
        cfg.pop(k, None) for k in ("octave", "inside", "depth", "context", "coordinates", "sizes", "adapt"))
    extra = {k: cfg.pop(k, None) for k in parts.CHOICES}
    if set(cfg) != set(DEFAULTS):
        raise ValueError(f"Unknown keys {sorted(set(cfg) - set(DEFAULTS))}")
    if cfg["tail"] not in TAILS:
        raise ValueError(f"tail: one of {TAILS}")
    rest = {k: cfg[k] for k in sizewise.DEFAULTS}
    if cfg["tail"] is None or any(rest.values()):
        rest = sizewise.settings(rest)
    out = dict(rest, tail=cfg["tail"])
    # octave, inside, depth, context, coordinates, sizes, adapt and the parts are only recorded when they are used: the settings of the runs without them stay as they were
    if context not in CONTEXTS:
        raise ValueError(f"context: one of {CONTEXTS}")
    if context is not None:
        out["context"] = context
    for k, v in extra.items():
        if v not in parts.CHOICES[k]:
            raise ValueError(f"{k}: one of {parts.CHOICES[k]}")
        if v is not None:
            out[k] = v
    if (extra["scene"] or extra["steps"]) and not out["decoder"]:
        raise ValueError("scene and steps need the size-wise decoder")
    if extra["start"] and (cfg["tail"] != "recurrent" or extra["fine"]):
        raise ValueError("start needs the recurrent tail and replaces fine")
    if depth is not None:
        depth = list(depth)
        if cfg["tail"] != "recurrent" or len(depth) != 3 or any(type(n) is not int or n < 2 for n in depth):
            raise ValueError("depth: three whole numbers from 2 on, and only with the recurrent tail")
        out["depth"] = depth
    if octave is not None:
        octave = [float(v) for v in octave]
        if len(octave) not in (2, 3) or not all(math.isfinite(v) for v in octave) or min(octave[2:], default=1) <= 0 or out["gain"]:
            raise ValueError("octave: two finite numbers, a third one above 0 if wanted, and not together with gain")
        out["octave"] = octave
    if inside not in (None, True) or inside and octave is None:
        raise ValueError("inside: True or left out, and only together with octave")
    if inside:
        out["inside"] = True
    if coordinates not in whiten.SCOPES:
        raise ValueError(f"coordinates: one of {whiten.SCOPES}")
    if coordinates is not None:
        if out["balance"] != "backbone" or out["gain"]:
            raise ValueError("coordinates need the balanced backbone without the detail gain")
        out["coordinates"] = coordinates
    if sizes not in shapes.CHOICES:
        raise ValueError(f"sizes: one of {shapes.CHOICES}")
    if sizes is not None:
        if out["balance"] != "backbone" or out["gain"] or coordinates is not None:
            raise ValueError("sizes need the balanced backbone without the detail gain and without coordinates")
        out["sizes"] = sizes
    if adapt not in adaptive.CHOICES:
        raise ValueError(f"adapt: one of {adaptive.CHOICES}")
    if adapt is not None:
        if sizes != "learned" or octave is not None:
            raise ValueError("adapt needs learned sizes and replaces octave")
        out["adapt"] = adapt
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


def _attach_context(model):
    """The projection of S5 goes straight into the top-down path."""
    if type(model.model[ENCODER]) is not AIFI or model.model[ENCODER].f != -1:
        raise TypeError("Expected the native encoder layer at layer 9")
    sizewise._replace(model, ENCODER, nn.Identity(), -1)


class ScaleLoopModel(sizewise.SizeWiseModel):
    """Native loss and prediction. `loop_cfg` records the structure. `fuse` gives plain convolutions: BatchNorm goes into the kernels, so the
    fused graph holds one scaled copy of a shared kernel per use."""

    def fuse(self, verbose=True):
        whiten.plain(self)
        shapes.plain(self)
        return super().fuse(verbose)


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
        if "octave" in cfg:
            attach_detail_norm(model, cfg["octave"][:2], *cfg["octave"][2:], inside="inside" in cfg)
        if "context" in cfg:
            _attach_context(model)
        kernels = reference if cfg["balance"] else None
        if "start" in cfg:
            parts.attach_start(model, seed, kernels, 2 * parts.ONOFF[1] if "stem" in cfg else model.model[parts.THIRD].conv.out_channels)
        if "stem" in cfg:
            parts.attach_stem(model, seed, kernels)
        if "fine" in cfg:
            parts.attach_fine(model)
        if "steps" in cfg:
            parts.attach_steps(model)
        if "scene" in cfg:
            parts.attach_scene(model, seed)
        if "coordinates" in cfg:
            whiten.attach_whiten(model, cfg["coordinates"])
        if "sizes" in cfg:
            shapes.attach_shapes(model, cfg["sizes"])
        if "adapt" in cfg:
            adaptive.attach_adaptive(model)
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
