"""Dual-phase backbone front and the PhaseConv operator on the native RT-DETR-R18.
Evidence: reports/phase_bank_20261220.

A stride-8 map keeps one of 64 sampling positions, so the box of a small target changes when the image moves by one pixel.
The front (stem, S2, S3) therefore processes two sampling phases of the image, shifted by one pixel along the diagonal, and
merges them after S3. Merging late matters: after the first convolution or the max-pool it does not help frozen models.

Phase pair (x0, x1), stacked along the batch axis:
  e = (x0 + x1) / 2   even part, the content that a one-pixel shift leaves unchanged
  o = (x0 - x1) / 2   odd part, the change under that shift, i.e. where the target sits inside the sampling cell
PhaseConv     y0 = We * e + Wo * o,  y1 = We * e - Wo * o.  Exchanging the inputs exchanges the outputs.
              Wo = We: two separate phases with shared weights (parallel grid pooling, arXiv 1803.11370).
              Wo = 0:  average, then convolve (blur pooling).
PhaseMerge    m = e + P * o with a zero-initialised 1x1 P. Plain averaging keeps only e.

The even/odd transform costs no multiplications but touches every pixel, so PhaseConv at strides 2 and 4 nearly doubled the
latency (speed_5060ti.json). "phase" uses it in S3 only; "phase_all" is the full version that was fine-tuned in the report.

`attach` changes a native model in place. Native parameters keep their names and initial values; Wo starts as a copy of We
and P as zero, so every variant starts from the same function: the average of two shared-weight phases.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from PhaseFDR_Suite import core as base
from ultralytics.nn.modules.block import BasicBlock, Blocks, ConvNormLayer
from ultralytics.nn.tasks import RTDETRDetectionModel

FIRST, S2, S3 = 0, 4, 5  # layer ids in rtdetr-r18.yaml
SHIFT = 1  # px, along the diagonal
DEFAULTS = dict(
    front=None,  # None | "shared" (one kernel for both parts) | "phase" (PhaseConv in S3) | "phase_all" (after the first layer)
    merge="mean",  # "mean" | "odd" (PhaseMerge)
    slim=False,  # S2 with one residual block instead of two, pays for the second phase
    tdn=False, fdr=False, lqe=False,  # PhaseFDR_Suite.core
)


def settings(cfg):
    cfg = dict(DEFAULTS, **(cfg or {}))
    if set(cfg) != set(DEFAULTS):
        raise ValueError(f"Unknown keys {sorted(set(cfg) - set(DEFAULTS))}")
    if cfg["front"] not in (None, "shared", "phase", "phase_all") or cfg["merge"] not in ("mean", "odd"):
        raise ValueError("front must be None, 'shared', 'phase' or 'phase_all'; merge must be 'mean' or 'odd'")
    if cfg["front"] is None and cfg["merge"] != "mean":
        raise ValueError("merge needs the dual-phase front")
    if not (cfg["front"] or cfg["slim"] or cfg["tdn"] or cfg["fdr"]):
        raise ValueError("Enable at least one mechanism; use the native model otherwise")
    return cfg


def split(x):
    a, b = x.chunk(2)
    return (a + b) / 2, (a - b) / 2


class LiftConvNorm(ConvNormLayer):
    """First layer: append the image shifted by SHIFT pixels to the batch, then convolve both with the native kernel."""

    @staticmethod
    def lift(x):
        h, w = x.shape[2:]
        return torch.cat([x, F.pad(x, (SHIFT, 0, SHIFT, 0), mode="replicate")[:, :, :h, :w]])

    def forward(self, x):
        return super().forward(self.lift(x))

    def forward_fuse(self, x):
        return super().forward_fuse(self.lift(x))


class PhaseConvNorm(ConvNormLayer):
    """PhaseConv, BN and activation. `conv.weight` is We, `odd` is Wo. BN sees both phases as one batch."""

    def forward(self, x):
        return self.act(self.norm(self.mix(x)))

    def forward_fuse(self, x):
        return self.act(self.mix(x))

    def mix(self, x):
        c = self.conv
        e, o = split(x)
        e = F.conv2d(e, c.weight, c.bias, c.stride, c.padding)  # the bias (after fusion) belongs to the even part
        o = F.conv2d(o, self.odd, None, c.stride, c.padding)
        return torch.cat([e + o, e - o])

    def switch_to_deploy(self):  # called by model.fuse() before the generic fusion, which would not know Wo
        if not hasattr(self, "norm"):
            return
        from ultralytics.utils.torch_utils import fuse_conv_and_bn

        bn = self.norm
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        self.odd = nn.Parameter(self.odd.detach() * scale.detach()[:, None, None, None], requires_grad=False)
        self.conv = fuse_conv_and_bn(self.conv, bn)
        del self.norm
        self.forward = self.forward_fuse


class PhaseMergeBlocks(Blocks):
    """S3 stage followed by the merge of the two phases."""

    def forward(self, x):
        e, o = split(super().forward(x))
        return e if self.phase_out is None else e + self.phase_out(o)


def _attach_front(model, kind, merge):
    layers = model.model
    first, stage = layers[FIRST], layers[S3]
    if type(first) is not ConvNormLayer or type(stage) is not Blocks or first.conv.stride != (2, 2):
        raise TypeError("Expected the native R18 front")
    if any(isinstance(j, int) and 0 <= j < S3 or isinstance(j, list) and any(0 <= q < S3 for q in j) for j in [m.f for m in layers]):
        raise TypeError("A layer outside the front reads an unmerged map")
    if kind != "shared":
        for i in range(S3 if kind == "phase" else FIRST + 1, S3 + 1):
            for m in layers[i].modules():
                if type(m) is ConvNormLayer:
                    if m.conv.groups != 1 or m.conv.bias is not None:
                        raise TypeError("Expected dense convolutions without bias")
                    m.__class__ = PhaseConvNorm
                    m.odd = nn.Parameter(m.conv.weight.detach().clone())
    first.__class__ = LiftConvNorm
    stage.__class__ = PhaseMergeBlocks
    stage.phase_out = None
    if merge == "odd":
        c = stage.blocks[-1].branch2b.conv.out_channels
        stage.phase_out = nn.Conv2d(c, c, 1, bias=False, device=first.conv.weight.device)
        nn.init.zeros_(stage.phase_out.weight)


class PhaseConvModel(base.PhaseFDRModel):
    """The loss of PhaseFDR_Suite (native unless FDR is on). `phase_cfg` drives it, `front_cfg` records the structure."""


def attach(model, cfg, seed=0):
    cfg = settings(cfg)
    if type(model) is not RTDETRDetectionModel:
        raise TypeError("Expected the native RT-DETR-R18")
    native = {k: v.clone() for k, v in model.state_dict().items()}
    part = {k: cfg[k] for k in ("tdn", "fdr", "lqe")}
    with torch.random.fork_rng(devices=[]):  # new modules must not advance the stream that later draws use
        inner = base.attach(model, part, seed) if any(part.values()) else dict(base.DEFAULTS)
        if cfg["slim"]:
            blocks = model.model[S2].blocks
            if len(blocks) != 2 or type(blocks[1]) is not BasicBlock or not blocks[1].shortcut:
                raise TypeError("Expected two residual blocks in S2")
            model.model[S2].blocks = blocks[:1]
        if cfg["front"]:
            _attach_front(model, cfg["front"], cfg["merge"])
    model.__class__ = PhaseConvModel
    model.phase_cfg, model.front_cfg = inner, cfg
    model.yaml["phase_conv"] = dict(cfg)
    state = model.state_dict()
    gone = [k for k in native if k not in state]
    may = (("model.4.blocks.1.",) if cfg["slim"] else ()) + (tuple(f"model.{i}." for i in base.PAN) + (".input_proj.1.", ".input_proj.2.") if cfg["tdn"] else ()) \
        + ((".dec_bbox_head.1.", ".dec_bbox_head.2.") if cfg["fdr"] else ())
    if any(not any(p in k for p in may) for k in gone) or any(not torch.equal(state[k], v) for k, v in native.items() if k in state):
        raise RuntimeError("attach() removed or changed a native parameter")
    return cfg
