"""Model assembly, auxiliary-loss wiring and deployment for the 2x2x2 dual-stream suite.

Every experiment (F000..F111) receives the exact same freshly randomized native RT-DETR Neck
and 3-layer Decoder constructed from NATIVE_R18_YAML under seed 0, AND shares identical RNG
draws on all common native R18 backbone layers (stem, p2, p3, p4, p5.blocks[0]).
"""
from __future__ import annotations

import hashlib

import torch
from torch import nn

from ultralytics.nn.tasks import RTDETRDetectionModel

from UAV_R18_DualStream_Suite import specs
from UAV_R18_DualStream_Suite.aux_loss import p2_aux_loss
from UAV_R18_DualStream_Suite.backbones import R18DSPyramid

AUX_WEIGHT = 0.25  # balanced against converged RT-DETR loss (~6.1) so P2 aux (~0.4) guides without dominating


def backbone_of(model) -> R18DSPyramid | None:
    body = model.model[0]
    return body if isinstance(body, R18DSPyramid) else None


def digest(module: nn.Module) -> str:
    fingerprint = hashlib.sha256()
    for key, value in module.state_dict().items():
        fingerprint.update(key.encode())
        fingerprint.update(value.detach().cpu().contiguous().numpy().tobytes())
    return fingerprint.hexdigest()


def validate_graph(model, name: str, suite=specs) -> nn.ModuleList:
    cfg = suite.spec(name)
    if any(model.yaml.get(k) != v for k, v in cfg.items()):
        raise RuntimeError(f"Model YAML changed after parsing: {name}")
    first = len(cfg["backbone"])
    body = model.model[0]
    if not isinstance(body, R18DSPyramid) or body.variant != suite.EXPERIMENTS[name]:
        raise RuntimeError(f"Incorrect backbone module or variant for {name}")
    tail = list(model.model)[first:]
    if len(tail) != len(cfg["head"]):
        raise RuntimeError("Unexpected RT-DETR neck/head depth")
    for layer, (source, _, module, _) in zip(tail, cfg["head"]):
        if layer.f != source or type(layer).__name__ != module.split(".")[-1]:
            raise RuntimeError(f"Wrong edge or type at native layer {layer.i}")
    if ([len(m.m) for m in tail if type(m).__name__ == "RepC3"] != [3] * 4
            or tail[-1].num_queries != 300 or tail[-1].num_decoder_layers != 3):
        raise RuntimeError("Unexpected CCFM RepC3 depth or RTDETRDecoder configuration")
    return nn.ModuleList(tail)


class AuxRTDETRDetectionModel(RTDETRDetectionModel):
    """Identical graph and main criterion as RTDETRDetectionModel; adds P2 auxiliary loss in training only.

    Defined at module top level so ModelEMA deepcopy and torch.save/torch.load checkpoint serialization
    work cleanly without bound-closure leaks.
    """

    aux_weight = AUX_WEIGHT

    def loss(self, batch, preds=None):
        total, items = super().loss(batch, preds)
        body = backbone_of(self)
        if self.training and body is not None and body.last_aux is not None:
            l_aux, parts = p2_aux_loss(body.last_aux, batch, batch["img"].shape[-2:])
            body.last_aux = None
            self.last_aux_parts = parts
            total = total + self.aux_weight * l_aux
        return total, items


def build(name: str):
    name = specs.canonical(name)
    # 1) Construct native 00_Baseline_R18 reference under seed 0 to lock the RNG stream & head weights.
    torch.random.default_generator.manual_seed(0)
    native_ref = RTDETRDetectionModel(str(specs.NATIVE_R18_YAML), nc=1, verbose=False)
    native_tail = list(native_ref.model)[8:]

    # 2) Construct candidate under forked RNG from seed 0 so common R18 backbone layers get identical draws.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = RTDETRDetectionModel(str(specs.model_file(name)), nc=1, verbose=False)

    target_tail = validate_graph(model, name, specs)
    if len(native_tail) != len(target_tail):
        raise RuntimeError("Native head length mismatch")
    for old, new in zip(native_tail, target_tail):
        old.i, old.f = new.i, new.f
        model.model[new.i] = old
    validate_graph(model, name, specs)

    if specs.uses_aux(name):
        model.__class__ = AuxRTDETRDetectionModel
    return model


@torch.no_grad()
def deploy(model):
    """Delete training-only P2 auxiliary head and fuse Conv+BN layers. Idempotent."""
    model.eval()
    model.fuse(verbose=False)
    body = backbone_of(model)
    if body is not None and body.aux_head is not None:
        raise RuntimeError("Auxiliary head survived deployment")
    return model
