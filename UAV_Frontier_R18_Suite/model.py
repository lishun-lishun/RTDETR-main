"""Model assembly and deployment for UAV_Frontier_R18_Suite.

All 8 experiments receive the exact same freshly randomized native RT-DETR-R18 Neck and 3-layer
Decoder (constructed from NATIVE_R18_YAML under seed 0), so only the backbone differs.
"""
from __future__ import annotations

import hashlib

import torch
from torch import nn

from ultralytics.nn.tasks import RTDETRDetectionModel

from UAV_Frontier_R18_Suite import specs
from UAV_Frontier_R18_Suite.backbones import FrontierR18Pyramid


def backbone_of(model) -> FrontierR18Pyramid | None:
    body = model.model[0]
    return body if isinstance(body, FrontierR18Pyramid) else None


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
    if not isinstance(body, FrontierR18Pyramid) or body.variant != suite.EXPERIMENTS[name]:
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


def build(name: str):
    name = specs.canonical(name)
    torch.random.default_generator.manual_seed(0)
    native_ref = RTDETRDetectionModel(str(specs.NATIVE_R18_YAML), nc=1, verbose=False)
    native_tail = list(native_ref.model)[8:]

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
    return model


@torch.no_grad()
def deploy(model):
    """Collapse DEConv branches and fuse Conv+BN layers. Idempotent."""
    model.eval()
    model.fuse(verbose=False)
    return model
