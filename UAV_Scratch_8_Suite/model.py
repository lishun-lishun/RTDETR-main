"""The reference and every candidate use the same freshly randomized native head."""
import hashlib

import torch
from torch import nn

from . import specs
from .specs import R18


def validate_graph(model, name, suite=specs):
    cfg = suite.spec(name)
    if any(model.yaml.get(k) != v for k, v in cfg.items()):
        raise RuntimeError(f"Model changed after YAML parsing: {name}")
    first = len(cfg["backbone"])
    if name != R18:
        body = model.model[0]
        if type(body).__name__ != cfg["backbone"][0][2] or body.variant != suite.EXPERIMENTS[name]:
            raise RuntimeError(f"Incorrect scratch model: {name}")
    tail = list(model.model)[first:]
    if len(tail) != len(cfg["head"]):
        raise RuntimeError("Unexpected RT-DETR neck depth")
    for layer, (source, _, module, _) in zip(tail, cfg["head"]):
        if layer.f != source or type(layer).__name__ != module.split(".")[-1]:
            raise RuntimeError(f"Wrong edge or type at native layer {layer.i}")
    if ([len(m.m) for m in tail if type(m).__name__ == "RepC3"] != [3] * 4
            or tail[-1].num_queries != 300 or tail[-1].num_decoder_layers != 3):
        raise RuntimeError("Unexpected CCFM depth or decoder configuration")
    return nn.ModuleList(tail)


def digest(module):
    fingerprint = hashlib.sha256()
    for key, value in module.state_dict().items():
        fingerprint.update(key.encode())
        fingerprint.update(value.detach().cpu().contiguous().numpy().tobytes())
    return fingerprint.hexdigest()


def build(name, suite=specs):
    from ultralytics.nn.tasks import RTDETRDetectionModel

    # A different backbone consumes a different number of random draws. Construct the
    # native reference once, entirely in RAM, and preserve its RNG stream for training.
    torch.random.default_generator.manual_seed(0)
    reference = RTDETRDetectionModel(str(suite.model_file(R18)), nc=1, verbose=False)
    if name == R18:
        validate_graph(reference, name, suite)
        return reference
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = RTDETRDetectionModel(str(suite.model_file(name)), nc=1, verbose=False)
    native = validate_graph(reference, R18, suite)
    target = validate_graph(model, name, suite)
    # These are untrained modules from this call, never checkpoint weights. Keep
    # all native operations and update only their absolute routing indices.
    for old, new in zip(native, target):
        old.i, old.f = new.i, new.f
        model.model[new.i] = old
    validate_graph(model, name, suite)
    return model
