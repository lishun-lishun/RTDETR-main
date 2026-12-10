# -*- coding: utf-8 -*-
"""
Paired Initialization & Safe Resume Trainer for `Exp32_OnDemand_Backbone`:
  - Builds `HRNetOnDemandExp32` and a canonical `HRNetRepStarFast` (`OD0`) reference under forked RNG,
    copying all shared Neck, Decoder, and matching Backbone weights from `OD0` so every variant starts
    from an aligned baseline at Epoch 0.
  - Locks `save_dir` and `--device` across `--resume` so single-GPU binding is never overridden.
"""

from __future__ import annotations

import copy
from pathlib import Path

import torch

import Exp32_OnDemand_Backbone  # noqa: F401
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.nn.tasks import RTDETRDetectionModel, yaml_model_load
from ultralytics.utils import RANK


def build_paired_ondemand_model(cfg, nc: int = 1, verbose: bool = True) -> RTDETRDetectionModel:
    """Constructs `RTDETRDetectionModel` with exact paired Neck/Head/Backbone initialization against `OD0`."""
    d = copy.deepcopy(cfg) if isinstance(cfg, dict) else yaml_model_load(cfg)
    bb_cls = str(d["backbone"][0][2])
    if bb_cls != "HRNetOnDemandExp32":
        return RTDETRDetectionModel(d, nc=nc, verbose=verbose)

    base = copy.deepcopy(d)
    pretrained_flag = bool(d["backbone"][0][3][0]) if d["backbone"][0][3] else True
    base["backbone"][0] = [-1, 1, "HRNetRepStarFast", [pretrained_flag]]

    with torch.random.fork_rng(devices=[]):
        model = RTDETRDetectionModel(d, nc=nc, verbose=verbose)
    ref = RTDETRDetectionModel(base, nc=nc, verbose=False)

    src = ref.state_dict()
    dst = model.state_dict()
    shared = {}
    for k, dv in dst.items():
        if k in src and src[k].shape == dv.shape:
            shared[k] = src[k]
        elif ".hr_mod." in k:
            alt_k = k.replace(".hr_mod.", ".")
            if alt_k in src and src[alt_k].shape == dv.shape:
                shared[k] = src[alt_k]
    model.load_state_dict(shared, strict=False)
    print(f"[PAIRED INIT] HRNetOnDemandExp32 ({d['backbone'][0][3][1]}): aligned {len(shared)} tensors with OD0", flush=True)
    return model


class PairedOnDemandTrainer(RTDETRTrainer):
    """Single-GPU Paired-Initialization Trainer with safe `--resume` device/directory locking."""

    _forced_device: str | None = None

    def check_resume(self, overrides):
        super().check_resume(overrides)
        if getattr(self, "resume", False):
            self.args.exist_ok = True
            if self._forced_device is not None:
                self.args.device = self._forced_device
            if isinstance(overrides, dict) and overrides.get("resume"):
                res_path = Path(str(overrides["resume"]))
                if res_path.is_file() and res_path.parent.name == "weights":
                    self.args.save_dir = str(res_path.parents[1])

    def get_model(self, cfg=None, weights=None, verbose=True):
        if weights is not None:
            return super().get_model(cfg, weights, verbose)
        d = copy.deepcopy(cfg) if isinstance(cfg, dict) else yaml_model_load(cfg)
        if str(d["backbone"][0][2]) != "HRNetOnDemandExp32":
            return super().get_model(cfg, weights, verbose)
        return build_paired_ondemand_model(d, nc=self.data["nc"], verbose=verbose and RANK == -1)
