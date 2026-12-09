# -*- coding: utf-8 -*-
"""
Paired Initialization & Safe Resume Trainer for Unified `Exp32_Spatial_Backbone` (16 Schemes):
  - Supports both `HRNetSpatialExp32` (8 Spatial schemes) and `HRNetRepStarFastFGBG` (8 FGBG schemes).
  - Copies identical-shape initial weights from a canonical `HRNetRepStarFast` (`B0`) reference built
    under the same RNG state (never trained detection checkpoints).
  - For `108ch` `P3` bypass variants (`B1, B2, B3, B7, B8`), initializes the `P3` lateral `1x1 Conv (108 -> 256)`
    such that the trailing `36` channels match `B0` exactly and the leading `72` bypass channels start at `0.0`,
    guaranteeing exact Epoch-0 equivalence to `B0` while delivering immediate step-1 gradients to the new `72` channels.
  - Locks `save_dir` and `--device` across `--resume` so Ultralytics never overrides the target single GPU.
"""

from __future__ import annotations

import copy
from pathlib import Path

import torch

import Exp32_Spatial_Backbone  # noqa: F401  (ensures non-invasive registration)
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.nn.tasks import RTDETRDetectionModel, yaml_model_load
from ultralytics.utils import RANK

PAIRED_BACKBONE_CLASSES = ("HRNetSpatialExp32", "HRNetRepStarFastFGBG")


def build_paired_spatial_model(cfg, nc: int = 1, verbose: bool = True) -> RTDETRDetectionModel:
    """Constructs `RTDETRDetectionModel` with exact paired initialization against `B0 (HRNetRepStarFast)`."""
    d = copy.deepcopy(cfg) if isinstance(cfg, dict) else yaml_model_load(cfg)
    bb_cls = str(d["backbone"][0][2])
    if bb_cls not in PAIRED_BACKBONE_CLASSES:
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

    # Locate P3 lateral 1x1 Conv (takes input from layer 1 `HRNetFeature[0]`, index 13 in canonical head)
    p3_lat_idx = next(
        (idx for idx, mod in enumerate(model.model) if getattr(mod, "f", None) == 1 and hasattr(mod, "conv")),
        13,
    )
    with torch.no_grad():
        a = model.model[p3_lat_idx].conv.weight
        b = ref.model[p3_lat_idx].conv.weight
        if a.shape[1] == 108 and b.shape[1] == 36 and a.shape[0] == b.shape[0]:
            a.zero_()
            a[:, 72:].copy_(b)

    print(
        f"[PAIRED INIT] {bb_cls}: copied {len(shared)} common tensors from B0 reference "
        f"(P3 lateral idx={p3_lat_idx}, in_ch={model.model[p3_lat_idx].conv.in_channels})",
        flush=True,
    )
    return model


class PairedTrainer(RTDETRTrainer):
    """Single-GPU Paired-Initialization RT-DETR Trainer with safe `--resume` device/directory locking."""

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
        if str(d["backbone"][0][2]) not in PAIRED_BACKBONE_CLASSES:
            return super().get_model(cfg, weights, verbose)
        return build_paired_spatial_model(d, nc=self.data["nc"], verbose=verbose and RANK == -1)
