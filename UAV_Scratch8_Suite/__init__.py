# -*- coding: utf-8 -*-
"""UAV_Scratch8_Suite: 7 First-Principles Scratch-Native Tiny-UAV Backbones + Vanilla R18 Baseline (8 Exps).

100% Zero Pretraining Policy:
  - Zero ImageNet / COCO / timm / torchvision / HRNet weight loading anywhere in this package.
  - All 8 experiments share the exact Native RT-DETR Neck (`AIFI=[1024, 8], RepC3=[256, 0.5] x3`)
    and 3-scale `RTDETRDecoder` (`[P3/8, P4/16, P5/32]`, 8,400 tokens @ 640x640) under the locked
    pure-FP32 `ultralytics/cfg/anti_detr_default.yaml` training protocol.
"""
from __future__ import annotations

import ultralytics.nn.tasks as _tasks  # noqa: F401 - import tasks first to prevent circular import

from .backbones import (
    ALL_8_SCRATCH_EXPS,
    BACKBONE_CLASS_MAP,
    EXP_SPECS,
    AsymCoupledNet,
    CFARContextNet,
    DenseAggUAVNet,
    DoGCSCNet,
    OrthoStarNet,
    SRDNet,
    WPDNet,
    register_uav_scratch8_backbones,
)

__all__ = [
    "ALL_8_SCRATCH_EXPS",
    "EXP_SPECS",
    "BACKBONE_CLASS_MAP",
    "SRDNet",
    "DoGCSCNet",
    "DenseAggUAVNet",
    "WPDNet",
    "AsymCoupledNet",
    "OrthoStarNet",
    "CFARContextNet",
    "register_uav_scratch8_backbones",
]
