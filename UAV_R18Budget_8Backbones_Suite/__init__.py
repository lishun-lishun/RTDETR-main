# -*- coding: utf-8 -*-
"""UAV_R18Budget_8Backbones_Suite: 8 Literature-Grounded Pure-Scratch Backbones at R18 Speed & Parameter Budget.

Design Axioms (Derived from DUT-Anti-UAV Empirical Post-Mortem + 2024-2026 Literature):
  1. 100% Zero Pretraining: Zero external weights anywhere.
  2. Unattenuated R18-D Gradient Highway: Standard `BN(gamma=1.0)` + `ReLU` + residual stride-2 shortcuts
     everywhere on the main trunk (eliminates the `bn_init=0.2` early underfitting bottleneck).
  3. Full R18 Representational Rank (`<= 19.87M Params, <= 58.01 GFLOPs, <= 1.03x R18 Latency`):
     Reallocates R18's redundant `Stage 5 (512ch, 8.40M @ 20x20)` budget into wide, deep high-resolution
     `P2 (64ch @ 160x160)`, `P3 (160~192ch @ 80x80)`, and full-rank `P4 (256ch @ 40x40)` stages.
  4. Untouched Native RT-DETR Neck (`AIFI=[1024, 8], RepC3=[256, 0.5] x3`) & 3-Scale `RTDETRDecoder`.
"""
from __future__ import annotations

import ultralytics.nn.tasks as _tasks  # noqa: F401 - prevent circular import

from .backbones import (
    ALL_8_R18BUDGET_EXPS,
    ALL_WITH_R18_EXPS,
    BACKBONE_CLASS_MAP,
    EXP_SPECS,
    HRBridgeDualStreamNet,
    HRDoGClutterNet,
    OverLoCKFocusNet,
    PKIPolyKernelNet,
    PinwheelPSFNet,
    RootResDCapReallocNet,
    SubPixelCentroidNet,
    WTConvWaveletPyramNet,
    register_uav_r18budget_backbones,
)

__all__ = [
    "ALL_8_R18BUDGET_EXPS",
    "ALL_WITH_R18_EXPS",
    "EXP_SPECS",
    "BACKBONE_CLASS_MAP",
    "RootResDCapReallocNet",
    "HRDoGClutterNet",
    "PinwheelPSFNet",
    "WTConvWaveletPyramNet",
    "PKIPolyKernelNet",
    "OverLoCKFocusNet",
    "HRBridgeDualStreamNet",
    "SubPixelCentroidNet",
    "register_uav_r18budget_backbones",
]
