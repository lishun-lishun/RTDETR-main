# -*- coding: utf-8 -*-
"""UAV_10Backbones_Suite: 10 Distinct High-Speed Tiny-UAV Backbones + Dual Baselines (12 Experiments)
locked to the 0.707 pure-FP32 `anti_detr_default.yaml` recipe.
"""
from __future__ import annotations

import ultralytics.nn.tasks as _tasks  # noqa: F401 - avoid circular import

from .backbones import (
    ALL_12_EXPS,
    B4_FullStage1_S3,
    B5_Stage2BiFoldNet,
    B6_FoveaFoldNet,
    B7_PolyPhaseRepNet,
    B8_ISTARPCANet,
    B9_UAVHGNetv2,
    B10_RepFreqStarNet,
    BACKBONE_CLASS_MAP,
    EXP_SPECS,
    S1_DenseBase,
    S2_DirectP2Fold,
    S3_SemGateP2Fold,
    register_uav_10_backbones,
)

__all__ = [
    "ALL_12_EXPS",
    "EXP_SPECS",
    "BACKBONE_CLASS_MAP",
    "S1_DenseBase",
    "S2_DirectP2Fold",
    "S3_SemGateP2Fold",
    "B4_FullStage1_S3",
    "B5_Stage2BiFoldNet",
    "B6_FoveaFoldNet",
    "B7_PolyPhaseRepNet",
    "B8_ISTARPCANet",
    "B9_UAVHGNetv2",
    "B10_RepFreqStarNet",
    "register_uav_10_backbones",
]
