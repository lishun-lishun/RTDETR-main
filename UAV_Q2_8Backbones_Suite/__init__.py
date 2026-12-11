# -*- coding: utf-8 -*-
"""UAV_Q2_8Backbones_Suite: 8 CAS-Q2 Publication-Grade Backbones for Real-Time UAV Tiny-Object RT-DETR."""
from __future__ import annotations

import ultralytics.nn.tasks as _tasks  # noqa: F401 - import tasks first to prevent circular import

from .q2_backbones import (
    Q1_SHFNet,
    Q2_SPDWaveNet,
    Q3_IsoDoGNet,
    Q4_RepHMSKNet,
    Q5_AsymTDGNet,
    Q6_DualMacroMicroNet,
    Q7_SubGridCoordNet,
    Q8_AeroApexNet,
    Q2_EXP_SPECS,
    UAVQ2Backbone,
    VALID_Q2_CLASSES,
    VALID_Q2_VARIANTS,
    register_uav_q2_backbones,
)

__all__ = [
    "UAVQ2Backbone",
    "Q1_SHFNet",
    "Q2_SPDWaveNet",
    "Q3_IsoDoGNet",
    "Q4_RepHMSKNet",
    "Q5_AsymTDGNet",
    "Q6_DualMacroMicroNet",
    "Q7_SubGridCoordNet",
    "Q8_AeroApexNet",
    "VALID_Q2_VARIANTS",
    "VALID_Q2_CLASSES",
    "Q2_EXP_SPECS",
    "register_uav_q2_backbones",
]
