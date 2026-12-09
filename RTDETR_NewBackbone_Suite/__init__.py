# -*- coding: utf-8 -*-
"""Non-invasive lightweight backbone innovation suite (Schemes A/B/C/D) for RT-DETR UAV detection."""

from .backbones import (
    NEW_BACKBONE_REGISTRY,
    FreqStarHRNet,
    LCHPNet,
    LiteHRDualNet,
    WaveHRRepNet,
    register_new_backbones,
)

register_new_backbones()

__all__ = [
    "WaveHRRepNet",
    "LiteHRDualNet",
    "LCHPNet",
    "FreqStarHRNet",
    "NEW_BACKBONE_REGISTRY",
    "register_new_backbones",
]
