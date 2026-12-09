# -*- coding: utf-8 -*-
"""Non-invasive V2 pretrained-preserving lightweight backbone suite (V2-A/B/C/D) for RT-DETR UAV detection."""

from .backbones import (
    NEW_BACKBONE_REGISTRY,
    BridgeHRNet,
    HomoStarHRNet,
    PFWaveHRNet,
    SCRHRNet,
    register_new_backbones,
)

register_new_backbones()

__all__ = [
    "PFWaveHRNet",
    "BridgeHRNet",
    "SCRHRNet",
    "HomoStarHRNet",
    "NEW_BACKBONE_REGISTRY",
    "register_new_backbones",
]
