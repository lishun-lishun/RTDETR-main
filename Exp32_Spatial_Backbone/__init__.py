# -*- coding: utf-8 -*-
"""
Non-invasive Spatial-Fidelity Backbone Suite (`Exp32_Spatial_Backbone`: B0-B9) for RT-DETR Tiny-UAV Detection.
"""

from .spatial_backbone import HRNetSpatialExp32, SPECS, register_spatial_backbone
from .spatial_ops import (
    PhaseRepDown,
    SpatialPreservingStem,
    haar,
    haar_from_phases,
    inverse_haar,
    phase_code,
    phases,
)

register_spatial_backbone()

__all__ = [
    "SPECS",
    "HRNetSpatialExp32",
    "SpatialPreservingStem",
    "PhaseRepDown",
    "phases",
    "haar_from_phases",
    "haar",
    "inverse_haar",
    "phase_code",
    "register_spatial_backbone",
]
