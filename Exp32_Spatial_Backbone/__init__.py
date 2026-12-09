# -*- coding: utf-8 -*-
"""Unified Non-Invasive Exp32 Spatial + FGBG Backbone Innovation Package (16 Schemes)."""

from .fgbg_backbone import (
    VALID_FGBG_VARIANTS,
    HRNetRepStarFastFGBG,
    compute_fgbg_hard_sep_loss,
    patch_backbone_fgbg_aux_loss,
)
from .spatial_backbone import HRNetSpatialExp32, SPECS, register_spatial_backbone

register_spatial_backbone()

__all__ = [
    "HRNetSpatialExp32",
    "HRNetRepStarFastFGBG",
    "SPECS",
    "VALID_FGBG_VARIANTS",
    "register_spatial_backbone",
    "compute_fgbg_hard_sep_loss",
    "patch_backbone_fgbg_aux_loss",
]
