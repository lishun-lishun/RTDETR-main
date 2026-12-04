# -*- coding: utf-8 -*-
"""RT-DETR Neck v14 (N29 - N36): Zero/Negative-Overhead Anti-Bloat & Scale-Calibrated Neck Innovations."""

from .modules import (
    AnisoClampRepC3,
    AnisoClampRepConv,
    LatentCDCBypassRepC3,
    LocalContrastRepC3,
    LocalContrastRepConv,
    MexicanHatRepC3,
    MexicanHatRepConv,
    PreUpScaleNormBlock,
    ScaleTempRepC3,
)

__all__ = [
    "MexicanHatRepConv",
    "MexicanHatRepC3",
    "PreUpScaleNormBlock",
    "LocalContrastRepConv",
    "LocalContrastRepC3",
    "AnisoClampRepConv",
    "AnisoClampRepC3",
    "LatentCDCBypassRepC3",
    "ScaleTempRepC3",
]
