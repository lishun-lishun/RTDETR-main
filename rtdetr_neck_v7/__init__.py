# -*- coding: utf-8 -*-
"""
Neck v7 Suite (`NeckN1` - `NeckN4`):
Parameter-Neutral / Speed-Neutral Neck Innovations with Paired RNG Initialization (`fork_rng`).
"""

from .common import CachedDeviceAIFI, ConvBNAct, _fuse_conv_bn_tensors, _fuse_conv_bn_to_conv
from .neck_n1_haar_fold import HaarFoldDown, LaplacianFoldRepC3, LaplacianFoldRepConv
from .neck_n2_cdc_rep import CDCRepC3, CDCRepConv
from .neck_n3_quality_aux import NeckQualityAuxCriterion, NeckQualityAuxTap, build_neck_quality_aux_criterion
from .neck_n4_slimp5_subpixel import HaarUnshuffleF3ToF4, PairedTrimRepC3, SubPixelF4ToF3

__all__ = [
    "_fuse_conv_bn_tensors",
    "_fuse_conv_bn_to_conv",
    "ConvBNAct",
    "CachedDeviceAIFI",
    "HaarFoldDown",
    "LaplacianFoldRepConv",
    "LaplacianFoldRepC3",
    "CDCRepConv",
    "CDCRepC3",
    "NeckQualityAuxTap",
    "NeckQualityAuxCriterion",
    "build_neck_quality_aux_criterion",
    "PairedTrimRepC3",
    "SubPixelF4ToF3",
    "HaarUnshuffleF3ToF4",
]
