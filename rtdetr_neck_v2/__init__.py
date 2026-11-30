# -*- coding: utf-8 -*-
"""
Next-generation lightweight Neck architectures (NeckF - NeckJ) designed for tiny UAV
detection with RT-DETR-R18 and HRNetStarFast backbones.
"""

from .common import (
    CachedFlashAIFI,
    ConvBNAct,
    RepAntiAliasDown,
    RepIdentityBlock,
    RepIdentityStage,
    _fuse_conv_bn_tensors,
    _fuse_conv_bn_to_conv,
)
from .neck_f_spc import SPCFuseP3, SPCFuseP4, SPCFuseP5
from .neck_g_cosi import OrthogonalSubspaceFusion
from .neck_h_palp import CoarseBandFuse, LaplacianDetailPreservingP3, PolyphaseTransposeUpsample
from .neck_i_smec import HermiteStarCrossFusion, RationalL2Downsample, SoftSNREnergyCalibrator
from .neck_j_hfrep import AbsorbedScaleAdd, PartialSingleHeadAIFI, RepAsymPlainStage

__all__ = [
    "ConvBNAct",
    "CachedFlashAIFI",
    "RepAntiAliasDown",
    "RepIdentityBlock",
    "RepIdentityStage",
    "SPCFuseP3",
    "SPCFuseP4",
    "SPCFuseP5",
    "OrthogonalSubspaceFusion",
    "PolyphaseTransposeUpsample",
    "LaplacianDetailPreservingP3",
    "CoarseBandFuse",
    "HermiteStarCrossFusion",
    "RationalL2Downsample",
    "SoftSNREnergyCalibrator",
    "PartialSingleHeadAIFI",
    "AbsorbedScaleAdd",
    "RepAsymPlainStage",
]
