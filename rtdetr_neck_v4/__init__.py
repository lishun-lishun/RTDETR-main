# -*- coding: utf-8 -*-
"""
Neck v4 Suite (`NeckO` - `NeckR`):
Zero-Trunk-Intrusion, Single-Branch Deploy-Fusible Neck Enhancements for Tiny UAV RT-DETR.
Preserves 100% of Native CCFM (`AIFI`, `Upsample(nearest)`, `Concat`, `RepC3(bn=False)`, `Conv(3,2)`)
with exact bit-for-bit baseline identity at `t=0`.
"""

from .common import ConvBNAct, _fuse_conv_bn_to_conv
from .neck_o_hires_aifi import DirectP3BoundaryResidual, HiResPeakTokenInjector
from .neck_p_dog_star import DoGStarRefiner
from .neck_q_subpixel_bialign import LosslessSPDFuseDown, NearestSubPixelUpsample, SubPixelRefineP3
from .neck_r_coord_gd import CoordCrossHairInject, PeakGlobalGatherHub

__all__ = [
    "ConvBNAct",
    "_fuse_conv_bn_to_conv",
    "HiResPeakTokenInjector",
    "DirectP3BoundaryResidual",
    "DoGStarRefiner",
    "NearestSubPixelUpsample",
    "LosslessSPDFuseDown",
    "SubPixelRefineP3",
    "PeakGlobalGatherHub",
    "CoordCrossHairInject",
]
