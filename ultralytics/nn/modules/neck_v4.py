# -*- coding: utf-8 -*-
"""Bridge module exposing `rtdetr_neck_v4` (`NeckO` - `NeckR`) inside `ultralytics.nn.modules`."""

from rtdetr_neck_v4 import (
    CoordCrossHairInject,
    DirectP3BoundaryResidual,
    DoGStarRefiner,
    HiResPeakTokenInjector,
    LosslessSPDFuseDown,
    NearestSubPixelUpsample,
    PeakGlobalGatherHub,
    SubPixelRefineP3,
)

__all__ = [
    "HiResPeakTokenInjector",
    "DirectP3BoundaryResidual",
    "DoGStarRefiner",
    "NearestSubPixelUpsample",
    "LosslessSPDFuseDown",
    "SubPixelRefineP3",
    "PeakGlobalGatherHub",
    "CoordCrossHairInject",
]
