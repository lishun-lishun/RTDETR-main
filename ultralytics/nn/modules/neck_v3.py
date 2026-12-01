# -*- coding: utf-8 -*-
"""Bridge exporting `rtdetr_neck_v3` capacity-preserving modules into `ultralytics.nn.modules`."""

from rtdetr_neck_v3 import (
    CrossDiffStarGate,
    FastCachedAIFI,
    GDDistributeInject,
    GlobalGatherEncoder,
    HighFreqProtectedC3,
    IdRepC3,
    IdRepConv,
    PKIAsymRepC3,
    PKIRepBlock,
    PreDecoderSNRCalibrator,
    RepDWConv5x5,
    SPDPeakDown,
    SubPixelALPFUpsample,
)

__all__ = [
    "FastCachedAIFI",
    "IdRepConv",
    "IdRepC3",
    "SubPixelALPFUpsample",
    "HighFreqProtectedC3",
    "SPDPeakDown",
    "PKIRepBlock",
    "PKIAsymRepC3",
    "RepDWConv5x5",
    "GlobalGatherEncoder",
    "GDDistributeInject",
    "CrossDiffStarGate",
    "PreDecoderSNRCalibrator",
]
