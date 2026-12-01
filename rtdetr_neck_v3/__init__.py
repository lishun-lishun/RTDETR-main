# -*- coding: utf-8 -*-
"""Capacity-preserving Baseline-Superset Neck v3 modules (`NeckK` - `NeckN`)."""

from .common import FastCachedAIFI, IdRepC3, IdRepConv
from .neck_k_freqalign import HighFreqProtectedC3, SubPixelALPFUpsample
from .neck_l_spdpeak import PKIAsymRepC3, PKIRepBlock, SPDPeakDown
from .neck_m_globalgd import GDDistributeInject, GlobalGatherEncoder, RepDWConv5x5
from .neck_n_snrcalib import CrossDiffStarGate, PreDecoderSNRCalibrator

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
