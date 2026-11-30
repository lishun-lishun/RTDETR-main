# -*- coding: utf-8 -*-
"""Bridge exporting `SaliencyRTDETRDecoder` & `LocalSaliencyBias` into `ultralytics.nn.modules`."""

from rtdetr_imp3_innovations.imp3_b_saliency_query_sel import LocalSaliencyBias
from rtdetr_imp3_innovations.rtdetr_imp3_patches import (
    SaliencyRTDETRDecoder,
    patch_rtdetr_imp3a_scale_adaptive_cdn,
    patch_rtdetr_imp3c_scale_matcher_o2m,
    patch_rtdetr_imp3d_scale_mpdiou,
)

__all__ = [
    "LocalSaliencyBias",
    "SaliencyRTDETRDecoder",
    "patch_rtdetr_imp3a_scale_adaptive_cdn",
    "patch_rtdetr_imp3c_scale_matcher_o2m",
    "patch_rtdetr_imp3d_scale_mpdiou",
]
