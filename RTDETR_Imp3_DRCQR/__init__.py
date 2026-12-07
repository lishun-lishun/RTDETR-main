# -*- coding: utf-8 -*-
"""
`RTDETR_Imp3_DRCQR`:
Dynamic-Regime Sub-Pixel Refinement & Cross-Attention Collaborative Query Rescue (Innovation 3).

100% Training-Only / `net.fuse()`-Stripped Post-Encoder Backend Innovation:
  - `+0.00 M` deploy parameters
  - `+0.00` deploy GFLOPs
  - `+0` deploy CUDA kernels (`0.00 ms` inference latency overhead)
  - Compatible with `01_Baseline_R18`, `02_Baseline_HRNet`, `03_Exp31`, `04_Exp32`,
    and all `RTDETR_Neck_Rebuild` (`exp31/exp32 + N51-N57`) paired-init models.
"""

from .drcqr_core import (
    CQRAuxRoute,
    DRCQRConfig,
    DRCQRCriterion,
    DRCQRMatcher,
    drcqr_box_loss,
)
from .trainer import (
    DRCQRDetectionModel,
    DRCQRTrainer,
    build_drcqr_model,
)

__all__ = [
    "DRCQRConfig",
    "drcqr_box_loss",
    "DRCQRMatcher",
    "CQRAuxRoute",
    "DRCQRCriterion",
    "DRCQRDetectionModel",
    "DRCQRTrainer",
    "build_drcqr_model",
]
