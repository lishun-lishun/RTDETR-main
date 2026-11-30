# -*- coding: utf-8 -*-
"""
`rtdetr_imp3_v2`:
Five mutually orthogonal post-Encoder backend innovations for tiny/small UAV RT-DETR detection:
  1. `Head1_SubPixelFDR`  : Stride-Floored Non-Uniform Sub-Pixel FDR + GO-LSD Self-Distillation
  2. `Head2_MRFDeform`    : Minimum-Receptive-Field Deformable Sampling + Micro-Anchor Calibration
  3. `Head3_CAHMAL`       : Curriculum-Annealed Hybrid Geometry-Wasserstein Matching & High-IoU MAL
  4. `Head4_IMRDenseSup`  : Training-Only Instructive Multi-Route O2M Supervision + SA Perturbation
  5. `Head5_LDCQuerySel`  : Scale-Independent Salience + Location-Debiased IoU + Soft-Peak QuerySel
"""

from __future__ import annotations

from ultralytics.models.utils.loss import RTDETRDetectionLoss

from .head1_subpixel_fdr import (
    FDRTransformerDecoder,
    SubPixelFDRCriterion,
    SubPixelFDRDecoder,
    build_nonuniform_subpixel_grid,
)
from .head2_mrf_deform import (
    MRFDeformDecoder,
    MRFDeformDecoderLayer,
    MRFMSDeformAttn,
    MRFTransformerDecoder,
)
from .head3_ca_hmal import (
    CAHMALCriterion,
    CAHMALMatcher,
    compute_curriculum_schedule,
)
from .head4_imr_densesup import (
    IMRDenseSupCriterion,
    IMRDenseSupDecoder,
)
from .head5_ldc_querysel import (
    LDCQuerySelCriterion,
    LDCQuerySelDecoder,
)


def build_imp3_v2_criterion(nc: int, cfg: dict | None):
    """Instantiate the criterion matching `yaml['imp3_v2']['scheme']` with zero monkey-patching."""
    cfg = cfg or {}
    scheme = str(cfg.get("scheme", "")).lower().strip()
    base_kwargs = dict(
        nc=nc,
        use_vfl=True,
        use_sl=False,
        use_emasl=False,
        use_svfl=False,
        use_emasvfl=False,
        use_mal=False,
    )
    if scheme == "subpixel_fdr":
        return SubPixelFDRCriterion(
            **base_kwargs,
            fgl_weight=float(cfg.get("fgl_weight", 0.25)),
            golsd_weight=float(cfg.get("golsd_weight", 0.50)),
            um_weight=float(cfg.get("um_weight", 0.02)),
            um_warmup_epochs=float(cfg.get("um_warmup_epochs", 20.0)),
        )
    if scheme == "ca_hmal":
        return CAHMALCriterion(
            **base_kwargs,
            warmup_frac=float(cfg.get("warmup_frac", 0.60)),
            gamma_start=float(cfg.get("gamma_start", 1.0)),
            gamma_end=float(cfg.get("gamma_end", 1.75)),
            focaler_d=float(cfg.get("focaler_d", 0.20)),
            focaler_u=float(cfg.get("focaler_u", 0.90)),
            max_nwd_blend=float(cfg.get("max_nwd_blend", 0.50)),
            nwd_const=float(cfg.get("nwd_const", 0.025)),
            max_scale_weight=float(cfg.get("max_scale_weight", 2.2)),
        )
    if scheme == "imr_densesup":
        return IMRDenseSupCriterion(
            **base_kwargs,
            o2m_loss_weight=float(cfg.get("o2m_loss_weight", 0.50)),
        )
    if scheme == "ldc_querysel":
        return LDCQuerySelCriterion(
            **base_kwargs,
            salience_weight=float(cfg.get("salience_weight", 0.25)),
            iou_cal_weight=float(cfg.get("iou_cal_weight", 0.50)),
        )
    # mrf_deform or fallback uses standard RTDETRDetectionLoss (VFL + L1 + GIoU)
    return RTDETRDetectionLoss(**base_kwargs)


__all__ = [
    "build_nonuniform_subpixel_grid",
    "FDRTransformerDecoder",
    "SubPixelFDRDecoder",
    "SubPixelFDRCriterion",
    "MRFMSDeformAttn",
    "MRFDeformDecoderLayer",
    "MRFTransformerDecoder",
    "MRFDeformDecoder",
    "compute_curriculum_schedule",
    "CAHMALMatcher",
    "CAHMALCriterion",
    "IMRDenseSupDecoder",
    "IMRDenseSupCriterion",
    "LDCQuerySelDecoder",
    "LDCQuerySelCriterion",
    "build_imp3_v2_criterion",
]
