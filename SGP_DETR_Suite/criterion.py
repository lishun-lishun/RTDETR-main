"""Innovation 3B: Uncertainty-Debiased Box Regression Criterion (UDBR-Loss)."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from ultralytics.models.utils.loss import RTDETRDetectionLoss
from ultralytics.utils.metrics import bbox_iou


def _amp_disabled(tensor: torch.Tensor):
    dev_type = "cuda" if tensor.is_cuda else "cpu"
    return torch.amp.autocast(dev_type, enabled=False)


def compute_udbr_box_terms(
    pred_xywh: torch.Tensor,
    gt_xywh: torch.Tensor,
    log_wh_weight: float = 0.4,
    stride_floor: float = 8.0 / 640.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact FP32 coupled GIoU, center-aligned pure-shape loss, stride-floored location loss, and shape IoU.

    Breaking Theorem 2: Under center uncertainty delta_c, optimizing coupled IoU pushes
    predicted half-width to r* = r^2 / (r - |delta_c|) > r. Aligning centers in l_shape
    sets delta_c === 0, yielding a unique global minimum at (w, h) == (w_gt, h_gt).
    """
    with _amp_disabled(pred_xywh):
        p = pred_xywh.float()
        g = gt_xywh.float()
        px, py, pw, ph = p.unbind(-1)
        gx, gy, gw, gh = g.unbind(-1)
        pw = pw.clamp_min(1e-5)
        ph = ph.clamp_min(1e-5)
        gw = gw.clamp_min(1e-5)
        gh = gh.clamp_min(1e-5)
        p_c = torch.stack([px, py, pw, ph], dim=-1)
        g_c = torch.stack([gx, gy, gw, gh], dim=-1)

        l_giou_coupled = (1.0 - bbox_iou(p_c, g_c, xywh=True, GIoU=True).squeeze(-1)).mean()

        # Projection 1: Center-aligned pure-shape IoU (delta_c === 0 => zero inflation bias)
        inter_shape = torch.minimum(pw, gw) * torch.minimum(ph, gh)
        union_shape = (pw * ph + gw * gh - inter_shape).clamp_min(1e-12)
        iou_shape = (inter_shape / union_shape).clamp(0.0, 1.0)
        log_w = torch.log(pw.clamp_min(1e-4) / gw.detach().clamp_min(1e-4))
        log_h = torch.log(ph.clamp_min(1e-4) / gh.detach().clamp_min(1e-4))
        zeros = torch.zeros_like(log_w)
        l_log_wh = F.smooth_l1_loss(log_w, zeros, beta=0.05, reduction="mean") + F.smooth_l1_loss(
            log_h, zeros, beta=0.05, reduction="mean"
        )
        l_shape = (1.0 - iou_shape).mean() + float(log_wh_weight) * l_log_wh

        # Projection 2: Stride-floored pure-location GIoU
        floor_t = torch.full_like(gw, float(stride_floor))
        w_ref = torch.maximum(gw.detach(), floor_t)
        h_ref = torch.maximum(gh.detach(), floor_t)
        p_loc = torch.stack([px, py, w_ref, h_ref], dim=-1)
        g_loc = torch.stack([gx.detach(), gy.detach(), w_ref, h_ref], dim=-1)
        l_loc = (1.0 - bbox_iou(p_loc, g_loc, xywh=True, GIoU=True).squeeze(-1)).mean()

    return l_giou_coupled, l_shape, l_loc, iou_shape


class UDBRCriterion(RTDETRDetectionLoss):
    """Training-only Uncertainty-Debiased Box Regression & Shape-Calibrated VFL Criterion.

    Preserves the host RTDETRDetectionModel 3-loss contract (loss_giou, loss_class, loss_bbox)
    with zero inference overhead (0 extra deploy parameters, 0 FLOPs).
    """

    def __init__(
        self,
        nc: int = 80,
        lambda_debiased: float = 0.5,
        log_wh_weight: float = 0.4,
        vfl_shape_alpha: float = 0.3,
        stride_floor: float = 8.0 / 640.0,
        **kwargs,
    ):
        super().__init__(nc=nc, **kwargs)
        self.lambda_debiased = float(lambda_debiased)
        self.log_wh_weight = float(log_wh_weight)
        self.vfl_shape_alpha = float(vfl_shape_alpha)
        self.stride_floor = float(stride_floor)

    def _get_loss_bbox(self, pred_bboxes: torch.Tensor, gt_bboxes: torch.Tensor, postfix: str = "") -> Dict[str, torch.Tensor]:
        name_bbox = f"loss_bbox{postfix}"
        name_giou = f"loss_giou{postfix}"
        if len(gt_bboxes) == 0:
            z = pred_bboxes.sum() * 0.0
            return {name_bbox: z, name_giou: z}

        n = float(len(gt_bboxes))
        with _amp_disabled(pred_bboxes):
            p = pred_bboxes.float()
            g = gt_bboxes.float()
            l_l1 = F.l1_loss(p, g, reduction="sum") / n
            l_giou_coupled, l_shape, l_loc, _ = compute_udbr_box_terms(
                p, g, log_wh_weight=self.log_wh_weight, stride_floor=self.stride_floor
            )
            lam = self.lambda_debiased
            l_geom = (1.0 - lam) * l_giou_coupled + lam * (0.5 * l_shape + 0.5 * l_loc)
            out_bbox = self.loss_gain["bbox"] * l_l1
            out_giou = self.loss_gain["giou"] * l_geom
        return {name_bbox: out_bbox.squeeze(), name_giou: out_giou.squeeze()}

    def _get_loss(
        self,
        pred_bboxes,
        pred_scores,
        gt_bboxes,
        gt_cls,
        gt_groups,
        masks=None,
        gt_mask=None,
        postfix="",
        match_indices=None,
    ):
        if match_indices is None:
            match_indices = self.matcher(
                pred_bboxes,
                pred_scores,
                gt_bboxes,
                gt_cls,
                gt_groups,
                masks=masks,
                gt_mask=gt_mask,
            )

        idx, gt_idx = self._get_index(match_indices)
        pred_matched, gt_matched = pred_bboxes[idx], gt_bboxes[gt_idx]

        bs, nq = pred_scores.shape[:2]
        targets = torch.full((bs, nq), self.nc, device=pred_scores.device, dtype=gt_cls.dtype)
        targets[idx] = gt_cls[gt_idx]

        gt_scores = torch.zeros([bs, nq], device=pred_scores.device, dtype=torch.float32)
        if len(gt_matched):
            with _amp_disabled(pred_scores):
                p_det = pred_matched.detach().float()
                g_det = gt_matched.detach().float()
                iou_raw = bbox_iou(p_det, g_det, xywh=True).squeeze(-1).clamp(0.0, 1.0)
                pw, ph = p_det[..., 2].clamp_min(1e-5), p_det[..., 3].clamp_min(1e-5)
                gw, gh = g_det[..., 2].clamp_min(1e-5), g_det[..., 3].clamp_min(1e-5)
                inter_s = torch.minimum(pw, gw) * torch.minimum(ph, gh)
                union_s = (pw * ph + gw * gh - inter_s).clamp_min(1e-12)
                iou_shape = (inter_s / union_s).clamp(0.0, 1.0)
                c_valid = (iou_raw > 0.05).float()
                alpha_q = self.vfl_shape_alpha
                cal_score = c_valid * (iou_raw.pow(1.0 - alpha_q) * iou_shape.pow(alpha_q))
                gt_scores[idx] = cal_score

        loss = {}
        loss.update(self._get_loss_class(pred_scores, targets, gt_scores, len(gt_matched), postfix))
        loss.update(self._get_loss_bbox(pred_matched, gt_matched, postfix))
        return loss


def build_udbr_criterion(nc: int, cfg: Optional[Dict] = None) -> UDBRCriterion:
    cfg = cfg or {}
    return UDBRCriterion(
        nc=int(nc),
        lambda_debiased=float(cfg.get("lambda_debiased", 0.5)),
        log_wh_weight=float(cfg.get("log_wh_weight", 0.4)),
        vfl_shape_alpha=float(cfg.get("vfl_shape_alpha", 0.3)),
        stride_floor=float(cfg.get("stride_floor", 8.0 / 640.0)),
        use_fl=True,
        use_vfl=True,
        use_sl=False,
        use_emasl=False,
        use_svfl=False,
        use_emasvfl=False,
        use_mal=False,
    )
