# -*- coding: utf-8 -*-
"""
NeckN3 (`QualityAuxCCFM`): Training-Only Multi-Scale IoU-Quality & Sub-Pixel Box Auxiliary Supervised Neck.
  - Directly resolves the key finding in `reports/neck_v4_dut_diagnosis.md`:
      1. In standard RT-DETR, 99.9% of the 8,400 Neck tokens (`F3, F4, F5`) never receive direct box
         regression gradients, and off-center grid tokens often out-score accurate high-IoU center tokens
         (`NeckR` generated +25 `IoU>=0.75` tiny-UAV boxes yet lost Top-1 ranking!).
      2. `NeckQualityAuxTap` is a pure identity pass-through (`return x`) on the forward path, while
         attaching a `fork_rng` training-only dense sub-pixel `(l, t, r, b)` GIoU + Quality-Focal
         supervision head onto `[F3, F4, F5]`.
      3. During `eval()` and `switch_to_deploy()`, `aux_head` is never executed and is completely
         stripped (`+0.00M` deploy params, `+0.00` deploy GFLOPs, `+0.00ms` deploy latency!).
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["NeckQualityAuxTap", "NeckQualityAuxCriterion", "build_neck_quality_aux_criterion"]


class NeckQualityAuxTap(nn.Module):
    """
    Forward identity pass-through on `F_l` (`return x`), caching dense `(cls_quality, ltrb)` predictions
    ONLY when `self.training and torch.is_grad_enabled()`. Stripped completely at `switch_to_deploy()`.
    """

    def __init__(self, c1: int, nc: int = 1, level: int = 0, hidden: int = 64):
        super().__init__()
        self.c1 = int(c1)
        self.nc = int(nc)
        self.level = int(level)
        hidden = int(hidden)
        with torch.random.fork_rng(devices=[]):
            self.stem = nn.Sequential(
                nn.Conv2d(self.c1, hidden, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(hidden),
                nn.SiLU(inplace=False),
            )
            self.pred = nn.Conv2d(hidden, self.nc + 4, kernel_size=1, stride=1, padding=0, bias=True)
            prior_bias = -math.log((1.0 - 0.01) / 0.01)
            nn.init.constant_(self.pred.bias[: self.nc], prior_bias)
            nn.init.constant_(self.pred.bias[self.nc :], 0.0)
        self._cached_pred: Optional[torch.Tensor] = None
        self.fused = False

    def __deepcopy__(self, memo):
        saved = self._cached_pred
        self._cached_pred = None
        try:
            cls = self.__class__
            res = cls.__new__(cls)
            memo[id(self)] = res
            for k, v in self.__dict__.items():
                setattr(res, k, copy.deepcopy(v, memo))
            return res
        finally:
            self._cached_pred = saved

    def pop_cached_pred(self) -> Optional[torch.Tensor]:
        p = self._cached_pred
        self._cached_pred = None
        return p

    def switch_to_deploy(self):
        self._cached_pred = None
        for attr in ("stem", "pred"):
            if hasattr(self, attr):
                delattr(self, attr)
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and torch.is_grad_enabled() and not getattr(self, "fused", False) and hasattr(self, "pred"):
            self._cached_pred = self.pred(self.stem(x))
        else:
            self._cached_pred = None
        return x


def _pairwise_iou_giou_aligned(boxes1: torch.Tensor, boxes2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Aligned elementwise IoU & GIoU for `boxes1, boxes2` of shape `[N, 4]` in `(x1, y1, x2, y2)`."""
    x1 = torch.maximum(boxes1[:, 0], boxes2[:, 0])
    y1 = torch.maximum(boxes1[:, 1], boxes2[:, 1])
    x2 = torch.minimum(boxes1[:, 2], boxes2[:, 2])
    y2 = torch.minimum(boxes1[:, 3], boxes2[:, 3])
    inter = (x2 - x1).clamp(min=0.0) * (y2 - y1).clamp(min=0.0)

    a1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0.0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0.0)
    a2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0.0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0.0)
    union = (a1 + a2 - inter).clamp(min=1e-7)
    iou = inter / union

    cx1 = torch.minimum(boxes1[:, 0], boxes2[:, 0])
    cy1 = torch.minimum(boxes1[:, 1], boxes2[:, 1])
    cx2 = torch.maximum(boxes1[:, 2], boxes2[:, 2])
    cy2 = torch.maximum(boxes1[:, 3], boxes2[:, 3])
    c_area = ((cx2 - cx1).clamp(min=0.0) * (cy2 - cy1).clamp(min=0.0)).clamp(min=1e-7)
    giou = iou - (c_area - union) / c_area
    return iou, giou


class NeckQualityAuxCriterion(nn.Module):
    """
    Wraps standard `RTDETRDetectionLoss` and adds dense IoU-Quality Focal + Sub-Pixel GIoU supervision
    on `[F3, F4, F5]` harvested from `NeckQualityAuxTap` modules during training.
    """

    def __init__(self, base_criterion: nn.Module, taps: List[NeckQualityAuxTap], nc: int, weight: float = 0.25):
        super().__init__()
        self.base = base_criterion
        # Store weak/plain python list so parameters are NOT double-registered in model.modules()
        object.__setattr__(self, "_taps", list(taps))
        self.nc = int(nc)
        self.weight = float(weight)

    def _compute_aux(self, preds_lvl: List[torch.Tensor], batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        dev = preds_lvl[0].device
        dev_type = "cuda" if dev.type == "cuda" else "cpu"
        with torch.amp.autocast(dev_type, enabled=False):
            preds_f32 = [p.float() for p in preds_lvl]
            bs = preds_f32[0].shape[0]
            nc = self.nc

            cls_targets = []
            cls_logits_all = []
            pos_pred_boxes = []
            pos_gt_boxes = []

            b_idx = batch["batch_idx"].view(-1).to(device=dev, dtype=torch.long)
            gt_cls = batch["cls"].view(-1).to(device=dev, dtype=torch.long)
            gt_xywh = batch["bboxes"].to(device=dev, dtype=torch.float32)

            # Scale ranges in normalized coordinates (at 640: F3 <= 96px, F4 in [12px, 256px], F5 >= 32px)
            bounds = [(0.0, 96.0 / 640.0), (12.0 / 640.0, 256.0 / 640.0), (32.0 / 640.0, 2.0)]

            for lvl_i, pred in enumerate(preds_f32):
                _, _, h, w = pred.shape
                cls_logit = pred[:, :nc, :, :]  # (B, nc, H, W)
                reg_raw = pred[:, nc:, :, :]    # (B, 4, H, W)
                target_q = torch.zeros_like(cls_logit)

                if gt_xywh.numel() > 0:
                    gy_grid = (torch.arange(h, device=dev, dtype=torch.float32) + 0.5) / float(h)
                    gx_grid = (torch.arange(w, device=dev, dtype=torch.float32) + 0.5) / float(w)

                    lo, hi = bounds[min(lvl_i, len(bounds) - 1)]
                    max_side = gt_xywh[:, 2:].amax(dim=1)
                    in_scale = (max_side >= lo) & (max_side <= hi)
                    if lvl_i == 0:
                        in_scale = in_scale | (max_side < bounds[0][1])
                    elif lvl_i == len(preds_f32) - 1:
                        in_scale = in_scale | (max_side > bounds[-1][0])

                    valid_ids = torch.nonzero(in_scale, as_tuple=False).squeeze(-1)
                    for gid in valid_ids.tolist():
                        bi = int(b_idx[gid].item())
                        if bi < 0 or bi >= bs:
                            continue
                        ci = int(gt_cls[gid].item())
                        if ci < 0 or ci >= nc:
                            continue
                        cx, cy, bw, bh = gt_xywh[gid]
                        gx0, gy0 = cx - 0.5 * bw, cy - 0.5 * bh
                        gx1, gy1 = cx + 0.5 * bw, cy + 0.5 * bh

                        ix_c = int(torch.clamp((cx * w).floor(), 0, w - 1).item())
                        iy_c = int(torch.clamp((cy * h).floor(), 0, h - 1).item())
                        xs = torch.arange(max(0, ix_c - 1), min(w, ix_c + 2), device=dev, dtype=torch.long)
                        ys = torch.arange(max(0, iy_c - 1), min(h, iy_c + 2), device=dev, dtype=torch.long)
                        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
                        yy_f, xx_f = yy.reshape(-1), xx.reshape(-1)

                        # Predict normalized (l, t, r, b) from grid cell centers
                        ltrb = F.softplus(reg_raw[bi, :, yy_f, xx_f]).permute(1, 0)  # (K, 4)
                        px_c = gx_grid[xx_f]
                        py_c = gy_grid[yy_f]
                        step_x, step_y = 1.0 / float(w), 1.0 / float(h)
                        pred_b = torch.stack(
                            [
                                (px_c - ltrb[:, 0] * step_x).clamp(0.0, 1.0),
                                (py_c - ltrb[:, 1] * step_y).clamp(0.0, 1.0),
                                (px_c + ltrb[:, 2] * step_x).clamp(0.0, 1.0),
                                (py_c + ltrb[:, 3] * step_y).clamp(0.0, 1.0),
                            ],
                            dim=-1,
                        )
                        gt_b = torch.stack([gx0, gy0, gx1, gy1]).unsqueeze(0).expand_as(pred_b)
                        iou_k, _ = _pairwise_iou_giou_aligned(pred_b, gt_b)
                        pos_pred_boxes.append(pred_b)
                        pos_gt_boxes.append(gt_b)

                        q_val = iou_k.detach().clamp(0.05, 1.0)
                        cur = target_q[bi, ci, yy_f, xx_f]
                        target_q[bi, ci, yy_f, xx_f] = torch.maximum(cur, q_val)

                cls_logits_all.append(cls_logit.flatten(2))
                cls_targets.append(target_q.flatten(2))

            logits_cat = torch.cat(cls_logits_all, dim=2)   # (B, nc, N_all)
            targets_cat = torch.cat(cls_targets, dim=2)     # (B, nc, N_all)
            probs = torch.sigmoid(logits_cat)
            pos_mask = targets_cat > 0.0
            num_pos = float(pos_mask.sum().item())
            norm = max(num_pos, float(bs) * 4.0)

            # Quality Focal / Varifocal weighting: high-IoU center cells dominate, background sky suppressed
            focal_weight = torch.where(
                pos_mask,
                targets_cat * (targets_cat - probs).abs().pow(1.5) + 0.25 * targets_cat,
                0.75 * probs.pow(2.0),
            )
            bce = F.binary_cross_entropy_with_logits(logits_cat, targets_cat, reduction="none")
            loss_qfl = (focal_weight * bce).sum() / norm

            if pos_pred_boxes:
                p_boxes = torch.cat(pos_pred_boxes, dim=0)
                g_boxes = torch.cat(pos_gt_boxes, dim=0)
                iou_all, giou_all = _pairwise_iou_giou_aligned(p_boxes, g_boxes)
                w_box = iou_all.detach().clamp(min=0.1)
                loss_box = ((1.0 - giou_all) * w_box).sum() / w_box.sum().clamp(min=1.0)
            else:
                loss_box = sum(p[:, nc:, :, :].sum() * 0.0 for p in preds_f32)

            return self.weight * (loss_qfl + 1.5 * loss_box)

    def forward(self, preds, batch, dn_bboxes=None, dn_scores=None, dn_meta=None, **kwargs):
        loss_dict = self.base(preds, batch, dn_bboxes=dn_bboxes, dn_scores=dn_scores, dn_meta=dn_meta, **kwargs)
        taps: List[NeckQualityAuxTap] = object.__getattribute__(self, "_taps")
        aux_preds = [t.pop_cached_pred() for t in taps]
        if all(p is not None for p in aux_preds):
            loss_dict["loss_neck_qaux"] = self._compute_aux(aux_preds, batch)
        return loss_dict


def build_neck_quality_aux_criterion(model: nn.Module, nc: int, cfg: dict) -> nn.Module:
    from ultralytics.models.utils.loss import RTDETRDetectionLoss

    base = RTDETRDetectionLoss(
        nc=nc,
        use_vfl=True,
        use_sl=False,
        use_emasl=False,
        use_svfl=False,
        use_emasvfl=False,
        use_mal=False,
    )
    taps = [m for m in model.modules() if isinstance(m, NeckQualityAuxTap)]
    taps.sort(key=lambda m: m.level)
    weight = float(cfg.get("weight", 0.25))
    return NeckQualityAuxCriterion(base_criterion=base, taps=taps, nc=nc, weight=weight)
