# -*- coding: utf-8 -*-
"""
Scheme 3 (`Head3_CAHMAL`):
Curriculum-Annealed Hybrid Geometry-Wasserstein Matching & High-IoU Focused Matchability Loss (`CA-HMAL`).

100% Training-Only Strategy (0 extra parameters, 0 GFLOPs, 0.00 ms deploy overhead).
Combines:
  - Early/tiny-only NWD matching & loss smoothing that cosine-anneals strictly to 0 by `0.6 * epochs`
  - Progressive Matchability-Aware power `gamma(t): 1.0 -> 1.75` (DEIM, CVPR 2025, arXiv:2412.04234)
  - High-IoU transition band Focaler-GIoU `[d=0.20, u=0.90]` (Focaler-IoU, arXiv:2401.10525)
  - Normalized small-target instance gradient balancing `w_j in [1.0, 2.2]`
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from ultralytics.models.utils.loss import RTDETRDetectionLoss
from ultralytics.models.utils.ops import HungarianMatcher
from ultralytics.utils.metrics import bbox_focaler_iou, bbox_iou

from .common import compute_nwd_xywh, fp32_autocast_disabled


def compute_curriculum_schedule(
    epoch: float,
    epochs: float,
    warmup_frac: float = 0.6,
    gamma_start: float = 1.0,
    gamma_end: float = 1.75,
) -> tuple[float, float]:
    """Return `(lambda_t, gamma_t)` where `lambda_t` cosine-anneals `1 -> 0` over `0 .. warmup_frac*epochs`."""
    total = max(float(epochs), 1.0)
    progress = min(max(float(epoch) / total, 0.0), 1.0)
    wf = max(float(warmup_frac), 1e-4)
    if progress >= wf:
        lambda_t = 0.0
    else:
        lambda_t = 0.5 * (1.0 + math.cos(math.pi * progress / wf))
    gamma_t = float(gamma_start) + (float(gamma_end) - float(gamma_start)) * (1.0 - lambda_t)
    return float(lambda_t), float(gamma_t)


class CAHMALMatcher(HungarianMatcher):
    """Hungarian matcher injecting annealed NWD cost only for small GTs during early/mid training."""

    def __init__(
        self,
        cost_gain=None,
        use_fl=True,
        with_mask=False,
        num_sample_points=12544,
        alpha=0.25,
        gamma=2.0,
        small_area_thresh: float = (16.0 / 640.0) ** 2,
        max_nwd_blend: float = 0.5,
        nwd_const: float = 0.025,
    ):
        super().__init__(
            cost_gain=cost_gain,
            use_fl=use_fl,
            with_mask=with_mask,
            num_sample_points=num_sample_points,
            alpha=alpha,
            gamma=gamma,
        )
        self.small_area_thresh = float(small_area_thresh)
        self.max_nwd_blend = float(max_nwd_blend)
        self.nwd_const = float(nwd_const)
        self.lambda_t = 1.0

    def forward(self, pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups, masks=None, gt_mask=None):
        bs, nq, nc = pred_scores.shape
        if sum(gt_groups) == 0:
            return [(torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long)) for _ in range(bs)]

        with fp32_autocast_disabled(pred_bboxes):
            ps = pred_scores.detach().float().view(-1, nc)
            ps = F.sigmoid(ps) if self.use_fl else F.softmax(ps, dim=-1)
            pb = pred_bboxes.detach().float().view(-1, 4)
            gb = gt_bboxes.float()

            ps = ps[:, gt_cls]
            if self.use_fl:
                neg_cost = (1 - self.alpha) * (ps ** self.gamma) * (-(1 - ps + 1e-8).log())
                pos_cost = self.alpha * ((1 - ps) ** self.gamma) * (-(ps + 1e-8).log())
                cost_class = pos_cost - neg_cost
            else:
                cost_class = -ps

            cost_bbox = (pb.unsqueeze(1) - gb.unsqueeze(0)).abs().sum(-1)
            cost_giou = 1.0 - bbox_iou(pb.unsqueeze(1), gb.unsqueeze(0), xywh=True, GIoU=True).squeeze(-1)

            if self.lambda_t > 1e-6:
                gt_area = (gb[:, 2] * gb[:, 3]).unsqueeze(0)  # [1, M]
                is_small = (gt_area < self.small_area_thresh).float()
                beta = self.max_nwd_blend * float(self.lambda_t) * is_small
                if torch.any(beta > 0):
                    nwd_pair = compute_nwd_xywh(pb.unsqueeze(1), gb.unsqueeze(0), const=self.nwd_const)
                    cost_giou = (1.0 - beta) * cost_giou + beta * (1.0 - nwd_pair)

            C = (
                self.cost_gain["class"] * cost_class
                + self.cost_gain["bbox"] * cost_bbox
                + self.cost_gain["giou"] * cost_giou
            )
            C[C.isnan() | C.isinf()] = 0.0
            C = C.view(bs, nq, -1).cpu()

        indices = [linear_sum_assignment(c[i]) for i, c in enumerate(C.split(gt_groups, -1))]
        gt_off = torch.as_tensor([0, *gt_groups[:-1]]).cumsum_(0)
        return [
            (torch.tensor(i, dtype=torch.long), torch.tensor(j, dtype=torch.long) + gt_off[k])
            for k, (i, j) in enumerate(indices)
        ]


class CAHMALCriterion(RTDETRDetectionLoss):
    """Training-only loss implementing Curriculum-Annealed Hybrid Matching & Matchability-Aware Loss."""

    def __init__(
        self,
        nc=80,
        warmup_frac: float = 0.6,
        gamma_start: float = 1.0,
        gamma_end: float = 1.75,
        focaler_d: float = 0.20,
        focaler_u: float = 0.90,
        small_area_thresh: float = (16.0 / 640.0) ** 2,
        max_nwd_blend: float = 0.5,
        nwd_const: float = 0.025,
        max_scale_weight: float = 2.2,
        **kwargs,
    ):
        super().__init__(nc=nc, **kwargs)
        self.warmup_frac = float(warmup_frac)
        self.gamma_start = float(gamma_start)
        self.gamma_end = float(gamma_end)
        self.focaler_d = float(focaler_d)
        self.focaler_u = float(focaler_u)
        self.small_area_thresh = float(small_area_thresh)
        self.max_nwd_blend = float(max_nwd_blend)
        self.nwd_const = float(nwd_const)
        self.max_scale_weight = float(max_scale_weight)

        self._cur_lambda = 1.0
        self._cur_gamma = float(gamma_start)
        self._last_epoch = 0.0
        self._last_epochs = 150.0

        self.matcher = CAHMALMatcher(
            cost_gain={"class": 2, "bbox": 5, "giou": 2},
            small_area_thresh=self.small_area_thresh,
            max_nwd_blend=self.max_nwd_blend,
            nwd_const=self.nwd_const,
        )

    def _sync_curriculum(self, batch: dict):
        if self.training and "epoch" in batch:
            self._last_epoch = float(batch["epoch"])
            self._last_epochs = float(batch.get("epochs", 150.0))
        lambda_t, gamma_t = compute_curriculum_schedule(
            epoch=self._last_epoch,
            epochs=self._last_epochs,
            warmup_frac=self.warmup_frac,
            gamma_start=self.gamma_start,
            gamma_end=self.gamma_end,
        )
        self._cur_lambda = lambda_t
        self._cur_gamma = gamma_t
        self.matcher.lambda_t = lambda_t

    def _get_loss_class(self, pred_scores, targets, gt_scores, num_gts, postfix=""):
        name_class = f"loss_class{postfix}"
        bs, nq = pred_scores.shape[:2]
        one_hot = torch.zeros((bs, nq, self.nc + 1), dtype=torch.int64, device=targets.device)
        one_hot.scatter_(2, targets.unsqueeze(-1), 1)
        one_hot = one_hot[..., :-1].float()
        target_scores = gt_scores.view(bs, nq, 1).float() * one_hot

        if num_gts > 0:
            # Smoothly transition positive weight from VFL (`target_scores`) to DEIM MAL (`one_hot`)
            lam = float(self._cur_lambda)
            pred_prob = pred_scores.detach().float().sigmoid()
            pos_weight = lam * target_scores + (1.0 - lam) * one_hot
            weight = 0.75 * pred_prob.pow(2.0) * (1.0 - one_hot) + pos_weight
            with fp32_autocast_disabled(pred_scores):
                loss_cls = (
                    F.binary_cross_entropy_with_logits(pred_scores.float(), target_scores, reduction="none") * weight
                ).mean(1).sum()
        else:
            loss_cls = self.fl(pred_scores, one_hot)
        loss_cls /= max(num_gts, 1) / nq
        return {name_class: loss_cls.squeeze() * self.loss_gain["class"]}

    def _get_loss_bbox(self, pred_bboxes, gt_bboxes, postfix=""):
        name_bbox = f"loss_bbox{postfix}"
        name_giou = f"loss_giou{postfix}"
        loss = {}
        if len(gt_bboxes) == 0:
            loss[name_bbox] = torch.tensor(0.0, device=self.device)
            loss[name_giou] = torch.tensor(0.0, device=self.device)
            return loss

        with fp32_autocast_disabled(pred_bboxes):
            pb = pred_bboxes.float()
            gb = gt_bboxes.float()
            gt_area = (gb[:, 2] * gb[:, 3]).clamp(min=1e-8)
            w_scale = (self.small_area_thresh / gt_area).pow(0.25).clamp(1.0, self.max_scale_weight)
            w_norm = (w_scale / w_scale.mean().clamp(min=1e-6)).detach()

            l1_per = (pb - gb).abs().sum(-1)
            loss[name_bbox] = self.loss_gain["bbox"] * (l1_per * w_norm).sum() / len(gt_bboxes)

            foc_giou = bbox_focaler_iou(
                pb, gb, xywh=True, GIoU=True, d=self.focaler_d, u=self.focaler_u
            ).squeeze(-1)
            loss_geom = 1.0 - foc_giou

            if self._cur_lambda > 1e-6:
                is_small = (gt_area < self.small_area_thresh).float()
                beta = self.max_nwd_blend * float(self._cur_lambda) * is_small
                if torch.any(beta > 0):
                    nwd = compute_nwd_xywh(pb, gb, const=self.nwd_const)
                    loss_geom = (1.0 - beta) * loss_geom + beta * (1.0 - nwd)

            loss[name_giou] = self.loss_gain["giou"] * (loss_geom * w_norm).sum() / len(gt_bboxes)
        return {k: v.squeeze() for k, v in loss.items()}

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
                pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups, masks=masks, gt_mask=gt_mask
            )

        idx, gt_idx = self._get_index(match_indices)
        pred_pos, gt_pos = pred_bboxes[idx], gt_bboxes[gt_idx]

        bs, nq = pred_scores.shape[:2]
        targets = torch.full((bs, nq), self.nc, device=pred_scores.device, dtype=gt_cls.dtype)
        targets[idx] = gt_cls[gt_idx]

        gt_scores = torch.zeros([bs, nq], device=pred_scores.device, dtype=torch.float32)
        if len(gt_pos):
            with fp32_autocast_disabled(pred_pos):
                ious = bbox_iou(pred_pos.detach().float(), gt_pos.float(), xywh=True).squeeze(-1).clamp(0.0, 1.0)
                gt_scores[idx] = ious.pow(self._cur_gamma)

        loss = {}
        loss.update(self._get_loss_class(pred_scores, targets, gt_scores, len(gt_pos), postfix))
        loss.update(self._get_loss_bbox(pred_pos, gt_pos, postfix))
        return loss

    def forward(self, preds, batch, dn_bboxes=None, dn_scores=None, dn_meta=None, train_cache=None):
        self._sync_curriculum(batch)
        return super().forward(preds, batch, dn_bboxes=dn_bboxes, dn_scores=dn_scores, dn_meta=dn_meta)


__all__ = [
    "compute_curriculum_schedule",
    "CAHMALMatcher",
    "CAHMALCriterion",
]
