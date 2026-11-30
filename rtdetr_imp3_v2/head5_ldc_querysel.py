# -*- coding: utf-8 -*-
"""
Scheme 5 (`Head5_LDCQuerySel`):
Scale-Independent Salience Supervision, Location-Debiased IoU Calibration,
and Soft Local-Peak Competitive Query Selection (`LDC-QuerySel`).

Theoretical basis:
  - Salience DETR (CVPR 2024, arXiv:2403.16131): Scale-independent salience supervision & redundancy suppression
  - DQ-DETR (ECCV 2024, arXiv:2404.03507) & LN-DETR (ECCV 2024, arXiv:2407.17746):
    Location-debiased IoU calibration head for low-contrast small-object query selection
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import constant_, xavier_uniform_

from ultralytics.models.utils.loss import RTDETRDetectionLoss
from ultralytics.nn.modules.head import RTDETRDecoder

from .common import compute_pairwise_iou_xywh, fp32_autocast_disabled, split_gt_by_image


class LDCQuerySelDecoder(RTDETRDecoder):
    """
    `RTDETRDecoder` extended with a 257-parameter `enc_iou_head` (`Linear(hd, 1)`) and
    single-channel `3x3 MaxPool2d` soft local-peak competitive modulation on P3/P4 before `topk(300)`.
    """

    def __init__(
        self,
        nc=80,
        ch=(512, 1024, 2048),
        hd=256,
        nq=300,
        ndp=4,
        nh=8,
        ndl=6,
        d_ffn=1024,
        eval_idx=-1,
        dropout=0.0,
        act=nn.ReLU(),
        nd=100,
        label_noise_ratio=0.5,
        box_noise_scale=1.0,
        learnt_init_query=False,
        iou_blend_alpha=0.35,
        nonpeak_suppress=0.45,
    ):
        super().__init__(
            nc=nc,
            ch=ch,
            hd=hd,
            nq=nq,
            ndp=ndp,
            nh=nh,
            ndl=ndl,
            d_ffn=d_ffn,
            eval_idx=eval_idx,
            dropout=dropout,
            act=act,
            nd=nd,
            label_noise_ratio=label_noise_ratio,
            box_noise_scale=box_noise_scale,
            learnt_init_query=learnt_init_query,
        )
        self.iou_blend_alpha = float(iou_blend_alpha)
        self.nonpeak_suppress = float(nonpeak_suppress)
        self.enc_iou_head = nn.Linear(hd, 1)
        xavier_uniform_(self.enc_iou_head.weight)
        constant_(self.enc_iou_head.bias, 0.0)
        self._train_cache = None

    def _compute_competitive_score(
        self, enc_outputs_scores: torch.Tensor, enc_iou_logits: torch.Tensor, shapes: list, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute detached FP32 joint calibrated score `cls^(1-alpha) * iou^alpha` and gently attenuate
        non-peak halo tokens on P3 & P4 (`* 0.55`) without ever zeroing close formation UAVs.
        """
        bs = enc_outputs_scores.shape[0]
        alpha = self.iou_blend_alpha
        with torch.no_grad(), fp32_autocast_disabled(enc_outputs_scores):
            cls_prob = enc_outputs_scores.detach().float().sigmoid().max(dim=-1).values.clamp(1e-6, 1.0)
            iou_prob = enc_iou_logits.detach().float().sigmoid().clamp(1e-6, 1.0)
            joint = cls_prob.pow(1.0 - alpha) * iou_prob.pow(alpha)

            parts = joint.split([h * w for h, w in shapes], dim=1)
            mod_parts = []
            for lvl, (h_l, w_l) in enumerate(shapes):
                s_lvl = parts[lvl]
                if lvl < 2:  # P3 (80x80) and P4 (40x40) soft 3x3 peak competition
                    s_2d = s_lvl.view(bs, 1, h_l, w_l)
                    s_peak = F.max_pool2d(s_2d, kernel_size=3, stride=1, padding=1)
                    is_non_peak = (s_2d < (s_peak - 1e-6)).float()
                    s_lvl = (s_2d * (1.0 - self.nonpeak_suppress * is_non_peak)).view(bs, h_l * w_l)
                mod_parts.append(s_lvl)

            mod_score = torch.cat(mod_parts, dim=1)
            mod_score = mod_score.masked_fill(~valid_mask.squeeze(-1), -1.0)
        return mod_score

    def forward(self, x, batch=None):
        self._train_cache = None
        return super().forward(x, batch=batch)

    def _get_decoder_input(self, feats, shapes, dn_embed=None, dn_bbox=None):
        bs = len(feats)
        anchors, valid_mask = self._generate_anchors(shapes, dtype=feats.dtype, device=feats.device)
        features = self.enc_output(valid_mask * feats)

        enc_outputs_scores = self.enc_score_head(features)
        enc_iou_logits = self.enc_iou_head(features).squeeze(-1)  # [bs, sum(H*W)]

        sel_score = self._compute_competitive_score(enc_outputs_scores, enc_iou_logits, shapes, valid_mask)
        topk_ind = torch.topk(sel_score, self.num_queries, dim=1).indices.view(-1)
        batch_ind = torch.arange(end=bs, dtype=topk_ind.dtype, device=feats.device).unsqueeze(-1).repeat(
            1, self.num_queries
        ).view(-1)

        top_k_features = features[batch_ind, topk_ind].view(bs, self.num_queries, -1)
        top_k_anchors = anchors[:, topk_ind].view(bs, self.num_queries, -1)

        refer_bbox = self.enc_bbox_head(top_k_features) + top_k_anchors
        enc_bboxes = refer_bbox.sigmoid()
        enc_scores = enc_outputs_scores[batch_ind, topk_ind].view(bs, self.num_queries, -1)

        if self.training:
            top_k_iou_logits = enc_iou_logits[batch_ind, topk_ind].view(bs, self.num_queries)
            self._train_cache = {
                "enc_all_scores": enc_outputs_scores,
                "top_k_iou_logits": top_k_iou_logits,
                "enc_bboxes": enc_bboxes.detach(),
                "shapes": shapes,
                "valid_mask": valid_mask,
            }

        if dn_bbox is not None:
            refer_bbox = torch.cat([dn_bbox, refer_bbox], 1)

        embeddings = self.tgt_embed.weight.unsqueeze(0).repeat(bs, 1, 1) if self.learnt_init_query else top_k_features
        if self.training:
            refer_bbox = refer_bbox.detach()
            if not self.learnt_init_query:
                embeddings = embeddings.detach()
        if dn_embed is not None:
            embeddings = torch.cat([dn_embed, embeddings], 1)

        return embeddings, refer_bbox, enc_bboxes, enc_scores


class LDCQuerySelCriterion(RTDETRDetectionLoss):
    """
    Adds training-only:
      1. Scale-independent elliptical Gaussian salience loss (`loss_salience`) on all 8400 tokens.
      2. Location-debiased IoU calibration BCE loss (`loss_iou_cal`) on selected Top-300 queries.
    """

    def __init__(
        self,
        nc=80,
        salience_weight: float = 0.25,
        iou_cal_weight: float = 0.50,
        gaussian_rho: float = 0.5,
        min_sigma_cells: float = 1.2,
        **kwargs,
    ):
        super().__init__(nc=nc, **kwargs)
        self.salience_weight = float(salience_weight)
        self.iou_cal_weight = float(iou_cal_weight)
        self.gaussian_rho = float(gaussian_rho)
        self.min_sigma_cells = float(min_sigma_cells)

    @torch.no_grad()
    def _build_grid_coords(self, shapes: list, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xs, ys, sx_min, sy_min = [], [], [], []
        for h_l, w_l in shapes:
            gy = (torch.arange(h_l, device=device, dtype=torch.float32) + 0.5) / float(h_l)
            gx = (torch.arange(w_l, device=device, dtype=torch.float32) + 0.5) / float(w_l)
            yy, xx = torch.meshgrid(gy, gx, indexing="ij")
            xs.append(xx.reshape(-1))
            ys.append(yy.reshape(-1))
            sx_min.append(torch.full((h_l * w_l,), self.min_sigma_cells / float(w_l), device=device))
            sy_min.append(torch.full((h_l * w_l,), self.min_sigma_cells / float(h_l), device=device))
        return torch.cat(xs), torch.cat(ys), torch.cat(sx_min), torch.cat(sy_min)

    @torch.no_grad()
    def _build_salience_targets(
        self, gt_bboxes: torch.Tensor, gt_cls: torch.Tensor, gt_groups: list[int], shapes: list, device: torch.device
    ) -> torch.Tensor:
        gx, gy, min_sx, min_sy = self._build_grid_coords(shapes, device)
        bs = len(gt_groups)
        n_tok = gx.numel()
        targets = torch.zeros((bs, n_tok, self.nc), device=device, dtype=torch.float32)

        for b_idx, (gb, gc, _) in enumerate(split_gt_by_image(gt_bboxes, gt_cls, gt_groups)):
            if gb.shape[0] == 0:
                continue
            gb_f = gb.float()  # [M, 4] -> cx, cy, w, h
            dx = gx[:, None] - gb_f[None, :, 0]
            dy = gy[:, None] - gb_f[None, :, 1]
            sig_x = torch.maximum(self.gaussian_rho * gb_f[None, :, 2], min_sx[:, None])
            sig_y = torch.maximum(self.gaussian_rho * gb_f[None, :, 3], min_sy[:, None])
            gauss = torch.exp(-0.5 * ((dx / sig_x).pow(2) + (dy / sig_y).pow(2)))  # [N_tok, M]
            if self.nc == 1:
                targets[b_idx, :, 0] = gauss.max(dim=1).values
            else:
                for j in range(gb_f.shape[0]):
                    c_j = int(gc[j].item())
                    targets[b_idx, :, c_j] = torch.maximum(targets[b_idx, :, c_j], gauss[:, j])
        return targets

    def forward(self, preds, batch, dn_bboxes=None, dn_scores=None, dn_meta=None, train_cache=None):
        pred_bboxes, pred_scores = preds
        total_loss = super().forward(
            preds, batch, dn_bboxes=dn_bboxes, dn_scores=dn_scores, dn_meta=dn_meta
        )

        if train_cache is None or not self.training:
            return total_loss

        enc_all_scores = train_cache["enc_all_scores"]  # [bs, 8400, nc]
        top_k_iou_logits = train_cache["top_k_iou_logits"]  # [bs, 300]
        enc_bboxes = train_cache["enc_bboxes"]  # [bs, 300, 4]
        shapes = train_cache["shapes"]
        valid_mask = train_cache["valid_mask"].float()  # [1, 8400, 1]

        gt_cls, gt_bboxes, gt_groups = batch["cls"], batch["bboxes"], batch["gt_groups"]
        device = enc_all_scores.device

        with fp32_autocast_disabled(enc_all_scores):
            sal_targets = self._build_salience_targets(gt_bboxes, gt_cls, gt_groups, shapes, device)
            logits_f = enc_all_scores.float()
            prob_f = logits_f.sigmoid().detach()
            bce = F.binary_cross_entropy_with_logits(logits_f, sal_targets, reduction="none")
            # Asymmetric scale-independent focal weighting: positives get full 1.0 weight, negatives 0.25*p^2
            is_pos = (sal_targets > 0.25).float()
            mod_w = is_pos * (0.25 + 0.75 * sal_targets) + (1.0 - is_pos) * 0.25 * prob_f.pow(2.0)
            loss_sal = (bce * mod_w * valid_mask).sum() / sal_targets.sum().clamp(min=1.0)

            u_star = torch.zeros_like(top_k_iou_logits, dtype=torch.float32)
            for b_idx, (gb, _, _) in enumerate(split_gt_by_image(gt_bboxes, gt_cls, gt_groups)):
                if gb.shape[0] > 0:
                    iou_mat = compute_pairwise_iou_xywh(enc_bboxes[b_idx].float(), gb.float())
                    u_star[b_idx] = iou_mat.max(dim=1).values.clamp(0.0, 1.0)
            loss_iou_cal = F.binary_cross_entropy_with_logits(top_k_iou_logits.float(), u_star, reduction="mean")

        total_loss["loss_salience"] = loss_sal * self.salience_weight
        total_loss["loss_iou_cal"] = loss_iou_cal * self.iou_cal_weight
        return total_loss


__all__ = [
    "LDCQuerySelDecoder",
    "LDCQuerySelCriterion",
]
