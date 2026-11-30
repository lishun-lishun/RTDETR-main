#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ultralytics RT-DETR Integration Layer for Innovation 3 Candidates (`Imp3A` - `Imp3D`):
  - `Imp3A_ScaleAdaptiveCDN`: `patch_rtdetr_imp3a_scale_adaptive_cdn()` (0 extra params, 0.00 ms deploy)
  - `Imp3B_SaliencyQuerySel`: `SaliencyRTDETRDecoder` (+258 params < 0.001M, < 0.05 ms deploy)
  - `Imp3C_ScaleMatcherO2M` : `patch_rtdetr_imp3c_scale_matcher_o2m()` (0 extra params, 0.00 ms deploy)
  - `Imp3D_ScaleMPDIoU`     : `patch_rtdetr_imp3d_scale_mpdiou()` (0 extra params, 0.00 ms deploy)
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from .imp3_a_scale_adaptive_cdn import apply_scale_adaptive_cdn_box_noise
from .imp3_b_saliency_query_sel import LocalSaliencyBias
from .imp3_c_scale_matcher_o2m import compute_small_target_center_cost, AuxiliarySmallO2MLoss
from .imp3_d_scale_mpdiou import mpdiou_loss, compute_scale_aware_vfl_weights, ScaleAwareVFLLoss

try:
    from ultralytics.nn.modules.head import RTDETRDecoder
except Exception:
    RTDETRDecoder = nn.Module

__all__ = [
    "SaliencyRTDETRDecoder",
    "patch_rtdetr_imp3a_scale_adaptive_cdn",
    "patch_rtdetr_imp3c_scale_matcher_o2m",
    "patch_rtdetr_imp3d_scale_mpdiou",
]


# ===========================================================================
# Imp3B: Local Peak Saliency-Guided Query Selection (`SaliencyRTDETRDecoder`)
# ===========================================================================
class SaliencyRTDETRDecoder(RTDETRDecoder):
    """
    Drop-in subclass of Ultralytics `RTDETRDecoder` that applies `LocalSaliencyBias`
    (`MaxPool3x3 - AvgPool3x3` per encoder feature scale) to `enc_outputs_scores`
    before Top-K Query Selection. Adds only +258 params (0.00026M < 0.001M).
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
        self.saliency_bias = LocalSaliencyBias(hidden_dim=hd, kernel_size=3, init_alpha=0.1)

    def forward(self, x, batch=None):
        from ultralytics.models.utils.ops import get_cdn_group

        # Keep projected 2D multi-scale feature maps for LocalSaliencyBias
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(x)]
        feats = []
        shapes = []
        for feat in proj_feats:
            h, w = feat.shape[2:]
            feats.append(feat.flatten(2).permute(0, 2, 1))
            shapes.append([h, w])
        feats = torch.cat(feats, 1)

        dn_embed, dn_bbox, attn_mask, dn_meta = get_cdn_group(
            batch,
            self.nc,
            self.num_queries,
            self.denoising_class_embed.weight,
            self.num_denoising,
            self.label_noise_ratio,
            self.box_noise_scale,
            self.training,
        )

        embed, refer_bbox, enc_bboxes, enc_scores = self._get_decoder_input(
            feats, shapes, dn_embed, dn_bbox, proj_feats=proj_feats
        )

        dec_bboxes, dec_scores = self.decoder(
            embed,
            refer_bbox,
            feats,
            shapes,
            self.dec_bbox_head,
            self.dec_score_head,
            self.query_pos_head,
            attn_mask=attn_mask,
        )
        out = dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta
        if self.training:
            return out
        y = torch.cat((dec_bboxes.squeeze(0), dec_scores.squeeze(0).sigmoid()), -1)
        return y if self.export else (y, out)

    def _get_decoder_input(self, feats, shapes, dn_embed=None, dn_bbox=None, proj_feats=None):
        bs = len(feats)
        anchors, valid_mask = self._generate_anchors(shapes, dtype=feats.dtype, device=feats.device)
        features = self.enc_output(valid_mask * feats)  # (bs, sum(H*W), 256)

        enc_outputs_scores = self.enc_score_head(features)  # (bs, sum(H*W), nc)
        if proj_feats is not None:
            enc_outputs_scores = self.saliency_bias(enc_outputs_scores, proj_feats)

        topk_ind = torch.topk(enc_outputs_scores.max(-1).values, self.num_queries, dim=1).indices.view(-1)
        batch_ind = torch.arange(end=bs, dtype=topk_ind.dtype).unsqueeze(-1).repeat(1, self.num_queries).view(-1)

        top_k_features = features[batch_ind, topk_ind].view(bs, self.num_queries, -1)
        top_k_anchors = anchors[:, topk_ind].view(bs, self.num_queries, -1)

        refer_bbox = self.enc_bbox_head(top_k_features) + top_k_anchors
        enc_bboxes = refer_bbox.sigmoid()
        if dn_bbox is not None:
            refer_bbox = torch.cat([dn_bbox, refer_bbox], 1)
        enc_scores = enc_outputs_scores[batch_ind, topk_ind].view(bs, self.num_queries, -1)

        embeddings = self.tgt_embed.weight.unsqueeze(0).repeat(bs, 1, 1) if self.learnt_init_query else top_k_features
        if self.training:
            refer_bbox = refer_bbox.detach()
            if not self.learnt_init_query:
                embeddings = embeddings.detach()
        if dn_embed is not None:
            embeddings = torch.cat([dn_embed, embeddings], 1)

        return embeddings, refer_bbox, enc_bboxes, enc_scores


# ===========================================================================
# Imp3A: Scale-Adaptive Contrastive Denoising (Pure Training-Time Patch)
# ===========================================================================
def patch_rtdetr_imp3a_scale_adaptive_cdn(
    ref_area: float = 0.01,
    min_factor: float = 0.25,
    max_factor: float = 1.0,
    gamma: float = 0.25,
) -> None:
    """Patches `ultralytics.models.utils.ops.get_cdn_group` with Scale-Adaptive CDN box noise."""
    import ultralytics.models.utils.ops as ops_mod

    ops_mod._imp3a_cdn_cfg = (float(ref_area), float(min_factor), float(max_factor), float(gamma))

    def _get_cdn_group_scale_adaptive(
        batch,
        num_classes,
        num_queries,
        class_embed,
        num_dn=100,
        cls_noise_ratio=0.5,
        box_noise_scale=1.0,
        training=False,
    ):
        if (not training) or num_dn <= 0:
            return None, None, None, None
        gt_groups = batch["gt_groups"]
        total_num = sum(gt_groups)
        max_nums = max(gt_groups)
        if max_nums == 0:
            return None, None, None, None

        num_group = num_dn // max_nums
        num_group = 1 if num_group == 0 else num_group
        bs = len(gt_groups)
        gt_cls = batch["cls"]
        gt_bbox = batch["bboxes"]
        b_idx = batch["batch_idx"]

        dn_cls = gt_cls.repeat(2 * num_group)
        dn_bbox = gt_bbox.repeat(2 * num_group, 1)
        dn_b_idx = b_idx.repeat(2 * num_group).view(-1)

        neg_idx = torch.arange(total_num * num_group, dtype=torch.long, device=gt_bbox.device) + num_group * total_num

        if cls_noise_ratio > 0:
            mask = torch.rand(dn_cls.shape) < (cls_noise_ratio * 0.5)
            idx = torch.nonzero(mask).squeeze(-1)
            new_label = torch.randint_like(idx, 0, num_classes, dtype=dn_cls.dtype, device=dn_cls.device)
            dn_cls[idx] = new_label

        if box_noise_scale > 0:
            ra, min_f, max_f, gam = ops_mod._imp3a_cdn_cfg
            neg_mask = torch.zeros(dn_bbox.shape[0], dtype=torch.bool, device=dn_bbox.device)
            neg_mask[neg_idx] = True
            with torch.autocast(device_type=dn_bbox.device.type, enabled=False):
                perturbed = apply_scale_adaptive_cdn_box_noise(
                    dn_bbox.float().unsqueeze(0),
                    neg_mask.unsqueeze(0),
                    box_noise_scale=float(box_noise_scale),
                    ref_area=ra,
                    min_factor=min_f,
                    max_factor=max_f,
                    gamma=gam,
                ).squeeze(0)
                dn_bbox = torch.logit(perturbed.clamp(1e-6, 1.0 - 1e-6), eps=1e-6)

        num_dn_total = int(max_nums * 2 * num_group)
        dn_cls_embed = class_embed[dn_cls]
        padding_cls = torch.zeros(bs, num_dn_total, dn_cls_embed.shape[-1], device=gt_cls.device, dtype=dn_cls_embed.dtype)
        padding_bbox = torch.zeros(bs, num_dn_total, 4, device=gt_bbox.device, dtype=dn_bbox.dtype)

        map_indices = torch.cat([torch.tensor(range(num), dtype=torch.long) for num in gt_groups])
        pos_idx = torch.stack([map_indices + max_nums * i for i in range(num_group)], dim=0)

        map_indices = torch.cat([map_indices + max_nums * i for i in range(2 * num_group)])
        padding_cls[(dn_b_idx, map_indices)] = dn_cls_embed
        padding_bbox[(dn_b_idx, map_indices)] = dn_bbox

        tgt_size = num_dn_total + num_queries
        attn_mask = torch.zeros([tgt_size, tgt_size], dtype=torch.bool)
        attn_mask[num_dn_total:, :num_dn_total] = True
        for i in range(num_group):
            if i == 0:
                attn_mask[max_nums * 2 * i:max_nums * 2 * (i + 1), max_nums * 2 * (i + 1):num_dn_total] = True
            if i == num_group - 1:
                attn_mask[max_nums * 2 * i:max_nums * 2 * (i + 1), :max_nums * i * 2] = True
            else:
                attn_mask[max_nums * 2 * i:max_nums * 2 * (i + 1), max_nums * 2 * (i + 1):num_dn_total] = True
                attn_mask[max_nums * 2 * i:max_nums * 2 * (i + 1), :max_nums * 2 * i] = True
        dn_meta = {
            "dn_pos_idx": [p.reshape(-1) for p in pos_idx.cpu().split(list(gt_groups), dim=1)],
            "dn_num_group": num_group,
            "dn_num_split": [num_dn_total, num_queries],
        }
        return (
            padding_cls.to(class_embed.device),
            padding_bbox.to(class_embed.device),
            attn_mask.to(class_embed.device),
            dn_meta,
        )

    ops_mod.get_cdn_group = _get_cdn_group_scale_adaptive
    print(
        f"[Imp3A] Patched get_cdn_group with ScaleAdaptiveCDN "
        f"(ref_area={ref_area}, min_factor={min_factor}, max_factor={max_factor}, gamma={gamma}) [0 extra params, 0.00 ms deploy]"
    )


# ===========================================================================
# Imp3C: Scale-Adaptive Hungarian Matcher + Auxiliary Small O2M Loss
# ===========================================================================
def patch_rtdetr_imp3c_scale_matcher_o2m(
    small_area_thresh: float = 0.01,
    center_cost_weight: float = 1.0,
    top_k: int = 2,
    loss_weight: float = 0.25,
) -> None:
    """Patches `HungarianMatcher.forward` (small-target center cost) and `DETRLoss.forward` (final-layer O2M)."""
    from scipy.optimize import linear_sum_assignment
    from ultralytics.models.utils.loss import DETRLoss
    from ultralytics.models.utils.ops import HungarianMatcher
    from ultralytics.utils.metrics import bbox_iou

    HungarianMatcher._imp3c_cfg = (float(small_area_thresh), float(center_cost_weight))
    DETRLoss._imp3c_o2m = AuxiliarySmallO2MLoss(
        top_k=int(top_k),
        small_area_thresh=float(small_area_thresh),
        loss_weight=float(loss_weight),
    )

    def _matcher_forward_imp3c(self, pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups, masks=None, gt_mask=None):
        bs, nq, nc = pred_scores.shape
        if sum(gt_groups) == 0:
            self._last_cost_matrices = None
            return [(torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long)) for _ in range(bs)]

        area_th, center_w = HungarianMatcher._imp3c_cfg
        with torch.autocast(device_type=pred_bboxes.device.type, enabled=False):
            p_scores = pred_scores.detach().float().view(-1, nc)
            p_scores = F.sigmoid(p_scores) if self.use_fl else F.softmax(p_scores, dim=-1)
            p_bboxes = pred_bboxes.detach().float().view(-1, 4)
            g_bboxes = gt_bboxes.float()

            p_scores = p_scores[:, gt_cls]
            if self.use_fl:
                neg_cost_class = (1 - self.alpha) * (p_scores ** self.gamma) * (-(1 - p_scores + 1e-8).log())
                pos_cost_class = self.alpha * ((1 - p_scores) ** self.gamma) * (-(p_scores + 1e-8).log())
                cost_class = pos_cost_class - neg_cost_class
            else:
                cost_class = -p_scores

            cost_bbox = (p_bboxes.unsqueeze(1) - g_bboxes.unsqueeze(0)).abs().sum(-1)
            cost_giou = 1.0 - bbox_iou(p_bboxes.unsqueeze(1), g_bboxes.unsqueeze(0), xywh=True, GIoU=True).squeeze(-1)
            cost_center = compute_small_target_center_cost(
                p_bboxes, g_bboxes, small_area_thresh=area_th, center_cost_weight=center_w
            )

            C = (
                self.cost_gain["class"] * cost_class
                + self.cost_gain["bbox"] * cost_bbox
                + self.cost_gain["giou"] * cost_giou
                + cost_center
            )
            C[C.isnan() | C.isinf()] = 0.0
            C = C.view(bs, nq, -1)

        C_splits = C.split(gt_groups, -1)
        self._last_cost_matrices = [c[i].detach() for i, c in enumerate(C_splits)]
        C_cpu = C.cpu()
        indices = [linear_sum_assignment(c[i]) for i, c in enumerate(C_cpu.split(gt_groups, -1))]
        gt_groups_t = torch.as_tensor([0, *gt_groups[:-1]]).cumsum_(0)
        return [
            (torch.tensor(i, dtype=torch.long), torch.tensor(j, dtype=torch.long) + gt_groups_t[k])
            for k, (i, j) in enumerate(indices)
        ]

    if not hasattr(DETRLoss, "_orig_forward_imp3c"):
        DETRLoss._orig_forward_imp3c = DETRLoss.forward

    def _detr_forward_imp3c(self, pred_bboxes, pred_scores, batch, postfix="", **kwargs):
        self.device = pred_bboxes.device
        match_indices = kwargs.get("match_indices", None)
        gt_cls, gt_bboxes, gt_groups = batch["cls"], batch["bboxes"], batch["gt_groups"]

        total_loss = self._get_loss(
            pred_bboxes[-1],
            pred_scores[-1],
            gt_bboxes,
            gt_cls,
            gt_groups,
            postfix=postfix,
            match_indices=match_indices,
        )

        # Final decoder layer auxiliary O2M supervision for small targets (training queries only)
        if postfix == "" and match_indices is None and sum(gt_groups) > 0:
            cost_mats = getattr(self.matcher, "_last_cost_matrices", None)
            if cost_mats is not None and len(cost_mats) == len(gt_groups):
                gt_bboxes_list = gt_bboxes.split(gt_groups, dim=0)
                gt_cls_list = gt_cls.split(gt_groups, dim=0)
                targets = [{"labels": c, "boxes": b.float()} for c, b in zip(gt_cls_list, gt_bboxes_list)]
                with torch.autocast(device_type=pred_bboxes.device.type, enabled=False):
                    loss_o2m = DETRLoss._imp3c_o2m(
                        pred_scores[-1].float(),
                        pred_bboxes[-1].float(),
                        targets,
                        [cm.to(pred_bboxes.device) for cm in cost_mats],
                    )
                total_loss["loss_o2m"] = loss_o2m

        if self.aux_loss:
            total_loss.update(
                self._get_loss_aux(pred_bboxes[:-1], pred_scores[:-1], gt_bboxes, gt_cls, gt_groups, match_indices, postfix)
            )
        return total_loss

    HungarianMatcher.forward = _matcher_forward_imp3c
    DETRLoss.forward = _detr_forward_imp3c
    print(
        f"[Imp3C] Patched HungarianMatcher + DETRLoss with ScaleMatcherO2M "
        f"(area_thresh={small_area_thresh}, center_w={center_cost_weight}, top_k={top_k}, o2m_w={loss_weight}) "
        f"[0 extra params, 0.00 ms deploy]"
    )


# ===========================================================================
# Imp3D: MPDIoU Regression Loss + Scale-Aware Varifocal Loss (ScaleMPDIoU)
# ===========================================================================
def patch_rtdetr_imp3d_scale_mpdiou(
    boost_alpha: float = 0.5,
    ref_area: float = 0.01,
) -> None:
    """Patches `DETRLoss` to use `mpdiou_loss` + `ScaleAwareVFLLoss` (pure training-time)."""
    from ultralytics.models.utils.loss import DETRLoss
    from ultralytics.utils.metrics import bbox_iou

    DETRLoss._imp3d_cfg = (float(boost_alpha), float(ref_area))
    DETRLoss._imp3d_vfl = ScaleAwareVFLLoss(
        alpha=0.75, gamma=2.0, boost_alpha=float(boost_alpha), ref_area=float(ref_area)
    )

    def _get_loss_bbox_imp3d(self, pred_bboxes, gt_bboxes, postfix=""):
        name_bbox = f"loss_bbox{postfix}"
        name_giou = f"loss_giou{postfix}"
        loss = {}
        if len(gt_bboxes) == 0:
            loss[name_bbox] = torch.tensor(0.0, device=self.device)
            loss[name_giou] = torch.tensor(0.0, device=self.device)
            return loss
        with torch.autocast(device_type=pred_bboxes.device.type, enabled=False):
            p_f = pred_bboxes.float()
            g_f = gt_bboxes.float()
            loss[name_bbox] = self.loss_gain["bbox"] * F.l1_loss(p_f, g_f, reduction="sum") / len(g_f)
            l_mpd = mpdiou_loss(p_f, g_f, boxes_in_cxcywh=True)
            loss[name_giou] = self.loss_gain["giou"] * l_mpd.sum() / len(g_f)
        return {k: v.squeeze() for k, v in loss.items()}

    def _get_loss_imp3d(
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
        pred_bboxes_m, gt_bboxes_m = pred_bboxes[idx], gt_bboxes[gt_idx]

        bs, nq = pred_scores.shape[:2]
        targets = torch.full((bs, nq), self.nc, device=pred_scores.device, dtype=gt_cls.dtype)
        targets[idx] = gt_cls[gt_idx]

        gt_scores = torch.zeros([bs, nq], device=pred_scores.device, dtype=torch.float32)
        pos_scale_weights = torch.ones([bs, nq, 1], device=pred_scores.device, dtype=torch.float32)
        if len(gt_bboxes_m):
            with torch.autocast(device_type=pred_scores.device.type, enabled=False):
                gt_scores[idx] = bbox_iou(pred_bboxes_m.detach().float(), gt_bboxes_m.float(), xywh=True).squeeze(-1)
                boost_a, ref_a = DETRLoss._imp3d_cfg
                pos_scale_weights[idx[0], idx[1], 0] = compute_scale_aware_vfl_weights(
                    gt_bboxes_m.float(), boost_alpha=boost_a, ref_area=ref_a
                )

        # Compute Scale-Aware VFL classification loss (exact Ultralytics VFL normalization: sum / max(num_gts, 1))
        name_class = f"loss_class{postfix}"
        one_hot = torch.zeros((bs, nq, self.nc + 1), dtype=torch.int64, device=targets.device)
        one_hot.scatter_(2, targets.unsqueeze(-1), 1)
        one_hot = one_hot[..., :-1]
        gt_scores_3d = gt_scores.view(bs, nq, 1) * one_hot
        num_gts = len(gt_bboxes_m)

        with torch.autocast(device_type=pred_scores.device.type, enabled=False):
            if num_gts and self.vfl:
                loss_cls = DETRLoss._imp3d_vfl(
                    pred_scores.float(),
                    gt_scores_3d.float(),
                    one_hot.float(),
                    pos_scale_weights=pos_scale_weights,
                ) / max(num_gts, 1)
            elif self.fl:
                loss_cls = self.fl(pred_scores.float(), one_hot.float()) / (max(num_gts, 1) / nq)
            else:
                loss_cls = nn.BCEWithLogitsLoss(reduction="none")(pred_scores.float(), gt_scores_3d.float()).mean(1).sum()

        loss = {name_class: loss_cls.squeeze() * self.loss_gain["class"]}
        loss.update(self._get_loss_bbox(pred_bboxes_m, gt_bboxes_m, postfix))
        return loss

    DETRLoss._get_loss_bbox = _get_loss_bbox_imp3d
    DETRLoss._get_loss = _get_loss_imp3d
    print(
        f"[Imp3D] Patched DETRLoss with ScaleMPDIoU "
        f"(mpdiou_loss + ScaleAwareVFL boost_alpha={boost_alpha}, ref_area={ref_area}) "
        f"[0 extra params, 0.00 ms deploy]"
    )
