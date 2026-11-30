# -*- coding: utf-8 -*-
"""
Scheme 4 (`Head4_IMRDenseSup`):
Training-Only Instructive Multi-Route One-to-Many Collaborative Supervision &
Self-Attention Perturbation (`IMR-DenseSup`).

Theoretical basis:
  - Mr. DETR (CVPR 2025, arXiv:2412.10028): Decoupled FFN/Head auxiliary O2M route sharing Cross-Attention
  - RT-DETRv3 (WACV 2025, arXiv:2409.08475): Self-Attention Perturbation & Dense Positive Supervision

Deployment Guarantee:
  During `eval()` / `export`, the O2M route never executes; calling `switch_to_deploy()` (via `model.fuse()`)
  completely strips all O2M parameters, guaranteeing exact baseline Params, GFLOPs, and 0.00 ms latency overhead.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.init import constant_, normal_, xavier_uniform_

from ultralytics.models.utils.loss import RTDETRDetectionLoss
from ultralytics.nn.modules.head import RTDETRDecoder
from ultralytics.nn.modules.transformer import MLP
from ultralytics.nn.modules.utils import bias_init_with_prob, inverse_sigmoid
from ultralytics.utils.metrics import bbox_iou

from .common import compute_nwd_xywh, compute_pairwise_iou_xywh, fp32_autocast_disabled, split_gt_by_image


class IMRDenseSupDecoder(RTDETRDecoder):
    """
    `RTDETRDecoder` extended with a training-only instructive O2M route that shares
    `self_attn` and `cross_attn` (`MSDeformAttn`) while isolating `o2m_ffns`, `o2m_score_head`,
    and `o2m_bbox_head` so O2O deduplication remains uncontaminated.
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
        enc_grad_scale=0.15,
        local_mask_radius=24.0 / 640.0,
        rand_mask_prob=0.35,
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
        self.enc_grad_scale = float(enc_grad_scale)
        self.local_mask_radius = float(local_mask_radius)
        self.rand_mask_prob = float(rand_mask_prob)

        self.o2m_inst_embed = nn.Parameter(torch.zeros(1, 1, hd))
        normal_(self.o2m_inst_embed, std=0.02)

        self.o2m_ffns = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hd, hd * 2),
                    nn.ReLU(inplace=True),
                    nn.Linear(hd * 2, hd),
                )
                for _ in range(ndl)
            ]
        )
        self.o2m_norms = nn.ModuleList([nn.LayerNorm(hd) for _ in range(ndl)])
        self.o2m_score_head = nn.ModuleList([nn.Linear(hd, nc) for _ in range(ndl)])
        self.o2m_bbox_head = nn.ModuleList([MLP(hd, hd, 4, num_layers=3) for _ in range(ndl)])
        self._init_o2m_heads()

        self._deployed = False
        self._train_cache = None

    def _init_o2m_heads(self):
        bias_cls = bias_init_with_prob(0.01) / 80 * self.nc
        for ffn in self.o2m_ffns:
            xavier_uniform_(ffn[0].weight)
            constant_(ffn[0].bias, 0.0)
            xavier_uniform_(ffn[2].weight)
            constant_(ffn[2].bias, 0.0)
        for cls_, reg_ in zip(self.o2m_score_head, self.o2m_bbox_head):
            constant_(cls_.bias, bias_cls)
            for layer in reg_.layers[:-1]:
                xavier_uniform_(layer.weight)
                constant_(layer.bias, 0.0)
            constant_(reg_.layers[-1].weight, 0.0)
            constant_(reg_.layers[-1].bias, 0.0)

    def switch_to_deploy(self):
        """Strip all training-only O2M weights cleanly and idempotently for zero-overhead inference."""
        if getattr(self, "_deployed", False):
            return
        self._deployed = True
        self._train_cache = None
        for attr in ("o2m_inst_embed", "o2m_ffns", "o2m_norms", "o2m_score_head", "o2m_bbox_head"):
            if hasattr(self, attr):
                delattr(self, attr)

    def _build_o2m_attn_mask(self, enc_bboxes: torch.Tensor) -> torch.Tensor:
        """
        Build `[bs * nhead, nq, nq]` boolean mask (True = masked out) suppressing competition among
        spatially close candidate queries (`dist < 24 px`) plus random edge perturbation, while strictly
        keeping the diagonal `False` so `MultiheadAttention` softmax never receives all-masked rows.
        """
        bs, nq, _ = enc_bboxes.shape
        device = enc_bboxes.device
        with torch.no_grad():
            centers = enc_bboxes[..., :2].float()
            dist = torch.cdist(centers, centers, p=2)  # [bs, nq, nq]
            local_mask = dist < self.local_mask_radius
            rand_mask = torch.rand((bs, nq, nq), device=device) < self.rand_mask_prob
            mask = local_mask | rand_mask
            eye = torch.eye(nq, dtype=torch.bool, device=device).unsqueeze(0)
            mask = mask.masked_fill(eye, False)
            mask = mask.unsqueeze(1).repeat(1, self.nhead, 1, 1).reshape(bs * self.nhead, nq, nq)
        return mask

    def _forward_o2m_route(
        self,
        feats: torch.Tensor,
        shapes: list,
        top_k_features: torch.Tensor,
        enc_bboxes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.enc_grad_scale
        o2m_feat = top_k_features.detach() * (1.0 - s) + top_k_features * s + self.o2m_inst_embed
        o2m_ref = enc_bboxes.detach()
        attn_mask = self._build_o2m_attn_mask(o2m_ref)

        o2m_bboxes = []
        o2m_scores = []
        for i, layer in enumerate(self.decoder.layers):
            pos = self.query_pos_head(o2m_ref)
            q = k = layer.with_pos_embed(o2m_feat, pos)
            sa_tgt = layer.self_attn(
                q.transpose(0, 1), k.transpose(0, 1), o2m_feat.transpose(0, 1), attn_mask=attn_mask
            )[0].transpose(0, 1)
            o2m_feat = layer.norm1(o2m_feat + layer.dropout1(sa_tgt))

            ca_tgt = layer.cross_attn(layer.with_pos_embed(o2m_feat, pos), o2m_ref.unsqueeze(2), feats, shapes)
            o2m_feat = layer.norm2(o2m_feat + layer.dropout2(ca_tgt))

            ffn_tgt = self.o2m_ffns[i](o2m_feat)
            o2m_feat = self.o2m_norms[i](o2m_feat + ffn_tgt)

            delta_box = self.o2m_bbox_head[i](o2m_feat)
            refined = torch.sigmoid(delta_box + inverse_sigmoid(o2m_ref))
            o2m_bboxes.append(refined)
            o2m_scores.append(self.o2m_score_head[i](o2m_feat))
            o2m_ref = refined.detach()

        return torch.stack(o2m_bboxes), torch.stack(o2m_scores)

    def forward(self, x, batch=None):
        from ultralytics.models.utils.ops import get_cdn_group

        self._train_cache = None
        feats, shapes = self._get_encoder_input(x)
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

        # Inline `_get_decoder_input` preserving `top_k_features` for O2M route without touching O2O detach
        bs = len(feats)
        anchors, valid_mask = self._generate_anchors(shapes, dtype=feats.dtype, device=feats.device)
        features = self.enc_output(valid_mask * feats)
        enc_outputs_scores = self.enc_score_head(features)

        topk_ind = torch.topk(enc_outputs_scores.max(-1).values, self.num_queries, dim=1).indices.view(-1)
        batch_ind = torch.arange(end=bs, dtype=topk_ind.dtype, device=feats.device).unsqueeze(-1).repeat(
            1, self.num_queries
        ).view(-1)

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

        dec_bboxes, dec_scores = self.decoder(
            embeddings,
            refer_bbox,
            feats,
            shapes,
            self.dec_bbox_head,
            self.dec_score_head,
            self.query_pos_head,
            attn_mask=attn_mask,
        )

        if self.training and not getattr(self, "_deployed", False) and hasattr(self, "o2m_ffns"):
            o2m_bboxes, o2m_scores = self._forward_o2m_route(feats, shapes, top_k_features, enc_bboxes)
            self._train_cache = {"o2m_bboxes": o2m_bboxes, "o2m_scores": o2m_scores}

        out = (dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta)
        if self.training:
            return out
        y = torch.cat((dec_bboxes.squeeze(0), dec_scores.squeeze(0).sigmoid()), -1)
        return y if self.export else (y, out)


class IMRDenseSupCriterion(RTDETRDetectionLoss):
    """Adds scale-adaptive Top-K(s) dense positive supervision for the training-only O2M route."""

    def __init__(
        self,
        nc=80,
        o2m_loss_weight: float = 0.5,
        small_area_thresh: float = (16.0 / 640.0) ** 2,
        mid_area_thresh: float = (32.0 / 640.0) ** 2,
        nwd_const: float = 0.025,
        **kwargs,
    ):
        super().__init__(nc=nc, **kwargs)
        self.o2m_loss_weight = float(o2m_loss_weight)
        self.small_area_thresh = float(small_area_thresh)
        self.mid_area_thresh = float(mid_area_thresh)
        self.nwd_const = float(nwd_const)

    @torch.no_grad()
    def _assign_o2m(
        self,
        pred_bboxes: torch.Tensor,
        pred_scores: torch.Tensor,
        gt_bboxes: torch.Tensor,
        gt_cls: torch.Tensor,
        gt_groups: list[int],
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        bs, nq, _ = pred_scores.shape
        device = pred_bboxes.device
        if sum(gt_groups) == 0:
            empty = torch.zeros(0, dtype=torch.long, device=device)
            return [(empty, empty) for _ in range(bs)]

        assigns = []
        prob_all = pred_scores.detach().float().sigmoid()
        for b_idx, (gb, gc, offset) in enumerate(split_gt_by_image(gt_bboxes, gt_cls, gt_groups)):
            num_gt = gb.shape[0]
            if num_gt == 0:
                empty = torch.zeros(0, dtype=torch.long, device=device)
                assigns.append((empty, empty))
                continue

            pb = pred_bboxes[b_idx].float()
            gb_f = gb.float()
            ps = prob_all[b_idx][:, gc].clamp(min=1e-4)  # [nq, M]
            iou = compute_pairwise_iou_xywh(pb, gb_f)
            nwd = compute_nwd_xywh(pb.unsqueeze(1), gb_f.unsqueeze(0), const=self.nwd_const)
            geo = (iou + 0.1 * nwd).clamp(min=1e-4)

            c_dist_sq = ((pb[:, None, :2] - gb_f[None, :, :2]) ** 2).sum(-1)
            sigma_sq = (torch.maximum(gb_f[:, 2], gb_f[:, 3]).clamp(min=0.025) ** 2).unsqueeze(0)
            gauss = torch.exp(-c_dist_sq / (2.0 * sigma_sq))

            quality = ps.pow(0.3) * geo.pow(0.7) * gauss  # [nq, M]

            areas = gb_f[:, 2] * gb_f[:, 3]
            k_vec = torch.where(
                areas < self.small_area_thresh,
                6,
                torch.where(areas < self.mid_area_thresh, 4, 3),
            )
            max_k = min(6, nq)
            _, top_idx = torch.topk(quality, max_k, dim=0)
            rank_mask = torch.arange(max_k, device=device).unsqueeze(1) < k_vec.unsqueeze(0)
            q_mask = torch.zeros((nq, num_gt), dtype=torch.bool, device=device)
            q_mask.scatter_(0, top_idx, rank_mask)

            # Resolve multi-GT conflict cleanly: each positive query keeps its highest-quality GT
            masked_q = torch.where(q_mask, quality, torch.full_like(quality, -1.0))
            best_val, best_gt = masked_q.max(dim=1)
            pos_q = torch.nonzero(best_val >= 0.0, as_tuple=False).squeeze(-1)
            pos_gt = best_gt[pos_q] + offset
            assigns.append((pos_q.cpu(), pos_gt.cpu()))
        return assigns

    def forward(self, preds, batch, dn_bboxes=None, dn_scores=None, dn_meta=None, train_cache=None):
        pred_bboxes, pred_scores = preds
        total_loss = super().forward(
            preds, batch, dn_bboxes=dn_bboxes, dn_scores=dn_scores, dn_meta=dn_meta
        )

        if train_cache is None or not self.training:
            return total_loss

        o2m_bboxes = train_cache["o2m_bboxes"]  # [L, bs, 300, 4]
        o2m_scores = train_cache["o2m_scores"]  # [L, bs, 300, nc]
        gt_cls, gt_bboxes, gt_groups = batch["cls"], batch["bboxes"], batch["gt_groups"]

        num_layers = o2m_bboxes.shape[0]
        layer_weights = [0.25, 0.25, 0.50] if num_layers == 3 else [1.0 / max(num_layers, 1)] * num_layers

        loss_o2m_cls = torch.zeros((), device=o2m_bboxes.device, dtype=torch.float32)
        loss_o2m_box = torch.zeros((), device=o2m_bboxes.device, dtype=torch.float32)

        for l_idx in range(num_layers):
            pb_l = o2m_bboxes[l_idx]
            ps_l = o2m_scores[l_idx]
            assigns = self._assign_o2m(pb_l, ps_l, gt_bboxes, gt_cls, gt_groups)
            idx, gt_idx = self._get_index(assigns)
            bs, nq = ps_l.shape[:2]
            targets = torch.full((bs, nq), self.nc, device=ps_l.device, dtype=gt_cls.dtype)
            gt_scores = torch.zeros((bs, nq), device=ps_l.device, dtype=torch.float32)

            if len(gt_idx) > 0:
                targets[idx] = gt_cls[gt_idx]
                pos_pb = pb_l[idx]
                pos_gt = gt_bboxes[gt_idx]
                with fp32_autocast_disabled(pos_pb):
                    gt_scores[idx] = bbox_iou(pos_pb.detach().float(), pos_gt.float(), xywh=True).squeeze(-1).clamp(
                        0.0, 1.0
                    )
                cls_dict = self._get_loss_class(ps_l, targets, gt_scores, len(gt_idx), postfix="_o2m")
                box_dict = self._get_loss_bbox(pos_pb, pos_gt, postfix="_o2m")
                l_cls = cls_dict["loss_class_o2m"]
                l_box = box_dict["loss_bbox_o2m"] + box_dict["loss_giou_o2m"]
            else:
                cls_dict = self._get_loss_class(ps_l, targets, gt_scores, 0, postfix="_o2m")
                l_cls = cls_dict["loss_class_o2m"]
                l_box = 0.0 * pb_l.sum()

            w_l = layer_weights[l_idx]
            loss_o2m_cls = loss_o2m_cls + w_l * l_cls.float()
            loss_o2m_box = loss_o2m_box + w_l * l_box.float()

        total_loss["loss_o2m_cls"] = loss_o2m_cls * self.o2m_loss_weight
        total_loss["loss_o2m_box"] = loss_o2m_box * self.o2m_loss_weight
        return total_loss


__all__ = [
    "IMRDenseSupDecoder",
    "IMRDenseSupCriterion",
]
