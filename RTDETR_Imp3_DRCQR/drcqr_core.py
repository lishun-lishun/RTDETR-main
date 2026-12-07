# -*- coding: utf-8 -*-
"""
Core Mathematical Modules for `DR-CQR` (Innovation 3):
  - M1 (`DR-JBL`): IoU-Regime Dynamic Auxiliary Box `r(u) = 1.20 - 0.48*u` + Capture-Only
    `(1-u)^2`-Gated Micro-NWD + Half-Pixel Smooth Huber + Sigmoid-Jacobian-Balanced Log-WH.
  - M2 (`LF-TCM`): Coupled Geometric Hungarian Matcher + Look-Forward `dec1 <-> dec2`
    Trajectory Hysteresis Lock + Sum-Preserving Progressive Layer Weights + Scale-Balanced VFL.
  - M3 (`CA-CQR`): Valid-Mask-Safe Single-Center Encoder Blind-Spot Rescue (with 1.5-cell neutral
    ignore ring, zero halo FPs) + Self-Attention-Free Cross-Attention Auxiliary O2M (`fuse()`-stripped).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.nn.init import constant_, normal_, xavier_uniform_

from ultralytics.models.utils.loss import RTDETRDetectionLoss
from ultralytics.models.utils.ops import HungarianMatcher
from ultralytics.nn.modules.transformer import MLP
from ultralytics.nn.modules.utils import bias_init_with_prob, inverse_sigmoid


@dataclass
class DRCQRConfig:
    m1_box: bool = True
    m2_match: bool = True
    m3_rescue: bool = True
    # M1 parameters
    r_max: float = 1.20
    r_min: float = 0.72
    nwd_c: float = 0.03
    nwd_max_w: float = 0.12
    nwd_area_tau: float = (16.0 / 640.0) ** 2
    huber_beta_px: float = 0.5 / 640.0
    log_wh_weight: float = 0.35
    log_wh_beta: float = 0.05
    # M2 parameters
    hysteresis_bonus: float = 0.35
    center_cost_w: float = 0.35
    center_area_tau: float = (24.0 / 640.0) ** 2
    vfl_small_boost: float = 0.35
    vfl_area_tau: float = (24.0 / 640.0) ** 2
    # M3 parameters
    enc_rescue_weight: float = 0.15
    o2m_weight: float = 0.20
    o2m_grad_bridge: float = 0.20
    o2m_k_small: int = 4
    o2m_k_large: int = 3
    o2m_small_thresh: float = (24.0 / 640.0) ** 2

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "DRCQRConfig":
        if not d:
            return cls()
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def _fp32_guard(tensor: torch.Tensor):
    dev_type = "cuda" if tensor.is_cuda else "cpu"
    return torch.amp.autocast(dev_type, enabled=False)


def aligned_iou_and_enclose_xywh(
    p_xywh: torch.Tensor, g_xywh: torch.Tensor, eps: float = 1e-12
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact FP32 elementwise `(iou, enclose_penalty)` for normalized `[cx, cy, w, h]`."""
    px, py, pw, ph = p_xywh.unbind(-1)
    gx, gy, gw, gh = g_xywh.unbind(-1)
    pw, ph = pw.clamp(min=1e-7), ph.clamp(min=1e-7)
    gw, gh = gw.clamp(min=1e-7), gh.clamp(min=1e-7)

    p_x1, p_x2 = px - 0.5 * pw, px + 0.5 * pw
    p_y1, p_y2 = py - 0.5 * ph, py + 0.5 * ph
    g_x1, g_x2 = gx - 0.5 * gw, gx + 0.5 * gw
    g_y1, g_y2 = gy - 0.5 * gh, gy + 0.5 * gh

    inter_w = (torch.minimum(p_x2, g_x2) - torch.maximum(p_x1, g_x1)).clamp(min=0.0)
    inter_h = (torch.minimum(p_y2, g_y2) - torch.maximum(p_y1, g_y1)).clamp(min=0.0)
    inter = inter_w * inter_h
    union = (pw * ph + gw * gh - inter).clamp(min=eps)
    iou = inter / union

    cw = (torch.maximum(p_x2, g_x2) - torch.minimum(p_x1, g_x1)).clamp(min=1e-7)
    ch = (torch.maximum(p_y2, g_y2) - torch.minimum(p_y1, g_y1)).clamp(min=1e-7)
    c_area = (cw * ch).clamp(min=eps)
    enclose_pen = (c_area - union).clamp(min=0.0) / c_area
    return iou, enclose_pen


def pairwise_iou_and_enclose_xywh(
    p_xywh: torch.Tensor, g_xywh: torch.Tensor, eps: float = 1e-12
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pairwise `[N, M]` exact FP32 `(iou, enclose_penalty)` for normalized `[cx, cy, w, h]`."""
    p = p_xywh.unsqueeze(1)  # [N, 1, 4]
    g = g_xywh.unsqueeze(0)  # [1, M, 4]
    return aligned_iou_and_enclose_xywh(p, g, eps=eps)


def drcqr_box_loss(
    pred_xywh: torch.Tensor,
    gt_xywh: torch.Tensor,
    cfg: DRCQRConfig,
    bbox_gain: float = 5.0,
    giou_gain: float = 2.0,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    M1 (`DR-JBL`) Regression Loss:
      Returns `(scalar_loss_bbox, scalar_loss_giou, mean_dynamic_r)` normalized by `len(gt_xywh)`.
    """
    n = int(gt_xywh.shape[0])
    if n == 0:
        z = pred_xywh.sum() * 0.0
        return z, z, 1.0

    with _fp32_guard(pred_xywh):
        p = pred_xywh.float()
        g = gt_xywh.float()
        px, py, pw, ph = p.unbind(-1)
        gx, gy, gw, gh = g.unbind(-1)
        pw_c, ph_c = pw.clamp(min=1e-7), ph.clamp(min=1e-7)
        gw_c, gh_c = gw.clamp(min=1e-7), gh.clamp(min=1e-7)

        raw_iou, enclose_pen = aligned_iou_and_enclose_xywh(p, g, eps=eps)
        u = raw_iou.detach().clamp(0.0, 1.0)

        # 1. Dynamic-Regime Auxiliary Overlap: r(u) = 1.20 -> 0.72 (strictly detached u!)
        r = float(cfg.r_max) - (float(cfg.r_max) - float(cfg.r_min)) * u
        pb_x1, pb_x2 = px - 0.5 * r * pw_c, px + 0.5 * r * pw_c
        pb_y1, pb_y2 = py - 0.5 * r * ph_c, py + 0.5 * r * ph_c
        gb_x1, gb_x2 = gx - 0.5 * r * gw_c, gx + 0.5 * r * gw_c
        gb_y1, gb_y2 = gy - 0.5 * r * gh_c, gy + 0.5 * r * gh_c

        in_w = (torch.minimum(pb_x2, gb_x2) - torch.maximum(pb_x1, gb_x1)).clamp(min=0.0)
        in_h = (torch.minimum(pb_y2, gb_y2) - torch.maximum(pb_y1, gb_y1)).clamp(min=0.0)
        in_inter = in_w * in_h
        in_union = ((pw_c * ph_c + gw_c * gh_c) * (r * r) - in_inter).clamp(min=eps)
        inner_iou = (in_inter / in_union).clamp(0.0, 1.0)
        loss_dyn_giou = 1.0 - (inner_iou - enclose_pen)

        # 2. Capture-Only (1 - u)^2 Double-Gated Micro-NWD (vanishes at high IoU & on medium/large objects)
        w2_sq = (px - gx).pow(2) + (py - gy).pow(2) + 0.25 * ((pw_c - gw_c).pow(2) + (ph_c - gh_c).pow(2))
        loss_nwd = 1.0 - torch.exp(-torch.sqrt(w2_sq + eps) / max(float(cfg.nwd_c), 1e-4))
        gt_area = (gw_c * gh_c).detach()
        w_nwd = (
            float(cfg.nwd_max_w)
            * (1.0 - u).pow(2)
            * torch.exp(-gt_area / max(float(cfg.nwd_area_tau), 1e-6))
        )
        loss_geom = (1.0 - w_nwd) * loss_dyn_giou + w_nwd * loss_nwd
        out_giou = float(giou_gain) * (loss_geom.sum() / float(n))

        # 3. Half-Pixel Smooth Huber (eliminates <0.5px AdamW L1 bang-bang chattering)
        beta_px = max(float(cfg.huber_beta_px), 1e-6)
        loss_huber = F.smooth_l1_loss(p, g, reduction="sum", beta=beta_px) / float(n)

        # 4. Sigmoid-Jacobian-Canceling Log-WH Term (d(log w)/d(dz_w) = 1 - w ~ O(1) across all scales)
        min_side = 1.0 / 640.0
        log_dw = torch.log(pw.clamp(min=min_side) / gw.clamp(min=min_side)).clamp(-3.0, 3.0)
        log_dh = torch.log(ph.clamp(min=min_side) / gh.clamp(min=min_side)).clamp(-3.0, 3.0)
        c_denom = gw.detach().clamp(min=4.0 / 640.0) + gh.detach().clamp(min=4.0 / 640.0)
        delta_c = ((px.detach() - gx.detach()).abs() + (py.detach() - gy.detach()).abs()) / c_denom
        c_gate = torch.exp(-delta_c)
        zeros = torch.zeros_like(log_dw)
        l_wh = F.smooth_l1_loss(log_dw, zeros, reduction="none", beta=float(cfg.log_wh_beta)) + F.smooth_l1_loss(
            log_dh, zeros, reduction="none", beta=float(cfg.log_wh_beta)
        )
        loss_log_wh = float(cfg.log_wh_weight) * ((c_gate * l_wh).sum() / float(n))

        out_bbox = float(bbox_gain) * loss_huber + loss_log_wh
        r_mean = float(r.mean().item())

    return out_bbox, out_giou, r_mean


class DRCQRMatcher(HungarianMatcher):
    """
    M2 (`LF-TCM`) Hungarian Matcher:
      - Couples matching geometry cost with M1's dynamic-regime `r(u)` + `(1-u)^2` gated micro-NWD
      - Adds smooth small-target center stabilization when IoU=0
      - Supports Look-Forward trajectory hysteresis lock (`preferred_matches`) between `dec1` and `dec2`.
    """

    def __init__(self, cfg: DRCQRConfig, cost_gain=None, use_fl=True, alpha=0.25, gamma=2.0):
        super().__init__(cost_gain=cost_gain, use_fl=use_fl, alpha=alpha, gamma=gamma)
        self.cfg = cfg

    def forward(
        self,
        pred_bboxes: torch.Tensor,
        pred_scores: torch.Tensor,
        gt_bboxes: torch.Tensor,
        gt_cls: torch.Tensor,
        gt_groups: List[int],
        masks=None,
        gt_mask=None,
        preferred_matches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ):
        bs, nq, nc = pred_scores.shape
        if sum(gt_groups) == 0:
            return [(torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long)) for _ in range(bs)]

        if not self.cfg.m2_match and not self.cfg.m1_box:
            return super().forward(pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups, masks=masks, gt_mask=gt_mask)

        with _fp32_guard(pred_bboxes):
            ps = pred_scores.detach().float().view(-1, nc)
            ps = torch.sigmoid(ps) if self.use_fl else F.softmax(ps, dim=-1)
            pb = pred_bboxes.detach().float().view(-1, 4)
            gb = gt_bboxes.detach().float()

            ps = ps[:, gt_cls]
            if self.use_fl:
                neg_cost = (1.0 - self.alpha) * (ps ** self.gamma) * (-(1.0 - ps + 1e-8).log())
                pos_cost = self.alpha * ((1.0 - ps) ** self.gamma) * (-(ps + 1e-8).log())
                cost_class = pos_cost - neg_cost
            else:
                cost_class = -ps

            cost_bbox = (pb.unsqueeze(1) - gb.unsqueeze(0)).abs().sum(-1)

            raw_iou, enclose_pen = pairwise_iou_and_enclose_xywh(pb, gb)
            if self.cfg.m1_box:
                u_pair = raw_iou.clamp(0.0, 1.0)
                r_pair = float(self.cfg.r_max) - (float(self.cfg.r_max) - float(self.cfg.r_min)) * u_pair
                px, py, pw, ph = pb.unsqueeze(1).unbind(-1)
                gx, gy, gw, gh = gb.unsqueeze(0).unbind(-1)
                pw, ph = pw.clamp(min=1e-7), ph.clamp(min=1e-7)
                gw, gh = gw.clamp(min=1e-7), gh.clamp(min=1e-7)
                in_w = (
                    torch.minimum(px + 0.5 * r_pair * pw, gx + 0.5 * r_pair * gw)
                    - torch.maximum(px - 0.5 * r_pair * pw, gx - 0.5 * r_pair * gw)
                ).clamp(min=0.0)
                in_h = (
                    torch.minimum(py + 0.5 * r_pair * ph, gy + 0.5 * r_pair * gh)
                    - torch.maximum(py - 0.5 * r_pair * ph, gy - 0.5 * r_pair * gh)
                ).clamp(min=0.0)
                in_inter = in_w * in_h
                in_union = (pw * ph + gw * gh) * (r_pair * r_pair) - in_inter + 1e-7
                cost_dyn_giou = 1.0 - (in_inter / in_union - enclose_pen)

                dx2 = (px - gx).pow(2) + (py - gy).pow(2)
                dw2 = 0.25 * ((pw - gw).pow(2) + (ph - gh).pow(2))
                cost_nwd = 1.0 - torch.exp(-torch.sqrt(dx2 + dw2 + 1e-7) / max(float(self.cfg.nwd_c), 1e-4))
                gt_area = (gb[:, 2].clamp(min=0.0) * gb[:, 3].clamp(min=0.0)).unsqueeze(0)
                w_nwd = (
                    float(self.cfg.nwd_max_w)
                    * (1.0 - u_pair).pow(2)
                    * torch.exp(-gt_area / max(float(self.cfg.nwd_area_tau), 1e-6))
                )
                cost_geom = (1.0 - w_nwd) * cost_dyn_giou + w_nwd * cost_nwd
            else:
                cost_geom = 1.0 - (raw_iou - enclose_pen)

            C = (
                self.cost_gain["class"] * cost_class
                + self.cost_gain["bbox"] * cost_bbox
                + self.cost_gain["giou"] * cost_geom
            )
            if self.cfg.m2_match and float(self.cfg.center_cost_w) > 0.0:
                gt_area = (gb[:, 2].clamp(min=0.0) * gb[:, 3].clamp(min=0.0)).unsqueeze(0)
                c_weight = float(self.cfg.center_cost_w) * torch.exp(
                    -gt_area / max(float(self.cfg.center_area_tau), 1e-6)
                )
                C = C + c_weight * torch.cdist(pb[:, :2], gb[:, :2], p=2)

            C[C.isnan() | C.isinf()] = 0.0
            C = C.view(bs, nq, -1)

        splits = list(C.cpu().split(gt_groups, dim=-1))
        gt_offsets = torch.as_tensor([0, *gt_groups[:-1]], dtype=torch.long).cumsum_(0)

        indices = []
        bonus = float(self.cfg.hysteresis_bonus) if (self.cfg.m2_match and preferred_matches is not None) else 0.0
        for b_i, c_sub in enumerate(splits):
            c_mat = c_sub[b_i].clone()
            if bonus > 0.0 and c_mat.numel() > 0 and b_i < len(preferred_matches):
                q_pref, g_pref_global = preferred_matches[b_i]
                if len(q_pref) > 0:
                    g_local = g_pref_global - int(gt_offsets[b_i].item())
                    valid = (q_pref >= 0) & (q_pref < nq) & (g_local >= 0) & (g_local < c_mat.shape[1])
                    if valid.any():
                        c_mat[q_pref[valid], g_local[valid]] -= bonus
            row, col = linear_sum_assignment(c_mat)
            indices.append(
                (torch.as_tensor(row, dtype=torch.long), torch.as_tensor(col, dtype=torch.long) + gt_offsets[b_i])
            )
        return indices


class CQRAuxRoute(nn.Module):
    """
    M3b: Self-Attention-Free Cross-Attention-Only Auxiliary O2M Route.
    Shares ONLY `decoder.decoder.layers[i].cross_attn` + `norm2` + `query_pos_head`,
    completely bypassing `self_attn` so O2O NMS-free deduplication is never polluted.
    Completely stripped during `switch_to_deploy()` / `model.fuse()` (`0` deploy params, `0.00 ms`).
    """

    def __init__(self, hd: int = 256, nc: int = 1, ndl: int = 3, grad_bridge: float = 0.20):
        super().__init__()
        self.hd = int(hd)
        self.nc = int(nc)
        self.ndl = int(ndl)
        self.grad_bridge = float(grad_bridge)
        self._deployed = False

        self.o2m_inst_embed = nn.Parameter(torch.zeros(1, 1, self.hd))
        normal_(self.o2m_inst_embed, std=0.02)

        self.o2m_ffns = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.hd, self.hd * 2),
                    nn.ReLU(inplace=True),
                    nn.Linear(self.hd * 2, self.hd),
                )
                for _ in range(self.ndl)
            ]
        )
        self.o2m_norms = nn.ModuleList([nn.LayerNorm(self.hd) for _ in range(self.ndl)])
        self.o2m_score_head = nn.ModuleList([nn.Linear(self.hd, self.nc) for _ in range(self.ndl)])
        self.o2m_bbox_head = nn.ModuleList([MLP(self.hd, self.hd, 4, num_layers=3) for _ in range(self.ndl)])
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        bias_cls = bias_init_with_prob(0.01) / 80.0 * self.nc
        for ffn in self.o2m_ffns:
            xavier_uniform_(ffn[0].weight)
            constant_(ffn[0].bias, 0.0)
            xavier_uniform_(ffn[2].weight)
            constant_(ffn[2].bias, 0.0)
        for cls_h, reg_h in zip(self.o2m_score_head, self.o2m_bbox_head):
            constant_(cls_h.bias, bias_cls)
            for lyr in reg_h.layers[:-1]:
                xavier_uniform_(lyr.weight)
                constant_(lyr.bias, 0.0)
            constant_(reg_h.layers[-1].weight, 0.0)
            constant_(reg_h.layers[-1].bias, 0.0)

    def switch_to_deploy(self) -> None:
        if self._deployed:
            return
        self._deployed = True
        for attr in ("o2m_inst_embed", "o2m_ffns", "o2m_norms", "o2m_score_head", "o2m_bbox_head"):
            if hasattr(self, attr):
                delattr(self, attr)

    def forward_cross_only(
        self,
        decoder: nn.Module,
        feats: torch.Tensor,
        shapes: List[List[int]],
        top_k_features: torch.Tensor,
        enc_bboxes: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        s = self.grad_bridge
        h = top_k_features.detach() * (1.0 - s) + top_k_features * s + self.o2m_inst_embed
        ref = enc_bboxes.detach()

        o2m_bboxes = []
        o2m_scores = []
        for i, layer in enumerate(decoder.decoder.layers):
            pos = decoder.query_pos_head(ref)
            # Bypass `layer.self_attn` completely: zero conflict with O2O duplicate suppression!
            ca = layer.cross_attn(layer.with_pos_embed(h, pos), ref.unsqueeze(2), feats, shapes)
            h = layer.norm2(h + layer.dropout2(ca))
            h = self.o2m_norms[i](h + self.o2m_ffns[i](h))

            delta = self.o2m_bbox_head[i](h)
            refined = torch.sigmoid(delta + inverse_sigmoid(ref))
            o2m_bboxes.append(refined)
            o2m_scores.append(self.o2m_score_head[i](h))
            ref = refined.detach()

        return torch.stack(o2m_bboxes), torch.stack(o2m_scores)


class DRCQRCriterion(RTDETRDetectionLoss):
    """
    Unified `DR-CQR` Criterion (`M1 + M2 + M3`):
      - Compatible with standard `RTDETRDetectionLoss` signature + optional `train_cache` kwarg.
      - Keeps logged `loss_giou`, `loss_class`, `loss_bbox` keys intact while exposing `last_diag`.
    """

    def __init__(self, nc: int = 1, drcqr_cfg: Optional[DRCQRConfig] = None):
        super().__init__(
            nc=nc,
            use_vfl=True,
            use_sl=False,
            use_emasl=False,
            use_svfl=False,
            use_emasvfl=False,
            use_mal=False,
        )
        self.cfg = drcqr_cfg if isinstance(drcqr_cfg, DRCQRConfig) else DRCQRConfig.from_dict(drcqr_cfg)
        self.matcher = DRCQRMatcher(self.cfg, cost_gain={"class": 2, "bbox": 5, "giou": 2})
        self._cur_pos_scale_boost: Optional[torch.Tensor] = None
        self.last_diag: Optional[Dict[str, float]] = None

    @staticmethod
    def _layer_weights(num_layers: int, enable_focus: bool) -> List[float]:
        """Sum-conserving progressive layer weights (`sum == num_layers` so `clip_grad_norm_(0.1)` scale is preserved)."""
        if not enable_focus or num_layers <= 1:
            return [1.0] * num_layers
        if num_layers == 4:
            # [enc, dec0, dec1, dec2] -> sum = 4.00
            return [0.75, 0.85, 1.05, 1.35]
        raw = [0.75 + 0.60 * (i / float(num_layers - 1)) for i in range(num_layers)]
        mean_w = sum(raw) / float(num_layers)
        return [w / mean_w for w in raw]

    def _get_loss_bbox(self, pred_bboxes: torch.Tensor, gt_bboxes: torch.Tensor, postfix: str = "") -> Dict[str, torch.Tensor]:
        if not self.cfg.m1_box:
            return super()._get_loss_bbox(pred_bboxes, gt_bboxes, postfix=postfix)
        name_bbox = f"loss_bbox{postfix}"
        name_giou = f"loss_giou{postfix}"
        if len(gt_bboxes) == 0:
            z = torch.tensor(0.0, device=self.device)
            return {name_bbox: z, name_giou: z}
        l_box, l_giou, r_mean = drcqr_box_loss(
            pred_bboxes,
            gt_bboxes,
            self.cfg,
            bbox_gain=float(self.loss_gain["bbox"]),
            giou_gain=float(self.loss_gain["giou"]),
        )
        self._last_r_mean = r_mean
        return {name_bbox: l_box.squeeze(), name_giou: l_giou.squeeze()}

    def _get_loss_class(
        self,
        pred_scores: torch.Tensor,
        targets: torch.Tensor,
        gt_scores: torch.Tensor,
        num_gts: int,
        postfix: str = "",
    ) -> Dict[str, torch.Tensor]:
        if not self.cfg.m2_match or self._cur_pos_scale_boost is None or num_gts == 0:
            return super()._get_loss_class(pred_scores, targets, gt_scores, num_gts, postfix=postfix)

        name_class = f"loss_class{postfix}"
        bs, nq = pred_scores.shape[:2]
        one_hot = torch.zeros((bs, nq, self.nc + 1), dtype=torch.int64, device=targets.device)
        one_hot.scatter_(2, targets.unsqueeze(-1), 1)
        one_hot = one_hot[..., :-1].float()
        target_score = gt_scores.view(bs, nq, 1) * one_hot
        pos_boost = self._cur_pos_scale_boost.view(bs, nq, 1)

        with _fp32_guard(pred_scores):
            ps_f = pred_scores.float()
            ts_f = target_score.float()
            weight = 0.75 * ps_f.sigmoid().pow(2.0) * (1.0 - one_hot) + ts_f * pos_boost
            loss_cls = F.binary_cross_entropy_with_logits(ps_f, ts_f, reduction="none") * weight
            loss_cls = loss_cls.mean(1).sum() / max(num_gts, 1) * nq

        return {name_class: loss_cls.squeeze() * self.loss_gain["class"]}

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
        preferred_matches=None,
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
                preferred_matches=preferred_matches,
            )

        idx, gt_idx = self._get_index(match_indices)
        assigned_pred, assigned_gt = pred_bboxes[idx], gt_bboxes[gt_idx]

        bs, nq = pred_scores.shape[:2]
        targets = torch.full((bs, nq), self.nc, device=pred_scores.device, dtype=gt_cls.dtype)
        targets[idx] = gt_cls[gt_idx]

        gt_scores = torch.zeros([bs, nq], device=pred_scores.device)
        pos_boost = torch.ones([bs, nq], device=pred_scores.device)
        if len(assigned_gt):
            with _fp32_guard(assigned_pred):
                iou_val, _ = aligned_iou_and_enclose_xywh(assigned_pred.detach().float(), assigned_gt.detach().float())
            gt_scores[idx] = iou_val.to(gt_scores.dtype)
            if self.cfg.m2_match and float(self.cfg.vfl_small_boost) > 0.0:
                g_area = (assigned_gt[:, 2].detach().float().clamp(min=0.0) * assigned_gt[:, 3].detach().float().clamp(min=0.0))
                boost_v = 1.0 + float(self.cfg.vfl_small_boost) * torch.exp(
                    -g_area / max(float(self.cfg.vfl_area_tau), 1e-6)
                )
                pos_boost[idx] = boost_v.to(pos_boost.dtype)

        self._cur_pos_scale_boost = pos_boost
        try:
            loss = {}
            loss.update(self._get_loss_class(pred_scores, targets, gt_scores, len(assigned_gt), postfix))
            loss.update(self._get_loss_bbox(assigned_pred, assigned_gt, postfix))
        finally:
            self._cur_pos_scale_boost = None
        return loss

    def _forward_layered(
        self,
        pred_bboxes: torch.Tensor,
        pred_scores: torch.Tensor,
        batch: Dict[str, Any],
        postfix: str = "",
        match_indices=None,
    ) -> Dict[str, torch.Tensor]:
        self.device = pred_bboxes.device
        gt_cls, gt_bboxes, gt_groups = batch["cls"], batch["bboxes"], batch["gt_groups"]
        num_l = int(pred_bboxes.shape[0])
        is_o2o = (match_indices is None) and (postfix == "")
        l_weights = self._layer_weights(num_l, enable_focus=(self.cfg.m2_match and is_o2o))

        if is_o2o:
            match_final = self.matcher(pred_bboxes[-1], pred_scores[-1], gt_bboxes, gt_cls, gt_groups)
        else:
            match_final = match_indices

        main_raw = self._get_loss(
            pred_bboxes[-1],
            pred_scores[-1],
            gt_bboxes,
            gt_cls,
            gt_groups,
            postfix=postfix,
            match_indices=match_final,
        )
        w_main = l_weights[-1]
        total_loss = {k: v * w_main for k, v in main_raw.items()}

        if self.aux_loss and num_l > 1:
            acc = torch.zeros(3, device=pred_bboxes.device)
            for i in range(num_l - 1):
                # Lock `dec1` (layer num_l - 2) via hysteresis bonus toward `dec2`'s match_final
                pref = match_final if (is_o2o and self.cfg.m2_match and i == num_l - 2) else None
                li = self._get_loss(
                    pred_bboxes[i],
                    pred_scores[i],
                    gt_bboxes,
                    gt_cls,
                    gt_groups,
                    postfix=postfix,
                    match_indices=match_indices,
                    preferred_matches=pref,
                )
                wi = l_weights[i]
                acc[0] = acc[0] + wi * li[f"loss_class{postfix}"]
                acc[1] = acc[1] + wi * li[f"loss_bbox{postfix}"]
                acc[2] = acc[2] + wi * li[f"loss_giou{postfix}"]
            total_loss[f"loss_class_aux{postfix}"] = acc[0]
            total_loss[f"loss_bbox_aux{postfix}"] = acc[1]
            total_loss[f"loss_giou_aux{postfix}"] = acc[2]

        return total_loss

    def _compute_encoder_rescue_loss(
        self, cache: Dict[str, Any], batch: Dict[str, Any]
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """
        M3a: Valid-mask-safe single-center encoder blind-spot rescue with 1.5-cell neutral ignore ring.
        Returns `(cls_rescue_loss, box_rescue_loss, missed_gt_rate)`.
        """
        enc_all_scores: torch.Tensor = cache["enc_all_scores"]  # [B, N_tok, nc]
        features: torch.Tensor = cache["features"]  # [B, N_tok, hd]
        anchors: torch.Tensor = cache["anchors"]  # [1, N_tok, 4]
        valid_mask: torch.Tensor = cache["valid_mask"]  # [1, N_tok, 1] bool
        shapes: List[List[int]] = cache["shapes"]
        topk_ind: torch.Tensor = cache["topk_ind"]  # [B, nq]
        enc_bbox_head: nn.Module = cache["enc_bbox_head"]

        gt_cls: torch.Tensor = batch["cls"]
        gt_bboxes: torch.Tensor = batch["bboxes"]
        gt_groups: List[int] = batch["gt_groups"]
        bs, n_tok, nc = enc_all_scores.shape
        device = enc_all_scores.device

        if sum(gt_groups) == 0:
            z = enc_all_scores.sum() * 0.0
            return z, z, 0.0

        # Precompute grid coordinates per level & valid interior bounds
        lvl_offsets = []
        grid_xy_all = []
        cell_step_all = []
        cur_off = 0
        for h_l, w_l in shapes:
            lvl_offsets.append(cur_off)
            cur_off += h_l * w_l
            gy = (torch.arange(h_l, device=device, dtype=torch.float32) + 0.5) / float(h_l)
            gx = (torch.arange(w_l, device=device, dtype=torch.float32) + 0.5) / float(w_l)
            yy, xx = torch.meshgrid(gy, gx, indexing="ij")
            grid_xy_all.append(torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1))
            cell_step_all.append((1.0 / float(w_l), 1.0 / float(h_l)))
        grid_xy = torch.cat(grid_xy_all, dim=0)  # [N_tok, 2]
        vmask_1d = valid_mask[0, :, 0].bool()  # [N_tok]

        b_list, t_list, cls_list, box_list, missed_flags = [], [], [], [], []
        ignore_mask = torch.zeros((bs, n_tok), dtype=torch.bool, device=device)

        gt_off = 0
        for b_i, m_i in enumerate(gt_groups):
            if m_i == 0:
                continue
            gb = gt_bboxes[gt_off : gt_off + m_i].float()
            gc = gt_cls[gt_off : gt_off + m_i].long()
            gt_off += m_i
            tk_set = topk_ind[b_i]  # [nq]

            # Build 1.5-cell neutral ignore ring across levels so neighbor cells are never punished or forced into halo FPs
            with torch.no_grad():
                for lvl_idx, (h_l, w_l) in enumerate(shapes):
                    off_l = lvl_offsets[lvl_idx]
                    end_l = off_l + h_l * w_l
                    gxy_l = grid_xy[off_l:end_l]  # [H*W, 2]
                    dx_cells = (gxy_l[:, None, 0] - gb[None, :, 0]).abs() * float(w_l)
                    dy_cells = (gxy_l[:, None, 1] - gb[None, :, 1]).abs() * float(h_l)
                    in_ring = ((dx_cells <= 1.5) & (dy_cells <= 1.5)).any(dim=1)
                    ignore_mask[b_i, off_l:end_l] |= in_ring

                sides = torch.sqrt((gb[:, 2].clamp(min=0.0) * gb[:, 3].clamp(min=0.0)) + 1e-12)
                for j in range(m_i):
                    s_j = float(sides[j].item())
                    if len(shapes) >= 3:
                        lvl_j = 0 if s_j < (36.0 / 640.0) else (1 if s_j < (96.0 / 640.0) else 2)
                    else:
                        lvl_j = 0
                    h_l, w_l = shapes[lvl_j]
                    off_l = lvl_offsets[lvl_j]
                    # Clamp to valid interior cells (margin >= ceil(0.01*W)) so anchor logit is strictly finite!
                    margin_x = max(1, int(0.01 * w_l) + 1) if w_l > 4 else 0
                    margin_y = max(1, int(0.01 * h_l) + 1) if h_l > 4 else 0
                    ix = min(max(int(float(gb[j, 0].item()) * w_l), margin_x), max(w_l - 1 - margin_x, 0))
                    iy = min(max(int(float(gb[j, 1].item()) * h_l), margin_y), max(h_l - 1 - margin_y, 0))
                    t_star = off_l + iy * w_l + ix
                    if not bool(vmask_1d[t_star].item()):
                        # Fallback to nearest valid token on level
                        valid_lvl_ids = torch.nonzero(vmask_1d[off_l : off_l + h_l * w_l], as_tuple=False).squeeze(-1)
                        if valid_lvl_ids.numel() == 0:
                            continue
                        cand_global = off_l + valid_lvl_ids
                        d2 = ((grid_xy[cand_global] - gb[j : j + 1, :2]) ** 2).sum(-1)
                        t_star = int(cand_global[int(d2.argmin().item())].item())

                    is_missed = not bool((tk_set == t_star).any().item())
                    b_list.append(b_i)
                    t_list.append(t_star)
                    cls_list.append(gc[j])
                    box_list.append(gb[j])
                    missed_flags.append(1.0 if is_missed else 0.0)

        if not t_list:
            z = enc_all_scores.sum() * 0.0
            return z, z, 0.0

        b_vec = torch.tensor(b_list, dtype=torch.long, device=device)
        t_vec = torch.tensor(t_list, dtype=torch.long, device=device)
        c_vec = torch.stack(cls_list).to(device=device, dtype=torch.long)
        g_vec = torch.stack(box_list).to(device=device, dtype=torch.float32)
        miss_vec = torch.tensor(missed_flags, dtype=torch.float32, device=device)

        # Unmask exact center tokens so they receive positive supervision
        ignore_mask[b_vec, t_vec] = False

        feat_star = features[b_vec, t_vec]  # [M_tot, hd]
        anch_star = anchors[0, t_vec]  # [M_tot, 4], guaranteed finite!
        pred_box_star = torch.sigmoid(enc_bbox_head(feat_star) + anch_star)
        l_box_star, l_giou_star, _ = drcqr_box_loss(pred_box_star, g_vec, self.cfg)
        box_rescue = 0.5 * (l_box_star + l_giou_star)

        with _fp32_guard(enc_all_scores):
            iou_star, _ = aligned_iou_and_enclose_xywh(pred_box_star.detach().float(), g_vec)
            u_target = iou_star.clamp(0.20, 1.0)

            logits_f = enc_all_scores.float()
            targets_f = torch.zeros_like(logits_f)
            pos_mult = torch.ones_like(logits_f)
            valid_c = (c_vec >= 0) & (c_vec < nc)
            if valid_c.any():
                targets_f[b_vec[valid_c], t_vec[valid_c], c_vec[valid_c]] = u_target[valid_c]
                # Boost missed GTs (1.5x) that fell outside topk(300)
                pos_mult[b_vec[valid_c], t_vec[valid_c], c_vec[valid_c]] = 1.0 + 0.5 * miss_vec[valid_c]

            prob_f = logits_f.sigmoid()
            is_pos = (targets_f > 0.0).float()
            active_mask = (~ignore_mask & vmask_1d.unsqueeze(0)).unsqueeze(-1).float()
            vfl_w = (0.25 * prob_f.pow(2.0) * (1.0 - is_pos) + targets_f * pos_mult) * active_mask
            bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
            cls_rescue = (bce * vfl_w).sum() / float(max(len(t_list), 1))

        w_res = float(self.cfg.enc_rescue_weight)
        return w_res * cls_rescue, w_res * box_rescue, float(miss_vec.mean().item())

    def _compute_o2m_loss(self, cache: Dict[str, Any], batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        """M3b: Self-attention-free Cross-Attention O2M supervision (`(o2m_cls, o2m_box_total)`)."""
        o2m_bboxes: Optional[torch.Tensor] = cache.get("o2m_bboxes", None)
        o2m_scores: Optional[torch.Tensor] = cache.get("o2m_scores", None)
        if o2m_bboxes is None or o2m_scores is None:
            z = torch.tensor(0.0, device=self.device)
            return z, z

        gt_cls: torch.Tensor = batch["cls"]
        gt_bboxes: torch.Tensor = batch["bboxes"]
        gt_groups: List[int] = batch["gt_groups"]
        if sum(gt_groups) == 0:
            z = o2m_bboxes.sum() * 0.0 + o2m_scores.sum() * 0.0
            return z, z

        num_l, bs, nq, nc = o2m_scores.shape
        device = o2m_bboxes.device

        # Task-aligned Top-K assignment computed from final O2M layer
        assign_b, assign_q, assign_g = [], [], []
        with torch.no_grad(), _fp32_guard(o2m_bboxes):
            pb_last = o2m_bboxes[-1].detach().float()
            ps_last = o2m_scores[-1].detach().float().sigmoid()
            gt_off = 0
            for b_i, m_i in enumerate(gt_groups):
                if m_i == 0:
                    continue
                gb = gt_bboxes[gt_off : gt_off + m_i].float()
                gc = gt_cls[gt_off : gt_off + m_i].long()
                iou_m, _ = pairwise_iou_and_enclose_xywh(pb_last[b_i], gb)  # [nq, m_i]
                dx2 = (pb_last[b_i, :, None, 0] - gb[None, :, 0]).pow(2) + (
                    pb_last[b_i, :, None, 1] - gb[None, :, 1]
                ).pow(2)
                nwd_m = torch.exp(-torch.sqrt(dx2 + 1e-7) / 0.04)
                cls_m = ps_last[b_i][:, gc].clamp(min=1e-4)
                quality = cls_m.pow(0.3) * (iou_m + 0.15 * nwd_m).clamp(min=1e-4).pow(0.7)

                areas = gb[:, 2] * gb[:, 3]
                for j in range(m_i):
                    k_j = int(self.cfg.o2m_k_small) if float(areas[j].item()) < float(self.cfg.o2m_small_thresh) else int(self.cfg.o2m_k_large)
                    k_j = min(max(k_j, 1), nq)
                    top_q = torch.topk(quality[:, j], k=k_j, dim=0).indices
                    assign_b.append(torch.full_like(top_q, b_i))
                    assign_q.append(top_q)
                    assign_g.append(torch.full_like(top_q, gt_off + j))
                gt_off += m_i

        if not assign_q:
            z = o2m_bboxes.sum() * 0.0 + o2m_scores.sum() * 0.0
            return z, z

        b_idx = torch.cat(assign_b)
        q_idx = torch.cat(assign_q)
        g_idx = torch.cat(assign_g)
        num_pos = int(q_idx.numel())
        assigned_gt = gt_bboxes[g_idx]
        assigned_cls = gt_cls[g_idx]

        acc_cls = o2m_scores.sum() * 0.0
        acc_box = o2m_bboxes.sum() * 0.0
        layer_ws = [0.5] * (num_l - 1) + [1.0]
        w_norm = sum(layer_ws)

        for l_i, lw in enumerate(layer_ws):
            pb_l = o2m_bboxes[l_i]
            ps_l = o2m_scores[l_i]
            matched_pb = pb_l[b_idx, q_idx]
            l_b, l_g, _ = drcqr_box_loss(matched_pb, assigned_gt, self.cfg)

            with _fp32_guard(ps_l):
                iou_q, _ = aligned_iou_and_enclose_xywh(matched_pb.detach().float(), assigned_gt.detach().float())
                target_s = torch.zeros((bs, nq, nc), dtype=torch.float32, device=device)
                one_hot = torch.zeros((bs, nq, nc), dtype=torch.float32, device=device)
                target_s[b_idx, q_idx, assigned_cls] = iou_q.clamp(0.05, 1.0)
                one_hot[b_idx, q_idx, assigned_cls] = 1.0
                ps_f = ps_l.float()
                vfl_w = 0.75 * ps_f.sigmoid().pow(2.0) * (1.0 - one_hot) + target_s
                l_c = (F.binary_cross_entropy_with_logits(ps_f, target_s, reduction="none") * vfl_w).mean(1).sum()
                l_c = l_c / float(max(num_pos, 1)) * float(nq)

            acc_cls = acc_cls + (lw / w_norm) * l_c
            acc_box = acc_box + (lw / w_norm) * (l_b + l_g)

        w_o2m = float(self.cfg.o2m_weight)
        return w_o2m * acc_cls, w_o2m * acc_box

    def forward(self, preds, batch, dn_bboxes=None, dn_scores=None, dn_meta=None, train_cache: Optional[Dict[str, Any]] = None):
        pred_bboxes, pred_scores = preds
        self._last_r_mean = 1.0
        total_loss = self._forward_layered(pred_bboxes, pred_scores, batch)
        r_o2o = float(getattr(self, "_last_r_mean", 1.0))

        if dn_meta is not None and dn_bboxes is not None and dn_scores is not None:
            dn_pos_idx, dn_num_group = dn_meta["dn_pos_idx"], dn_meta["dn_num_group"]
            match_indices = self.get_dn_match_indices(dn_pos_idx, dn_num_group, batch["gt_groups"])
            dn_loss = self._forward_layered(dn_bboxes, dn_scores, batch, postfix="_dn", match_indices=match_indices)
            total_loss.update(dn_loss)
        else:
            total_loss.update({f"{k}_dn": torch.tensor(0.0, device=self.device) for k in list(total_loss.keys())})

        diag: Dict[str, float] = {"m1_r_mean": r_o2o}
        if self.cfg.m3_rescue and train_cache is not None:
            enc_c, enc_b, miss_rate = self._compute_encoder_rescue_loss(train_cache, batch)
            o2m_c, o2m_b = self._compute_o2m_loss(train_cache, batch)
            total_loss["loss_class_enc_rescue"] = enc_c
            total_loss["loss_bbox_enc_rescue"] = enc_b
            total_loss["loss_class_o2m_cqr"] = o2m_c
            total_loss["loss_bbox_o2m_cqr"] = o2m_b
            diag["enc_missed_rate"] = miss_rate
            diag["loss_enc_rescue"] = float((enc_c + enc_b).detach().item())
            diag["loss_o2m_cqr"] = float((o2m_c + o2m_b).detach().item())

        self.last_diag = diag
        return total_loss
