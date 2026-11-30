# -*- coding: utf-8 -*-
"""
Scheme 1 (`Head1_SubPixelFDR`):
Stride-Floored Non-Uniform Sub-Pixel Fine-grained Distribution Refinement (`SubPixel-FDR`)
with Global Optimal Localization Self-Distillation (`GO-LSD`) & Boundary Entropy Regularization.

Theoretical basis:
  - D-FINE (ICLR 2025 Spotlight, arXiv:2410.13842): FDR + GO-LSD
  - UGS (ICCV 2025, arXiv:2303.01803): Non-uniform discrete quantization + uncertainty minimization
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import constant_, xavier_uniform_

from ultralytics.models.utils.loss import RTDETRDetectionLoss
from ultralytics.nn.modules.head import RTDETRDecoder
from ultralytics.nn.modules.transformer import MLP, DeformableTransformerDecoderLayer
from ultralytics.nn.modules.utils import _get_clones, bias_init_with_prob, linear_init_
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.ops import xywh2xyxy

from .common import fp32_autocast_disabled


def build_nonuniform_subpixel_grid(
    reg_max: int = 16, alpha: float = 0.25, c_max: float = 2.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build anti-symmetric center-dense discrete support `fdr_grid` (`[reg_max + 1]`) and initial prior
    logits `fdr_init_logits` peaked at zero offset (`k0 = reg_max // 2`).
    """
    half = reg_max / 2.0
    u = (torch.arange(reg_max + 1, dtype=torch.float32) - half) / half  # [-1, 1]
    grid = torch.sign(u) * (alpha * u.abs() + (1.0 - alpha) * u.pow(2)) * float(c_max)
    grid[reg_max // 2] = 0.0  # guarantee exact antisymmetry so zero residual => exact anchor
    init_logits = torch.zeros(reg_max + 1, dtype=torch.float32)
    init_logits[reg_max // 2] = 2.0
    return grid, init_logits


class FDRTransformerDecoder(nn.Module):
    """
    Transformer Decoder performing cumulative residual refinement over non-uniform sub-pixel edge
    probability distributions with `P3` Nyquist stride flooring (`s_min = 8 / 640`).
    """

    def __init__(
        self,
        hidden_dim: int,
        decoder_layer: nn.Module,
        num_layers: int,
        eval_idx: int = -1,
        reg_max: int = 16,
        stride_floor: float = 8.0 / 640.0,
    ):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.eval_idx = eval_idx if eval_idx >= 0 else num_layers + eval_idx
        self.reg_max = reg_max
        self.num_bins = reg_max + 1
        self.stride_floor = float(stride_floor)

        grid, init_logits = build_nonuniform_subpixel_grid(reg_max=reg_max, alpha=0.25, c_max=2.0)
        self.register_buffer("fdr_grid", grid)
        self.register_buffer("fdr_init_logits", init_logits)

    def forward(
        self,
        embed,
        refer_bbox,
        feats,
        shapes,
        bbox_head,
        score_head,
        pos_mlp,
        attn_mask=None,
        padding_mask=None,
    ):
        output = embed
        dec_bboxes = []
        dec_cls = []
        layer_z_list = []

        bs, q_tot, _ = refer_bbox.shape
        with fp32_autocast_disabled(refer_bbox):
            b0 = refer_bbox.float().sigmoid()
            e0 = xywh2xyxy(b0).detach()  # (bs, Q, 4): [x1, y1, x2, y2]
            s_min_t = torch.full_like(b0[..., 2], self.stride_floor)
            sw = torch.hypot(b0[..., 2], s_min_t)
            sh = torch.hypot(b0[..., 3], s_min_t)
            scale_s = torch.stack([sw, sh, sw, sh], dim=-1).detach()
            z_cum = self.fdr_init_logits.float().view(1, 1, 1, self.num_bins).expand(bs, q_tot, 4, self.num_bins).clone()
            grid_fp32 = self.fdr_grid.float()

        curr_refer = b0.to(embed.dtype)
        for i, layer in enumerate(self.layers):
            output = layer(output, curr_refer, feats, shapes, padding_mask, attn_mask, pos_mlp(curr_refer))
            delta_z = bbox_head[i](output).view(bs, q_tot, 4, self.num_bins)

            with fp32_autocast_disabled(output):
                z_cum = (z_cum + delta_z.float()).clamp(-30.0, 30.0)
                prob = F.softmax(z_cum, dim=-1)
                delta_e = torch.matmul(prob, grid_fp32) * scale_s
                edges = e0 + delta_e
                x1 = edges[..., 0].clamp(0.0, 1.0)
                y1 = edges[..., 1].clamp(0.0, 1.0)
                x2 = edges[..., 2].clamp(0.0, 1.0)
                y2 = edges[..., 3].clamp(0.0, 1.0)
                cx = 0.5 * (x1 + x2)
                cy = 0.5 * (y1 + y2)
                bw = (x2 - x1).clamp(min=1e-4)
                bh = (y2 - y1).clamp(min=1e-4)
                refined_bbox = torch.stack([cx, cy, bw, bh], dim=-1).clamp(1e-4, 1.0 - 1e-4)

            if self.training:
                dec_cls.append(score_head[i](output))
                dec_bboxes.append(refined_bbox.to(embed.dtype))
                layer_z_list.append(z_cum)
            elif i == self.eval_idx:
                dec_cls.append(score_head[i](output))
                dec_bboxes.append(refined_bbox.to(embed.dtype))
                break

            ref_next = refined_bbox.to(embed.dtype)
            curr_refer = ref_next.detach() if self.training else ref_next

        cache = None
        if self.training and layer_z_list:
            cache = {
                "z_layers": torch.stack(layer_z_list),  # [L, bs, Q_tot, 4, 17]
                "e0": e0,
                "scale_s": scale_s,
                "fdr_grid": self.fdr_grid,
            }
        return torch.stack(dec_bboxes), torch.stack(dec_cls), cache


class SubPixelFDRDecoder(RTDETRDecoder):
    """
    Drop-in replacement for `RTDETRDecoder` equipped with `FDRTransformerDecoder`.
    Output signatures during both training (`5-tuple`) and evaluation (`y` or `(y, out)`)
    match `RTDETRDecoder` identically.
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
        reg_max=16,
    ):
        self.reg_max = int(reg_max)
        self.num_bins = self.reg_max + 1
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
        decoder_layer = DeformableTransformerDecoderLayer(hd, nh, d_ffn, dropout, act, self.nl, ndp)
        self.decoder = FDRTransformerDecoder(
            hd, decoder_layer, ndl, eval_idx=eval_idx, reg_max=self.reg_max, stride_floor=8.0 / 640.0
        )
        self.dec_bbox_head = nn.ModuleList([MLP(hd, hd, 4 * self.num_bins, num_layers=3) for _ in range(ndl)])
        self._reset_fdr_heads()
        self._train_cache = None

    def _reset_fdr_heads(self):
        bias_cls = bias_init_with_prob(0.01) / 80 * self.nc
        for cls_, reg_ in zip(self.dec_score_head, self.dec_bbox_head):
            constant_(cls_.bias, bias_cls)
            for layer in reg_.layers[:-1]:
                xavier_uniform_(layer.weight)
                constant_(layer.bias, 0.0)
            constant_(reg_.layers[-1].weight, 0.0)
            constant_(reg_.layers[-1].bias, 0.0)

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
        embed, refer_bbox, enc_bboxes, enc_scores = self._get_decoder_input(feats, shapes, dn_embed, dn_bbox)
        dec_bboxes, dec_scores, cache = self.decoder(
            embed,
            refer_bbox,
            feats,
            shapes,
            self.dec_bbox_head,
            self.dec_score_head,
            self.query_pos_head,
            attn_mask=attn_mask,
        )
        if self.training and cache is not None:
            cache["dn_num_split"] = dn_meta["dn_num_split"] if dn_meta is not None else None
            self._train_cache = cache

        out = (dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta)
        if self.training:
            return out
        y = torch.cat((dec_bboxes.squeeze(0), dec_scores.squeeze(0).sigmoid()), -1)
        return y if self.export else (y, out)


class SubPixelFDRCriterion(RTDETRDetectionLoss):
    """
    Training criterion adding:
      1. Non-uniform Dual-Bin Fine-Grained Distribution Loss (`loss_fgl`) on matched decoder & CDN positives.
      2. Global Optimal Localization Self-Distillation (`loss_golsd`) from last decoder layer to earlier layers.
      3. Warmup boundary entropy minimization (`loss_um`) for crisp bimodal-free tiny UAV localization.
    """

    def __init__(
        self,
        nc=80,
        fgl_weight=0.25,
        golsd_weight=0.5,
        um_weight=0.02,
        um_warmup_epochs=20.0,
        **kwargs,
    ):
        super().__init__(nc=nc, **kwargs)
        self.fgl_weight = float(fgl_weight)
        self.golsd_weight = float(golsd_weight)
        self.um_weight = float(um_weight)
        self.um_warmup_epochs = float(um_warmup_epochs)

    @staticmethod
    def _dual_bin_fgl_loss(
        z_logits: torch.Tensor,
        e0_pos: torch.Tensor,
        scale_pos: torch.Tensor,
        gt_xywh_pos: torch.Tensor,
        iou_weight: torch.Tensor,
        grid: torch.Tensor,
    ) -> torch.Tensor:
        """Compute linearly interpolated dual-bin cross-entropy over non-uniform grid `grid`."""
        gt_xyxy = xywh2xyxy(gt_xywh_pos.float())
        c_min = float(grid[0].item())
        c_max = float(grid[-1].item())
        eps_rng = 1e-4 * max(abs(c_max), 1.0)
        delta_star = ((gt_xyxy - e0_pos.float()) / scale_pos.float().clamp(min=1e-6)).clamp(
            c_min + eps_rng, c_max - eps_rng
        )
        idx_r = torch.searchsorted(grid.contiguous(), delta_star.contiguous()).clamp(1, grid.numel() - 1)
        idx_l = idx_r - 1
        g_l = grid[idx_l]
        g_r = grid[idx_r]
        w_r = ((delta_star - g_l) / (g_r - g_l + 1e-8)).clamp(0.0, 1.0)
        w_l = 1.0 - w_r

        log_p = F.log_softmax(z_logits.float(), dim=-1)  # [N_pos, 4, B]
        lp_l = log_p.gather(-1, idx_l.unsqueeze(-1)).squeeze(-1)
        lp_r = log_p.gather(-1, idx_r.unsqueeze(-1)).squeeze(-1)
        ce = -(w_l * lp_l + w_r * lp_r).mean(dim=-1)  # [N_pos]
        w = iou_weight.float().clamp(min=0.1).detach()
        return (ce * w).sum() / w.sum().clamp(min=1e-6)

    def forward(self, preds, batch, dn_bboxes=None, dn_scores=None, dn_meta=None, train_cache=None):
        pred_bboxes, pred_scores = preds
        total_loss = super().forward(preds, batch, dn_bboxes=dn_bboxes, dn_scores=dn_scores, dn_meta=dn_meta)

        if train_cache is None or not self.training:
            return total_loss

        z_layers = train_cache["z_layers"]  # [L, bs, Q_tot, 4, B]
        e0 = train_cache["e0"]
        scale_s = train_cache["scale_s"]
        grid = train_cache["fdr_grid"].to(device=z_layers.device, dtype=torch.float32)
        dn_num_split = train_cache.get("dn_num_split", None)
        gt_cls, gt_bboxes, gt_groups = batch["cls"], batch["bboxes"], batch["gt_groups"]

        if dn_num_split is not None:
            z_dn, z_dec = torch.split(z_layers, dn_num_split, dim=2)
            e0_dn, e0_dec = torch.split(e0, dn_num_split, dim=1)
            s_dn, s_dec = torch.split(scale_s, dn_num_split, dim=1)
        else:
            z_dn, z_dec = None, z_layers
            e0_dn, e0_dec = None, e0
            s_dn, s_dec = None, scale_s

        if sum(gt_groups) == 0:
            zero_anchor = 0.0 * z_layers.sum()
            total_loss["loss_fgl"] = zero_anchor
            total_loss["loss_golsd"] = zero_anchor
            total_loss["loss_um"] = zero_anchor
            return total_loss

        epoch = float(batch.get("epoch", 0))
        with fp32_autocast_disabled(z_layers):
            match_last = self.matcher(pred_bboxes[-1], pred_scores[-1], gt_bboxes, gt_cls, gt_groups)
            idx, gt_idx = self._get_index(match_last)
            gt_pos = gt_bboxes[gt_idx]
            pred_last_pos = pred_bboxes[-1][idx]
            e0_pos = e0_dec[idx]
            s_pos = s_dec[idx]
            iou_last = bbox_iou(pred_last_pos.detach().float(), gt_pos.float(), xywh=True).squeeze(-1).clamp(0.0, 1.0)

            num_dec_layers = z_dec.shape[0]
            loss_fgl = torch.zeros((), device=z_layers.device, dtype=torch.float32)
            for l_idx in range(num_dec_layers):
                z_l_pos = z_dec[l_idx][idx]
                loss_fgl = loss_fgl + self._dual_bin_fgl_loss(z_l_pos, e0_pos, s_pos, gt_pos, iou_last, grid)
            loss_fgl = loss_fgl / max(num_dec_layers, 1)

            if dn_meta is not None and z_dn is not None:
                dn_match = self.get_dn_match_indices(dn_meta["dn_pos_idx"], dn_meta["dn_num_group"], gt_groups)
                dn_idx, dn_gt_idx = self._get_index(dn_match)
                if len(dn_gt_idx) > 0:
                    dn_gt_pos = gt_bboxes[dn_gt_idx]
                    dn_e0_pos = e0_dn[dn_idx]
                    dn_s_pos = s_dn[dn_idx]
                    dn_iou = bbox_iou(
                        dn_bboxes[-1][dn_idx].detach().float(), dn_gt_pos.float(), xywh=True
                    ).squeeze(-1).clamp(0.0, 1.0)
                    loss_fgl_dn = self._dual_bin_fgl_loss(
                        z_dn[-1][dn_idx], dn_e0_pos, dn_s_pos, dn_gt_pos, dn_iou, grid
                    )
                    loss_fgl = loss_fgl + 0.5 * loss_fgl_dn

            # GO-LSD: last-layer optimal distribution -> earlier layers
            p_teacher = F.softmax(z_dec[-1][idx].detach().float(), dim=-1)
            loss_golsd = torch.zeros((), device=z_layers.device, dtype=torch.float32)
            if num_dec_layers > 1:
                w_dist = iou_last.clamp(min=0.1).detach()
                for l_idx in range(num_dec_layers - 1):
                    log_p_s = F.log_softmax(z_dec[l_idx][idx].float(), dim=-1)
                    kl = (p_teacher * (p_teacher.clamp(min=1e-7).log() - log_p_s)).sum(dim=-1).mean(dim=-1)
                    loss_golsd = loss_golsd + (kl * w_dist).sum() / w_dist.sum().clamp(min=1e-6)
                loss_golsd = loss_golsd / float(num_dec_layers - 1)

            # Warmup Boundary Entropy Minimization (UM) on final layer matched positives
            p_last = F.softmax(z_dec[-1][idx].float(), dim=-1)
            entropy = -(p_last * p_last.clamp(min=1e-7).log()).sum(dim=-1).mean()
            um_scale = self.um_weight * min(max(epoch, 0.0) / max(self.um_warmup_epochs, 1.0), 1.0)

        total_loss["loss_fgl"] = loss_fgl * self.fgl_weight
        total_loss["loss_golsd"] = loss_golsd * self.golsd_weight
        total_loss["loss_um"] = entropy * um_scale
        return total_loss


__all__ = [
    "build_nonuniform_subpixel_grid",
    "FDRTransformerDecoder",
    "SubPixelFDRDecoder",
    "SubPixelFDRCriterion",
]
