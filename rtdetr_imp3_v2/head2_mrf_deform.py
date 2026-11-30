# -*- coding: utf-8 -*-
"""
Scheme 2 (`Head2_MRFDeform`):
Stride-Floored Minimum-Receptive-Field Deformable Sampling & Micro-Anchor Calibration (`MRF-Deform`).

Addresses three coupled small-UAV bottlenecks at near-zero parameter & latency cost:
  1. Calibrates base anchors in `_generate_anchors` from `0.05` (32 px) -> `0.02` (12.8 px on P3).
  2. Applies smooth Nyquist receptive-field floor `r_min,l = 1.5 / (W_l, H_l)` in `MRFMSDeformAttn` via
     `torch.hypot(refer_wh, r_min)` so `< 16 px` query sampling points never collapse into 1 pixel.
  3. Reallocates fixed 12-point head budget from uniform `(4, 4, 4)` -> P3-tilted `(6, 4, 2)` and expands
     `query_pos_head` with normalized log-scale features `[cx, cy, w, h, log(w)/5, log(h)/5]`.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import constant_, xavier_uniform_

from ultralytics.nn.modules.head import RTDETRDecoder
from ultralytics.nn.modules.transformer import MLP
from ultralytics.nn.modules.utils import _get_clones, inverse_sigmoid
from ultralytics.utils.tal import TORCH_1_10

from .common import fp32_autocast_disabled


class MRFMSDeformAttn(nn.Module):
    """
    Minimum-Receptive-Field Multi-Scale Deformable Attention with level-weighted point budget `(6, 4, 2)`
    keeping total sampling points per head strictly identical (`sum = 12`).
    """

    def __init__(
        self,
        d_model: int = 256,
        n_levels: int = 3,
        n_heads: int = 8,
        n_points: int = 4,
        level_points: tuple[int, ...] = (6, 4, 2),
        min_grid_radius: float = 1.5,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model must be divisible by n_heads, got {d_model} and {n_heads}")
        self.d_model = d_model
        self.n_levels = n_levels
        self.n_heads = n_heads
        self.min_grid_radius = float(min_grid_radius)

        if n_levels == 3 and level_points is not None and len(level_points) == 3:
            self.n_points_list = tuple(int(p) for p in level_points)
        else:
            self.n_points_list = tuple([int(n_points)] * n_levels)
        self.total_points = sum(self.n_points_list)

        self.sampling_offsets = nn.Linear(d_model, n_heads * self.total_points * 2)
        self.attention_weights = nn.Linear(d_model, n_heads * self.total_points)
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)
        self._reset_parameters()

    def _reset_parameters(self):
        constant_(self.sampling_offsets.weight.data, 0.0)
        thetas = torch.arange(self.n_heads, dtype=torch.float32) * (2.0 * math.pi / self.n_heads)
        base_dir = torch.stack([thetas.cos(), thetas.sin()], -1)
        base_dir = base_dir / base_dir.abs().max(-1, keepdim=True)[0]  # [nh, 2]

        grid_parts = []
        for k_lvl in self.n_points_list:
            lvl_grid = base_dir[:, None, :].repeat(1, k_lvl, 1)
            for p in range(k_lvl):
                lvl_grid[:, p, :] *= p + 1
            grid_parts.append(lvl_grid)
        grid_init = torch.cat(grid_parts, dim=1)  # [nh, total_points, 2]
        with torch.no_grad():
            self.sampling_offsets.bias = nn.Parameter(grid_init.reshape(-1))
        constant_(self.attention_weights.weight.data, 0.0)
        constant_(self.attention_weights.bias.data, 0.0)
        xavier_uniform_(self.value_proj.weight.data)
        constant_(self.value_proj.bias.data, 0.0)
        xavier_uniform_(self.output_proj.weight.data)
        constant_(self.output_proj.bias.data, 0.0)

    def forward(self, query, refer_bbox, value, value_shapes, value_mask=None):
        bs, len_q = query.shape[:2]
        len_v = value.shape[1]
        assert sum(s[0] * s[1] for s in value_shapes) == len_v
        assert len(value_shapes) == self.n_levels

        value = self.value_proj(value)
        if value_mask is not None:
            value = value.masked_fill(value_mask[..., None], 0.0)
        head_dim = self.d_model // self.n_heads
        value = value.view(bs, len_v, self.n_heads, head_dim)

        sampling_offsets = self.sampling_offsets(query).view(bs, len_q, self.n_heads, self.total_points, 2)
        attention_weights = self.attention_weights(query).view(bs, len_q, self.n_heads, self.total_points)
        attention_weights = F.softmax(attention_weights, -1)

        if refer_bbox.shape[-1] == 4:
            ref_xy = refer_bbox[:, :, 0, :2]
            ref_wh = refer_bbox[:, :, 0, 2:]
        elif refer_bbox.shape[-1] == 2:
            ref_xy = refer_bbox[:, :, 0, :2]
            ref_wh = None
        else:
            raise ValueError(f"Last dim of reference_points must be 2 or 4, got {refer_bbox.shape[-1]}")

        value_list = value.split([h * w for h, w in value_shapes], dim=1)
        offset_list = sampling_offsets.split(self.n_points_list, dim=3)
        grid_list = []

        with fp32_autocast_disabled(query):
            ref_xy_f = ref_xy.float()
            ref_wh_f = ref_wh.float() if ref_wh is not None else None
            for lvl, (h_l, w_l) in enumerate(value_shapes):
                k_l = self.n_points_list[lvl]
                off_l = offset_list[lvl].float()  # [bs, len_q, nh, k_l, 2]
                if ref_wh_f is not None:
                    r_min_w = self.min_grid_radius / float(w_l)
                    r_min_h = self.min_grid_radius / float(h_l)
                    eff_w = torch.hypot(ref_wh_f[..., 0], torch.full_like(ref_wh_f[..., 0], r_min_w))
                    eff_h = torch.hypot(ref_wh_f[..., 1], torch.full_like(ref_wh_f[..., 1], r_min_h))
                    eff_wh = torch.stack([eff_w, eff_h], dim=-1)  # [bs, len_q, 2]
                    loc_l = ref_xy_f[:, :, None, None, :] + off_l / float(k_l) * eff_wh[:, :, None, None, :] * 0.5
                else:
                    norm_l = torch.tensor([float(w_l), float(h_l)], device=query.device, dtype=torch.float32)
                    loc_l = ref_xy_f[:, :, None, None, :] + off_l / norm_l.view(1, 1, 1, 1, 2)

                grid_l = (2.0 * loc_l - 1.0).transpose(1, 2).flatten(0, 1)  # float32 [bs*nh, len_q, k_l, 2]
                grid_list.append(grid_l)

        sampled_list = []
        cpu_low_prec = (value.device.type == "cpu") and (value.dtype in (torch.float16, torch.bfloat16))
        for lvl, (h_l, w_l) in enumerate(value_shapes):
            val_l = value_list[lvl].flatten(2).transpose(1, 2).reshape(bs * self.n_heads, head_dim, h_l, w_l)
            if cpu_low_prec:
                # PyTorch <= 2.3 lacks CPU Half/BFloat16 `grid_sampler_2d_cpu`; upcast on CPU only
                samp_l = F.grid_sample(
                    val_l.float(), grid_list[lvl].float(), mode="bilinear", padding_mode="zeros", align_corners=False
                ).to(value.dtype)
            else:
                samp_l = F.grid_sample(
                    val_l, grid_list[lvl].to(val_l.dtype), mode="bilinear", padding_mode="zeros", align_corners=False
                )  # [bs*nh, head_dim, len_q, k_l]
            sampled_list.append(samp_l)

        sampled_all = torch.cat(sampled_list, dim=-1)  # [bs*nh, head_dim, len_q, total_points]
        attn_w = attention_weights.transpose(1, 2).reshape(
            bs * self.n_heads, 1, len_q, self.total_points
        ).to(sampled_all.dtype)
        output = (sampled_all * attn_w).sum(-1).view(bs, self.d_model, len_q).transpose(1, 2).contiguous()
        return self.output_proj(output)


class MRFDeformDecoderLayer(nn.Module):
    """Decoder layer replacing `MSDeformAttn` with `MRFMSDeformAttn`."""

    def __init__(
        self,
        d_model=256,
        n_heads=8,
        d_ffn=1024,
        dropout=0.0,
        act=nn.ReLU(),
        n_levels=3,
        n_points=4,
        level_points=(6, 4, 2),
        min_grid_radius=1.5,
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.cross_attn = MRFMSDeformAttn(
            d_model=d_model,
            n_levels=n_levels,
            n_heads=n_heads,
            n_points=n_points,
            level_points=level_points,
            min_grid_radius=min_grid_radius,
        )
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        self.linear1 = nn.Linear(d_model, d_ffn)
        self.act = act
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, tgt):
        tgt2 = self.linear2(self.dropout3(self.act(self.linear1(tgt))))
        return self.norm3(tgt + self.dropout4(tgt2))

    def forward(self, embed, refer_bbox, feats, shapes, padding_mask=None, attn_mask=None, query_pos=None):
        q = k = self.with_pos_embed(embed, query_pos)
        tgt = self.self_attn(
            q.transpose(0, 1), k.transpose(0, 1), embed.transpose(0, 1), attn_mask=attn_mask
        )[0].transpose(0, 1)
        embed = self.norm1(embed + self.dropout1(tgt))

        tgt = self.cross_attn(self.with_pos_embed(embed, query_pos), refer_bbox.unsqueeze(2), feats, shapes, padding_mask)
        embed = self.norm2(embed + self.dropout2(tgt))
        return self.forward_ffn(embed)


class MRFTransformerDecoder(nn.Module):
    """Deformable decoder feeding 6D log-scale positional coordinates `[cx, cy, w, h, log(w)/5, log(h)/5]`."""

    def __init__(self, hidden_dim, decoder_layer, num_layers, eval_idx=-1):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.eval_idx = eval_idx if eval_idx >= 0 else num_layers + eval_idx

    @staticmethod
    def _encode_pos_6d(refer_bbox: torch.Tensor) -> torch.Tensor:
        with fp32_autocast_disabled(refer_bbox):
            r = refer_bbox.float()
            log_wh = torch.log(r[..., 2:].clamp(min=1e-4)) / 5.0
            pos_6d = torch.cat([r, log_wh], dim=-1)
        return pos_6d.to(refer_bbox.dtype)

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
        last_refined_bbox = None
        refer_bbox = refer_bbox.sigmoid()
        for i, layer in enumerate(self.layers):
            pos_feat = pos_mlp(self._encode_pos_6d(refer_bbox))
            output = layer(output, refer_bbox, feats, shapes, padding_mask, attn_mask, pos_feat)

            bbox = bbox_head[i](output)
            refined_bbox = torch.sigmoid(bbox + inverse_sigmoid(refer_bbox))

            if self.training:
                dec_cls.append(score_head[i](output))
                if i == 0:
                    dec_bboxes.append(refined_bbox)
                else:
                    dec_bboxes.append(torch.sigmoid(bbox + inverse_sigmoid(last_refined_bbox)))
            elif i == self.eval_idx:
                dec_cls.append(score_head[i](output))
                dec_bboxes.append(refined_bbox)
                break

            last_refined_bbox = refined_bbox
            refer_bbox = refined_bbox.detach() if self.training else refined_bbox

        return torch.stack(dec_bboxes), torch.stack(dec_cls)


class MRFDeformDecoder(RTDETRDecoder):
    """
    RT-DETR Decoder with calibrated micro anchors (`grid_size=0.02`), `MRFMSDeformAttn`,
    and 6D log-scale query positional encoding.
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
        anchor_grid_size=0.02,
        level_points=(6, 4, 2),
        min_grid_radius=1.5,
    ):
        self.anchor_grid_size = float(anchor_grid_size)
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
        decoder_layer = MRFDeformDecoderLayer(
            d_model=hd,
            n_heads=nh,
            d_ffn=d_ffn,
            dropout=dropout,
            act=act,
            n_levels=self.nl,
            n_points=ndp,
            level_points=level_points,
            min_grid_radius=min_grid_radius,
        )
        self.decoder = MRFTransformerDecoder(hd, decoder_layer, ndl, eval_idx=eval_idx)
        self.query_pos_head = MLP(6, 2 * hd, hd, num_layers=2)
        xavier_uniform_(self.query_pos_head.layers[0].weight)
        xavier_uniform_(self.query_pos_head.layers[1].weight)

    def _generate_anchors(self, shapes, grid_size=None, dtype=torch.float32, device="cpu", eps=1e-2):
        gs = self.anchor_grid_size if grid_size is None else float(grid_size)
        anchors = []
        for i, (h, w) in enumerate(shapes):
            sy = torch.arange(end=h, dtype=dtype, device=device)
            sx = torch.arange(end=w, dtype=dtype, device=device)
            grid_y, grid_x = torch.meshgrid(sy, sx, indexing="ij") if TORCH_1_10 else torch.meshgrid(sy, sx)
            grid_xy = torch.stack([grid_x, grid_y], -1)
            valid_wh = torch.tensor([w, h], dtype=dtype, device=device)
            grid_xy = (grid_xy.unsqueeze(0) + 0.5) / valid_wh
            wh = torch.ones_like(grid_xy, dtype=dtype, device=device) * gs * (2.0 ** i)
            anchors.append(torch.cat([grid_xy, wh], -1).view(-1, h * w, 4))
        anchors = torch.cat(anchors, 1)
        valid_mask = ((anchors > eps) * (anchors < 1 - eps)).all(-1, keepdim=True)
        anchors = torch.log(anchors / (1 - anchors))
        anchors = anchors.masked_fill(~valid_mask, float("inf"))
        return anchors, valid_mask


__all__ = [
    "MRFMSDeformAttn",
    "MRFDeformDecoderLayer",
    "MRFTransformerDecoder",
    "MRFDeformDecoder",
]
