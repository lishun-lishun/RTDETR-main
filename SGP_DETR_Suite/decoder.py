"""Innovation 3A: Boundary-Straddling Signed-Differential Deformable Decoder (BSD-Decoder)."""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import constant_, xavier_uniform_

from ultralytics.nn.modules.head import RTDETRDecoder
from ultralytics.nn.modules.transformer import MLP
from ultralytics.nn.modules.utils import _get_clones, inverse_sigmoid, multi_scale_deformable_attn_pytorch
from ultralytics.utils.tal import TORCH_1_10


def _decode_grid(
    q_all: torch.Tensor,
    ref_xy: torch.Tensor,
    ref_wh: torch.Tensor,
    s_term: torch.Tensor,
    cwh: torch.Tensor,
    fine_scale: torch.Tensor,
    half_normals: torch.Tensor,
    k_norm_6d: torch.Tensor,
    k_tan_6d: torch.Tensor,
    role_map_34: torch.Tensor,
    diff_mask_5d: torch.Tensor,
    diff_gain: torch.Tensor,
    n_levels: int,
    signed_diff: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pointwise grid & differential-weight decoder (shared between eager training and TorchScript inference)."""
    bs = q_all.shape[0]
    len_q = q_all.shape[1]
    dt = q_all.dtype
    rxy = ref_xy.to(dt)
    rwh = ref_wh.to(dt)

    s1 = 32 * n_levels
    s2 = 48 * n_levels
    s3 = 80 * n_levels
    s4 = 84 * n_levels

    sem_off = q_all[:, :, :s1].view(bs, len_q, 4, n_levels, 4, 2)
    sem_w = torch.softmax(q_all[:, :, s1:s2].view(bs, len_q, 4, n_levels * 4), dim=-1).view(bs, len_q, 4, n_levels, 4)
    fine_raw = q_all[:, :, s2:s3].view(bs, len_q, 4, n_levels, 4, 2)
    lvl_logits = q_all[:, :, s3:s4].view(bs, len_q, 4, n_levels)
    tail = q_all[:, :, s4:]

    # Scale by 64 inside sqrt to keep FP16 far above subnormal flush-to-zero threshold
    uwh = rwh * 64.0
    steps = (1.0 / 64.0) * torch.sqrt(cwh * (uwh * uwh).view(bs, len_q, 1, 1, 2) + s_term)

    sem_locs = rxy.view(bs, len_q, 1, 1, 1, 2) + sem_off * steps[:, :, 0].view(bs, len_q, 1, n_levels, 1, 2)
    edge_centers = rxy.unsqueeze(2) + half_normals * rwh.unsqueeze(2)
    base_off = (
        steps[:, :, 1].view(bs, len_q, 1, n_levels, 1, 2) * k_norm_6d
        + steps[:, :, 2].view(bs, len_q, 1, n_levels, 1, 2) * k_tan_6d
    )
    edge_locs = edge_centers.view(bs, len_q, 4, 1, 1, 2) + base_off + torch.tanh(fine_raw) * fine_scale
    sampling_locations = torch.clamp(torch.cat((sem_locs, edge_locs), dim=2), 0.0, 1.0)

    if signed_diff:
        pi = torch.softmax(lvl_logits, dim=-1).unsqueeze(-1)
        roles = torch.softmax(tail.view(bs, len_q, 4, n_levels, 3), dim=-1)
        gain4 = (diff_gain.to(dt).unsqueeze(-1) - 1.0) * diff_mask_5d + 1.0
        edge_w = torch.matmul(roles, role_map_34) * (pi * gain4)
    else:
        edge_w = torch.softmax(tail.view(bs, len_q, 4, n_levels * 4), dim=-1).view(bs, len_q, 4, n_levels, 4)

    attention_weights = torch.cat((sem_w, edge_w), dim=2)
    return sampling_locations, attention_weights


def _pos_input(refer_bbox: torch.Tensor) -> torch.Tensor:
    """Build 6D query positional input [cx, cy, w, h, log(w)/5, log(h)/5]."""
    return torch.cat((refer_bbox, torch.clamp_min(refer_bbox[:, :, 2:], 1e-4).log() * 0.2), dim=-1)


def _log_box_refine(base_ref: torch.Tensor, bbox: torch.Tensor, s_term: float, max_log_step: float) -> torch.Tensor:
    """Scale-equivariant stride-floored center update and bounded log-scale box refinement."""
    bref = base_ref.to(bbox.dtype)
    t = torch.tanh(bbox)
    wh_prev = torch.clamp_min(bref[:, :, 2:], 1e-4)
    u = wh_prev * 64.0
    step_xy = (1.0 / 64.0) * torch.sqrt(u * u + s_term)
    cx_cy = bref[:, :, :2] + t[:, :, :2] * step_xy
    wh = wh_prev * torch.exp(t[:, :, 2:] * max_log_step)
    return torch.clamp(torch.cat((cx_cy, wh), dim=-1), 1e-4, 1.0 - 1e-4)


# Inference-only TorchScript handles: never invoked when grad is enabled so GraphExecutor never builds save_for_backward nodes.
_jit_bsd_decode_grid = torch.jit.script(_decode_grid)
_jit_pos_input = torch.jit.script(_pos_input)
_jit_log_box_refine = torch.jit.script(_log_box_refine)


class BSDMSDeformAttn(nn.Module):
    """Single-call 96-point attention: 4 semantic heads + 4 cardinal boundary-straddling differential heads.

    Heads 0..3 perform standard stride-floored deformable attention.
    Heads 4..7 specialize on Left, Right, Top, Bottom edges with stride-floored
    straddling gauges and antisymmetric signed contrast (V_in - V_out), breaking
    bilinear convex-sum collapse (Theorem 1) without extra grid_sample calls.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_levels: int = 3,
        n_heads: int = 8,
        n_points: int = 4,
        signed_diff: bool = True,
    ):
        super().__init__()
        if n_heads != 8:
            raise ValueError(f"BSDMSDeformAttn requires n_heads=8, got {n_heads}")
        if n_points != 4:
            raise ValueError(f"BSDMSDeformAttn requires n_points=4, got {n_points}")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")

        self.d_model = int(d_model)
        self.n_levels = int(n_levels)
        self.n_heads = int(n_heads)
        self.n_points = int(n_points)
        self.signed_diff = bool(signed_diff)

        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)

        # Fused single query projection: [sem_off(32L), sem_w(16L), fine_off(32L), lvl_logits(4L), tail(12L or 16L)]
        q_out_dim = (84 + (12 if self.signed_diff else 16)) * self.n_levels
        self.query_proj = nn.Linear(d_model, q_out_dim)
        if self.signed_diff:
            self.diff_gain = nn.Parameter(torch.ones(1, 1, 4, 1))
        else:
            self.register_buffer("_dummy_gain", torch.ones(1, 1, 4, 1), persistent=False)

        self.register_buffer(
            "cardinal_normals",
            torch.tensor([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "cardinal_tangents",
            torch.tensor([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]], dtype=torch.float32),
            persistent=False,
        )
        self._shape_cache: Dict[tuple, tuple] = {}
        self._reset_parameters()

    @property
    def sem_offsets_bias_view(self) -> torch.Tensor:
        return self.query_proj.bias[: 32 * self.n_levels]

    @property
    def sem_attn_weights_bias_view(self) -> torch.Tensor:
        L = self.n_levels
        return self.query_proj.bias[32 * L : 48 * L]

    @property
    def edge_fine_offsets_bias_view(self) -> torch.Tensor:
        L = self.n_levels
        return self.query_proj.bias[48 * L : 80 * L]

    @property
    def edge_level_logits_bias_view(self) -> torch.Tensor:
        L = self.n_levels
        return self.query_proj.bias[80 * L : 84 * L]

    @property
    def edge_role_logits_bias_view(self) -> torch.Tensor:
        if not self.signed_diff:
            raise AttributeError("edge_role_logits_bias_view is only available when signed_diff=True")
        return self.query_proj.bias[84 * self.n_levels :]

    def _apply(self, fn):
        self._shape_cache.clear()
        return super()._apply(fn)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_shape_cache"] = {}
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._shape_cache = {}

    def _reset_parameters(self) -> None:
        xavier_uniform_(self.value_proj.weight.data)
        constant_(self.value_proj.bias.data, 0.0)
        xavier_uniform_(self.output_proj.weight.data)
        constant_(self.output_proj.bias.data, 0.0)

        constant_(self.query_proj.weight.data, 0.0)
        constant_(self.query_proj.bias.data, 0.0)

        # Standard radial grid init for Heads 0..3
        thetas = torch.arange(4, dtype=torch.float32) * (2.0 * math.pi / 4.0)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init / grid_init.abs().max(-1, keepdim=True)[0]).view(4, 1, 1, 2).repeat(
            1, self.n_levels, self.n_points, 1
        )
        for p in range(self.n_points):
            grid_init[:, :, p, :] *= p + 1

        lvl_bias = torch.zeros(self.n_levels, dtype=torch.float32)
        if self.n_levels >= 1:
            lvl_bias[0] = 1.5
        if self.n_levels >= 3:
            lvl_bias[-1] = -1.0

        with torch.no_grad():
            self.sem_offsets_bias_view.copy_(grid_init.reshape(-1))
            self.edge_level_logits_bias_view.copy_(lvl_bias.repeat(4))

    def _get_shape_tensors(self, value_shapes: list, dtype: torch.dtype, device: torch.device) -> tuple:
        key = (tuple((int(h), int(w)) for h, w in value_shapes), dtype, device)
        cached = self._shape_cache.get(key)
        if cached is not None:
            return cached

        L = self.n_levels
        with torch.inference_mode(False), torch.no_grad():
            shw = torch.tensor(value_shapes, dtype=torch.float32, device=device)  # [L, 2]: (H, W)
            ms = 1.0 / shw.flip(-1).clamp_min(1.0)  # [L, 2]: (1/W_l, 1/H_l)
            us_sq = (ms * 64.0).square()
            cs = torch.tensor([0.015625, 0.5625, 0.25], device=device, dtype=torch.float32).view(3, 1, 1)
            cwh = torch.tensor([0.015625, 0.0625, 0.0625], device=device, dtype=torch.float32).view(1, 1, 3, 1, 1)

            cn = self.cardinal_normals.to(device=device, dtype=torch.float32)
            ct = self.cardinal_tangents.to(device=device, dtype=torch.float32)
            kn = torch.zeros(4, 4, 2, device=device, dtype=torch.float32)
            kn[:, 0, :] = -cn
            kn[:, 1, :] = cn
            kt = torch.zeros(4, 4, 2, device=device, dtype=torch.float32)
            kt[:, 3, :] = ct

            role_map = torch.tensor(
                [[1.0, -1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                device=device,
                dtype=dtype,
            )
            diff_mask = torch.tensor([1.0, 1.0, 0.0, 0.0], device=device, dtype=dtype).view(1, 1, 1, 1, 4)

            cached = (
                ms.to(dtype),
                (cs * us_sq.unsqueeze(0)).to(dtype).view(1, 1, 3, L, 2),
                cwh.to(dtype),
                (0.25 * ms).to(dtype).view(1, 1, 1, L, 1, 2),
                (0.5 * cn).to(dtype).view(1, 1, 4, 2),
                kn.to(dtype).view(1, 1, 4, 1, 4, 2),
                kt.to(dtype).view(1, 1, 4, 1, 4, 2),
                role_map,
                diff_mask,
            )
        self._shape_cache[key] = cached
        return cached

    def forward(
        self,
        query: torch.Tensor,
        refer_bbox: torch.Tensor,
        value: torch.Tensor,
        value_shapes: list,
        value_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bs, len_q = query.shape[:2]
        len_v = value.shape[1]
        assert sum(s[0] * s[1] for s in value_shapes) == len_v

        value = self.value_proj(value)
        if value_mask is not None:
            value = value.masked_fill(value_mask[..., None], 0.0)
        head_dim = self.d_model // self.n_heads
        value = value.view(bs, len_v, self.n_heads, head_dim)

        num_coords = refer_bbox.shape[-1]
        if num_coords not in (2, 4):
            raise ValueError(f"Last dim of reference_points must be 2 or 4, got {num_coords}")

        q_all = self.query_proj(query)
        ms, s_term, cwh, fine_scale, half_normals, kn6, kt6, role_map, diff_mask = self._get_shape_tensors(
            value_shapes, q_all.dtype, q_all.device
        )

        ref_xy = refer_bbox[:, :, 0, :2]
        if num_coords == 4:
            ref_wh = refer_bbox[:, :, 0, 2:]
        else:
            ref_wh = ms[0].view(1, 1, 2).expand(bs, len_q, 2)

        gain = self.diff_gain if self.signed_diff else self._dummy_gain
        grid_fn = _decode_grid if torch.is_grad_enabled() else _jit_bsd_decode_grid
        sampling_locations, attention_weights = grid_fn(
            q_all,
            ref_xy,
            ref_wh,
            s_term,
            cwh,
            fine_scale,
            half_normals,
            kn6,
            kt6,
            role_map,
            diff_mask,
            gain,
            self.n_levels,
            self.signed_diff,
        )

        cpu_half = (value.device.type == "cpu") and (value.dtype in (torch.float16, torch.bfloat16))
        if cpu_half:
            out = multi_scale_deformable_attn_pytorch(
                value.float(), value_shapes, sampling_locations.float(), attention_weights.float()
            ).to(value.dtype)
        else:
            out = multi_scale_deformable_attn_pytorch(
                value,
                value_shapes,
                sampling_locations.to(value.dtype),
                attention_weights.to(value.dtype),
            )
        return self.output_proj(out)


class BSDTransformerDecoderLayer(nn.Module):
    """Deformable Transformer Decoder layer using BSDMSDeformAttn."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        d_ffn: int = 1024,
        dropout: float = 0.0,
        act: nn.Module = nn.ReLU(),
        n_levels: int = 3,
        n_points: int = 4,
        signed_diff: bool = True,
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.cross_attn = BSDMSDeformAttn(
            d_model=d_model,
            n_levels=n_levels,
            n_heads=n_heads,
            n_points=n_points,
            signed_diff=signed_diff,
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
    def with_pos_embed(tensor: torch.Tensor, pos: Optional[torch.Tensor]) -> torch.Tensor:
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, tgt: torch.Tensor) -> torch.Tensor:
        tgt2 = self.linear2(self.dropout3(self.act(self.linear1(tgt))))
        tgt = tgt + self.dropout4(tgt2)
        return self.norm3(tgt)

    def forward(
        self,
        embed: torch.Tensor,
        refer_bbox: torch.Tensor,
        feats: torch.Tensor,
        shapes: list,
        padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        query_pos: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = k = self.with_pos_embed(embed, query_pos)
        tgt = self.self_attn(
            q.transpose(0, 1), k.transpose(0, 1), embed.transpose(0, 1), attn_mask=attn_mask
        )[0].transpose(0, 1)
        embed = self.norm1(embed + self.dropout1(tgt))

        tgt = self.cross_attn(
            self.with_pos_embed(embed, query_pos), refer_bbox.unsqueeze(2), feats, shapes, padding_mask
        )
        embed = self.norm2(embed + self.dropout2(tgt))
        return self.forward_ffn(embed)


class BSDTransformerDecoder(nn.Module):
    """Transformer Decoder with scale-equivariant log-space box refinement and 6D query pos input."""

    def __init__(
        self,
        hidden_dim: int,
        decoder_layer: nn.Module,
        num_layers: int,
        eval_idx: int = -1,
        log_box_refine: bool = True,
        stride_floor: float = 8.0 / 640.0,
        max_log_step: float = 0.7,
    ):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.eval_idx = eval_idx if eval_idx >= 0 else num_layers + eval_idx
        self.log_box_refine = bool(log_box_refine)
        self.stride_floor = float(stride_floor)
        self.max_log_step = float(max_log_step)

    @staticmethod
    def _encode_pos_input(refer_bbox: torch.Tensor) -> torch.Tensor:
        return _pos_input(refer_bbox)

    def forward(
        self,
        embed: torch.Tensor,
        refer_bbox: torch.Tensor,
        feats: torch.Tensor,
        shapes: list,
        bbox_head: nn.ModuleList,
        score_head: nn.ModuleList,
        pos_mlp: nn.Module,
        attn_mask: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ):
        output = embed
        dec_bboxes = []
        dec_cls = []
        last_refined_bbox = None
        refer_bbox = refer_bbox.sigmoid()
        s_term = float((self.stride_floor * 64.0) ** 2)
        grad_on = torch.is_grad_enabled()
        pos_fn = _pos_input if grad_on else _jit_pos_input
        refine_fn = _log_box_refine if grad_on else _jit_log_box_refine

        for i, layer in enumerate(self.layers):
            query_pos = pos_mlp(pos_fn(refer_bbox))
            output = layer(output, refer_bbox, feats, shapes, padding_mask, attn_mask, query_pos)

            bbox = bbox_head[i](output)
            if self.log_box_refine:
                base_ref = refer_bbox if (not self.training or i == 0) else last_refined_bbox
                refined_bbox = refine_fn(base_ref, bbox, s_term, self.max_log_step)
            else:
                refined_bbox = torch.sigmoid(bbox + inverse_sigmoid(refer_bbox))

            if self.training:
                dec_cls.append(score_head[i](output))
                if self.log_box_refine or i == 0:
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


class BSDDecoder(RTDETRDecoder):
    """Drop-in replacement for RTDETRDecoder with micro-anchor calibration, border mask fix,
    4 cardinal boundary-straddling differential heads, and scale-equivariant log-box refinement.
    """

    def __init__(
        self,
        nc: int = 80,
        ch=(256, 256, 256),
        hd: int = 256,
        nq: int = 300,
        ndp: int = 4,
        nh: int = 8,
        ndl: int = 3,
        opts: Optional[Dict] = None,
    ):
        self.opts = dict(opts) if opts else {}
        super().__init__(nc=nc, ch=ch, hd=hd, nq=nq, ndp=ndp, nh=nh, ndl=ndl)

        signed_diff = bool(self.opts.get("signed_diff", True))
        log_box_refine = bool(self.opts.get("log_box_refine", True))
        decoder_layer = BSDTransformerDecoderLayer(
            d_model=hd,
            n_heads=nh,
            d_ffn=1024,
            dropout=0.0,
            act=nn.ReLU(),
            n_levels=self.nl,
            n_points=ndp,
            signed_diff=signed_diff,
        )
        self.decoder = BSDTransformerDecoder(
            hidden_dim=hd,
            decoder_layer=decoder_layer,
            num_layers=ndl,
            eval_idx=-1,
            log_box_refine=log_box_refine,
        )
        # 6D query positional input: [cx, cy, w, h, log(w)/5, log(h)/5]
        self.query_pos_head = MLP(6, 2 * hd, hd, num_layers=2)
        xavier_uniform_(self.query_pos_head.layers[0].weight)
        xavier_uniform_(self.query_pos_head.layers[1].weight)
        self._anchor_cache: Dict[tuple, Tuple[torch.Tensor, torch.Tensor]] = {}

    def _apply(self, fn):
        if hasattr(self, "_anchor_cache"):
            self._anchor_cache.clear()
        return super()._apply(fn)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_anchor_cache"] = {}
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._anchor_cache = {}

    def _generate_anchors(self, shapes, grid_size=0.025, dtype=torch.float32, device="cpu", eps=1e-3):
        """Micro-anchor calibration (grid_size=0.025 => 16/32/64 px) and eps=1e-3 border recovery."""
        grid_size = float(self.opts.get("grid_size", grid_size))
        eps = float(self.opts.get("anchor_eps", eps))
        dev = torch.device(device) if not isinstance(device, torch.device) else device
        key = (tuple((int(h), int(w)) for h, w in shapes), dtype, dev, grid_size, eps)
        cached = self._anchor_cache.get(key)
        if cached is not None:
            return cached

        with torch.inference_mode(False), torch.no_grad():
            anchors = []
            for i, (h, w) in enumerate(shapes):
                sy = torch.arange(end=h, dtype=dtype, device=dev)
                sx = torch.arange(end=w, dtype=dtype, device=dev)
                grid_y, grid_x = torch.meshgrid(sy, sx, indexing="ij") if TORCH_1_10 else torch.meshgrid(sy, sx)
                grid_xy = torch.stack([grid_x, grid_y], -1)  # (h, w, 2)
                # Rectangular grid normalization: (width, height) matches (grid_x, grid_y)
                valid_wh = torch.tensor([w, h], dtype=dtype, device=dev)
                grid_xy = (grid_xy.unsqueeze(0) + 0.5) / valid_wh  # (1, h, w, 2)
                wh = torch.ones_like(grid_xy, dtype=dtype, device=dev) * grid_size * (2.0 ** i)
                anchors.append(torch.cat([grid_xy, wh], -1).view(-1, h * w, 4))

            anchors = torch.cat(anchors, 1)
            valid_mask = ((anchors > eps) * (anchors < 1.0 - eps)).all(-1, keepdim=True)
            anchors = torch.log(anchors / (1.0 - anchors))
            anchors = anchors.masked_fill(~valid_mask, float("inf"))
        self._anchor_cache[key] = (anchors, valid_mask)
        return anchors, valid_mask
