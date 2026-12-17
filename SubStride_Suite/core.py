"""SSG-DETR (Sub-Stride Geometry DETR): three switchable mechanisms on native RT-DETR-R18, 640 input only.

Diagnosis (reports/substride_redesign_zh.md): for targets below ~16 px the box-proportional deformable
sampling of RT-DETR collapses inside one stride-8 cell, decoder layers 1-2 stop improving those boxes, and the
geometry needed to correct them is present in the 640 input but not in R18's frozen stride-4/8 features.

A  backbone  PixelPolyphaseTap. The 640 input is folded losslessly to stride 4 (pixel-unshuffle keeps all
             16 phases of every 4x4 block as channels) and projected by 1x1 + depthwise-separable 3x3 into a
             64-channel geometry map G (~0.2 GMACs). The main R18 path is not touched. Frozen-E0 probes show
             the needed geometry is already gone after R18's first three stem convolutions (stride 2).
             Off: G is R18's own stride-4 map (layer 4, after the max-pool).
B  neck      LaplacianFineLevel. The detail band of G: G minus its orthogonal projection onto signals that are
             constant on 2x2 blocks (2x2 mean, nearest reconstruction = Haar analysis/synthesis), i.e. exactly
             the part a stride-8 grid cannot hold. It is multiplied by a stride-8 gate predicted from the neck P3
             semantics (suppresses detail on background); a block-constant gate keeps the result in the detail
             subspace, so the fine level stays orthogonal to anything representable at stride 8.
             Off: the decoder reads G as it is.
C  decoder   Stride-aware sampling in every decoder layer.
             floor: the sampling footprint of level l is sqrt(wh^2 + (kappa * stride_l)^2) instead of wh. This
                    is a lower bound on the footprint SCALE only: the points are c + dp / N * footprint / 2, so
                    a fixed offset pattern (e.g. the native grid init) is never shrunk below kappa * stride, but
                    learned offsets dp -> 0 still collapse the points onto the centre. Actual coverage is
                    measured on trained weights by tools/diagnose.py (coverage.py).
             fine:  a fine-level branch next to the native cross-attention that samples the stride-4 map with
                    its own offsets and point weights, a per-head gate conditioned on the query, and a
                    zero-initialised output projection.

Equivalence: native parameters are bit-identical to E0 for the same seed; new modules come from their own
generator. With floor off, outputs and loss equal native R18 at initialization exactly (zero output projection).
"""

import contextlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.models.utils.ops import get_cdn_group
from ultralytics.nn.modules.head import RTDETRDecoder
from ultralytics.nn.modules.utils import inverse_sigmoid, multi_scale_deformable_attn_pytorch
from ultralytics.nn.tasks import RTDETRDetectionModel

FINE_SOURCES = {"s2": 4, "pixel": None}  # R18 layer index feeding the fine level (pixel: the model input)
DEFAULTS = dict(
    fine=None,  # None | "s2" (R18 stride-4 map, after max-pool) | "pixel" (A: polyphase tap of the input)
    band=False,  # B: Laplacian band + semantic gate (needs fine)
    floor=False,  # C-floor on the native levels (and on the fine level when present)
    kappa=1.0,  # footprint floor in strides of each level
    fine_points=4,  # sampling points per head on the fine level
    fine_ch=64,  # channels of the fine map
)
SMALL_PX, LARGE_PX = 16.0, 32.0  # query-size bins of the usage statistics (current box, input pixels)


def settings(cfg):
    cfg = dict(DEFAULTS, **(cfg or {}))
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown SSG keys {sorted(unknown)}")
    if cfg["fine"] not in (None, *FINE_SOURCES):
        raise ValueError(f"fine must be None or one of {list(FINE_SOURCES)}")
    if cfg["band"] and cfg["fine"] is None:
        raise ValueError("band needs a fine level")
    if not (cfg["fine"] or cfg["floor"]):
        raise ValueError("An SSG block must enable at least one mechanism; use the native YAML otherwise")
    if cfg["kappa"] <= 0 or cfg["fine_points"] < 1 or cfg["fine_ch"] < 8:
        raise ValueError("kappa must be > 0, fine_points >= 1, fine_ch >= 8")
    return cfg


def _fold_bn(seq):
    """Return `seq` with every Conv2d -> BatchNorm2d pair replaced by one fused Conv2d (idempotent)."""
    from ultralytics.utils.torch_utils import fuse_conv_and_bn

    mods, out, i = list(seq), [], 0
    while i < len(mods):
        if i + 1 < len(mods) and isinstance(mods[i], nn.Conv2d) and isinstance(mods[i + 1], nn.BatchNorm2d):
            out.append(fuse_conv_and_bn(mods[i], mods[i + 1]))
            i += 2
        else:
            out.append(mods[i])
            i += 1
    return nn.Sequential(*out)


class PixelPolyphaseTap(nn.Module):
    """A: lossless stride-1 -> stride-4 fold of the input (all 16 phases kept), then a light projection."""

    def __init__(self, c_out=64, factor=4):
        super().__init__()
        c_in = 3 * factor * factor
        self.fold = nn.PixelUnshuffle(factor)
        self.mix = nn.Sequential(nn.Conv2d(c_in, c_out, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))
        self.local = nn.Sequential(nn.Conv2d(c_out, c_out, 3, 1, 1, groups=c_out, bias=False),
                                   nn.Conv2d(c_out, c_out, 1, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        return self.local(self.mix(self.fold(x)))

    def switch_to_deploy(self):
        """Fold the BatchNorms into the convolutions (called by model.fuse(); exact up to rounding)."""
        self.mix = _fold_bn(self.mix)
        self.local = _fold_bn(self.local)


class LaplacianFineLevel(nn.Module):
    """B: keep only the part of G that the stride-8 level cannot represent, gated by the neck P3 semantics."""

    def __init__(self, c_f=64, c_sem=256):
        super().__init__()
        self.sem = nn.Sequential(nn.Conv2d(c_sem, c_f, 1, bias=False), nn.BatchNorm2d(c_f))

    def forward(self, g, p3):
        b, c, H, W = g.shape
        if H % 2 or W % 2 or tuple(p3.shape[-2:]) != (H // 2, W // 2):
            raise ValueError(f"Fine map {tuple(g.shape[-2:])} must be twice the P3 grid {tuple(p3.shape[-2:])}")
        g6 = g.view(b, c, H // 2, 2, W // 2, 2)
        detail = g6 - g6.mean((3, 5), keepdim=True)  # (I - P) G, P = projection onto 2x2-constant signals
        gate = torch.sigmoid(self.sem(p3)).view(b, c, H // 2, 1, W // 2, 1)
        return (detail * gate).view(b, c, H, W)

    def switch_to_deploy(self):
        self.sem = _fold_bn(self.sem)


class FineBranch(nn.Module):
    """C-fine: deformable sampling of the stride-4 map for one decoder layer (zero output at init)."""

    def __init__(self, d=256, n_heads=8, n_points=4, c_f=64, floor=False, kappa=1.0):
        super().__init__()
        self.d, self.nh, self.np, self.c_f = d, n_heads, n_points, c_f
        self.floor, self.kappa = bool(floor), float(kappa)
        # one projection of the query gives offsets | point weights | per-head gate
        self.split = (n_heads * n_points * 2, n_heads * n_points, n_heads)
        self.query_proj = nn.Linear(d, sum(self.split))
        self.value = nn.Parameter(torch.empty(n_heads, c_f, d // n_heads))
        self.out = nn.Linear(d, d)
        theta = torch.arange(n_heads, dtype=torch.float32) * (2.0 * math.pi / n_heads)
        grid = torch.stack([theta.cos(), theta.sin()], -1)
        grid = (grid / grid.abs().max(-1, keepdim=True)[0]).view(n_heads, 1, 2).repeat(1, n_points, 1)
        grid = grid * torch.arange(1, n_points + 1, dtype=torch.float32).view(1, n_points, 1)
        nn.init.zeros_(self.query_proj.weight)
        with torch.no_grad():  # offsets on the native grid pattern, uniform point weights, gate 0.5
            self.query_proj.bias.zero_()
            self.query_proj.bias[:self.split[0]].copy_(grid.view(-1))
        nn.init.xavier_uniform_(self.value.view(n_heads * c_f, d // n_heads))
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, query, refer, fmap, keep=False):
        bs, nq, _ = query.shape
        H, W = fmap.shape[-2:]
        off, aw, g = self.query_proj(query).split(self.split, -1)
        p = F.softmax(aw.view(bs, nq, self.nh, self.np), -1)
        g = torch.sigmoid(g)
        aw = p * g.unsqueeze(-1)  # the per-head gate scales that head's point weights (same as gating its output)
        wh = refer[..., 2:].view(bs, nq, 1, 1, 2)
        if self.floor:
            wh = (wh * wh + _cell2(self, ((H, W),), wh).view(1, 1, 1, 1, 2)).sqrt()
        # grid = 2 * (centre + off / np * wh * 0.5) - 1, in one fused multiply-add
        grid = torch.addcmul(refer[..., :2].view(bs, nq, 1, 1, 2) * 2 - 1, off.view(bs, nq, self.nh, self.np, 2), wh,
                             value=1.0 / self.np)
        s = F.grid_sample(fmap, grid.view(bs, nq, self.nh * self.np, 2), mode="bilinear",
                          padding_mode="zeros", align_corners=False)  # bs, c_f, nq, nh*np
        s = (s.view(bs, self.c_f, nq, self.nh, self.np) * aw.unsqueeze(1)).sum(-1)  # bs, c_f, nq, nh
        v = torch.einsum("bcqh,hcd->bqhd", s, self.value)  # per-head value projection
        sampled = (((grid + 1) * 0.5).detach(), p.detach()) if keep else None
        return self.out(v.reshape(bs, nq, self.d)), g, sampled

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("ssg_cell_cache", None)
        return state


def _cell2(module, shapes, ref):
    """(kappa / W)^2, (kappa / H)^2 per level in normalized units, built once per grid/device/dtype (no copy in
    the forward). Cached on the module, never saved."""
    key = (tuple((int(h), int(w)) for h, w in shapes), ref.device, ref.dtype)
    cache = module.__dict__.setdefault("ssg_cell_cache", {})
    if key not in cache:
        k = module.kappa if hasattr(module, "kappa") else module.ssg_cfg["kappa"]
        cache[key] = torch.tensor([[(k / w) ** 2, (k / h) ** 2] for h, w in key[0]], dtype=ref.dtype, device=ref.device)
    return cache[key]


def new_stats():
    return dict(forwards=0, small=0, large=0, gate_small=0.0, gate_large=0.0, ratio_small=0.0, ratio_large=0.0)


class SSGDecoder(RTDETRDecoder):
    """RTDETRDecoder with the SSG mechanisms. Inputs: [P3, P4, P5] (+ fine source when a fine level is used)."""

    def forward(self, x, batch=None):
        cfg = self.ssg_cfg
        xs = x[:3]
        feats, shapes = self._get_encoder_input(xs)
        dn_embed, dn_bbox, attn_mask, dn_meta = get_cdn_group(
            batch, self.nc, self.num_queries, self.denoising_class_embed.weight, self.num_denoising,
            self.label_noise_ratio, self.box_noise_scale, self.training)
        embed, refer_bbox, enc_bboxes, enc_scores = self._get_decoder_input(feats, shapes, dn_embed, dn_bbox)
        fine = None
        if cfg["fine"] is not None:
            if cfg["fine"] == "pixel":
                pixels, self.ssg_pixels = self.ssg_pixels, None
                if pixels is None:
                    raise RuntimeError("SSG pixel tap called without the model input (use SSGModel.predict)")
                fine = self.ssg_tap(pixels)
            else:
                fine = x[3]
            if cfg["band"]:
                fine = self.ssg_band(fine, xs[0])
        dec_bboxes, dec_scores = self._decode(embed, refer_bbox, feats, shapes, attn_mask, fine)
        x = dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta
        if self.training:
            return x
        y = torch.cat((dec_bboxes.squeeze(0), dec_scores.squeeze(0).sigmoid()), -1)
        return y if self.export else (y, x)

    def _decode(self, embed, refer_bbox, feats, shapes, attn_mask, fine):
        # DeformableTransformerDecoder.forward with the SSG layer forward.
        dec = self.decoder
        trace = getattr(self, "ssg_trace", None)
        output, dec_bboxes, dec_cls, last_refined_bbox = embed, [], [], None
        refer_bbox = refer_bbox.sigmoid()
        if trace is not None:
            trace.append(dict(layer=-1, box=refer_bbox.detach()))
        for i, layer in enumerate(dec.layers):
            output = self._layer(i, layer, output, refer_bbox, feats, shapes, attn_mask,
                                 self.query_pos_head(refer_bbox), fine, last=i == dec.eval_idx)
            bbox = self.dec_bbox_head[i](output)
            refined_bbox = torch.sigmoid(bbox + inverse_sigmoid(refer_bbox))
            if trace is not None:
                trace.append(dict(layer=i, box=refined_bbox.detach(), score=self.dec_score_head[i](output).detach()))
            if self.training:
                dec_cls.append(self.dec_score_head[i](output))
                if i == 0:
                    dec_bboxes.append(refined_bbox)
                else:
                    dec_bboxes.append(torch.sigmoid(bbox + inverse_sigmoid(last_refined_bbox)))
            elif i == dec.eval_idx:
                dec_cls.append(self.dec_score_head[i](output))
                dec_bboxes.append(refined_bbox)
                break
            last_refined_bbox = refined_bbox
            refer_bbox = refined_bbox.detach() if self.training else refined_bbox
        return torch.stack(dec_bboxes), torch.stack(dec_cls)

    def _layer(self, i, layer, embed, refer_bbox, feats, shapes, attn_mask, pos, fine, last):
        # DeformableTransformerDecoderLayer.forward, cross-attention replaced by the stride-aware version.
        q = k = layer.with_pos_embed(embed, pos)
        tgt = layer.self_attn(q.transpose(0, 1), k.transpose(0, 1), embed.transpose(0, 1),
                              attn_mask=attn_mask)[0].transpose(0, 1)
        embed = layer.norm1(embed + layer.dropout1(tgt))
        query = layer.with_pos_embed(embed, pos)
        tgt = self._cross(layer.cross_attn, query, refer_bbox, feats, shapes, last)
        if fine is not None:
            trace = getattr(self, "ssg_trace", None)
            keep = trace is not None and last
            extra, gate, sampled = self.ssg_fine[i](query, refer_bbox, fine, keep)
            if last and not self.training:
                self._usage(refer_bbox, gate, extra, tgt)
            if keep:
                ratio = extra.norm(dim=-1) / tgt.norm(dim=-1).clamp_min(1e-6)
                trace.append(dict(layer="fine", loc=sampled[0], aw=sampled[1], gate=gate.detach(),
                                  ratio=ratio.detach(), shape=tuple(fine.shape[-2:])))
            tgt = tgt + extra
        embed = layer.norm2(embed + layer.dropout2(tgt))
        return layer.forward_ffn(embed)

    def _cross(self, attn, query, refer_bbox, value, shapes, last):
        # MSDeformAttn.forward for 4-d reference boxes, with the optional footprint floor.
        bs, len_q = query.shape[:2]
        value = attn.value_proj(value).view(bs, value.shape[1], attn.n_heads, attn.d_model // attn.n_heads)
        offsets = attn.sampling_offsets(query).view(bs, len_q, attn.n_heads, attn.n_levels, attn.n_points, 2)
        aw = attn.attention_weights(query).view(bs, len_q, attn.n_heads, attn.n_levels * attn.n_points)
        aw = F.softmax(aw, -1).view(bs, len_q, attn.n_heads, attn.n_levels, attn.n_points)
        rb = refer_bbox.unsqueeze(2)  # bs, nq, 1, 4 as in the native layer
        wh = rb[:, :, None, :, None, 2:]  # bs, nq, 1, 1, 1, 2
        if self.ssg_cfg["floor"]:
            wh = (wh * wh + _cell2(self, shapes, wh).view(1, 1, 1, len(shapes), 1, 2)).sqrt()
        loc = rb[:, :, None, :, None, :2] + offsets / attn.n_points * wh * 0.5
        trace = getattr(self, "ssg_trace", None)
        if trace is not None and last:
            trace.append(dict(layer="sampling", loc=loc.detach(), aw=aw.detach()))
        return attn.output_proj(multi_scale_deformable_attn_pytorch(value, shapes, loc, aw))

    @torch.no_grad()
    def _usage(self, refer_bbox, gate, extra, tgt):
        # accumulated as device tensors: no GPU->CPU synchronisation in the forward (take_stats converts)
        s = torch.sqrt(refer_bbox[..., 2] * refer_bbox[..., 3]) * self.ssg_imgsz
        ratio = extra.norm(dim=-1) / tgt.norm(dim=-1).clamp_min(1e-6)
        g = gate.mean(-1)
        st = self.ssg_stats
        st["forwards"] += 1
        for key, sel in (("small", s < SMALL_PX), ("large", s >= LARGE_PX)):
            m = sel.to(g.dtype)
            st[key] = st[key] + m.sum()
            st[f"gate_{key}"] = st[f"gate_{key}"] + (g * m).sum()
            st[f"ratio_{key}"] = st[f"ratio_{key}"] + (ratio * m).sum()

    def __getstate__(self):
        # checkpoints and EMA copies never carry counters, a held input or a trace
        state = dict(self.__dict__)
        state.update(ssg_stats=new_stats(), ssg_pixels=None)
        state.pop("ssg_trace", None)
        state.pop("ssg_cell_cache", None)
        return state


def trace_mode(model, imgsz=640):
    """Let a native R18 checkpoint run through the SSG code path (no new modules, outputs unchanged) so that
    the diagnostics can trace it. Returns the head."""
    head = model.model[-1]
    if type(head) is RTDETRDecoder:
        head.__class__ = SSGDecoder
        head.ssg_cfg = dict(DEFAULTS)
        head.ssg_imgsz = int(imgsz)
        head.ssg_stats = new_stats()
        head.ssg_pixels = None
    elif not isinstance(head, SSGDecoder):
        raise TypeError(type(head).__name__)
    return head


@contextlib.contextmanager
def isolated_rng(seed):
    """Build new modules from a private CPU stream and leave every global generator exactly as found.

    torch.manual_seed() also reseeds CUDA (or, before CUDA is initialised, replaces the CUDA seed that
    init_seeds() queued), and fork_rng(devices=[]) restores only the CPU. The denoising groups draw their box and
    label noise on the GPU, so that combination gave the SSG runs a different noise stream from S0/S7 (the
    S0-S7 runs of c672a8f). Here only the CPU default generator is seeded (all modules are built on the CPU);
    CUDA generators are saved and restored when CUDA is already initialised and are never touched otherwise.
    The CPU draws, and therefore the new-module initial values, are the same as before the fix.
    """
    cuda = torch.cuda.is_available() and torch.cuda.is_initialized()
    devices = list(range(torch.cuda.device_count())) if cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(int(seed))
        yield


def attach(model, cfg, seed=0, imgsz=640):
    """Turn a native RT-DETR-R18 into SSG-DETR in place. Native parameters stay untouched."""
    cfg = settings(cfg)
    head = model.model[-1]
    if type(head) is not RTDETRDecoder or type(model) is not RTDETRDetectionModel:
        raise TypeError(f"Expected a native RT-DETR model, got {type(model).__name__}/{type(head).__name__}")
    if list(head.f) != [19, 22, 25] or head.nl != 3:
        raise ValueError(f"Expected the native R18 head wiring, got {head.f}")
    native = {k: v.clone() for k, v in model.state_dict().items()}
    with isolated_rng(20_000 + int(seed)):
        new = {}
        if cfg["fine"] == "pixel":
            new["ssg_tap"] = PixelPolyphaseTap(cfg["fine_ch"])
        if cfg["band"]:
            new["ssg_band"] = LaplacianFineLevel(cfg["fine_ch"], head.hidden_dim)
        if cfg["fine"] is not None:
            new["ssg_fine"] = nn.ModuleList(
                FineBranch(head.hidden_dim, head.decoder.layers[0].cross_attn.n_heads, cfg["fine_points"],
                           cfg["fine_ch"], cfg["floor"], cfg["kappa"]) for _ in head.decoder.layers)
    head.__class__ = SSGDecoder
    for k, v in new.items():
        setattr(head, k, v)
    head.ssg_cfg = cfg
    head.ssg_imgsz = int(imgsz)
    head.ssg_stats = new_stats()
    head.ssg_pixels = None
    if cfg["fine"] == "s2":
        src = FINE_SOURCES["s2"]
        head.f = [19, 22, 25, src]
        model.save = sorted(set(model.save) | {src})
    if cfg["fine"] == "pixel":
        model.__class__ = SSGModel
    state = model.state_dict()
    if any(not torch.equal(state[k], v) for k, v in native.items()):
        raise RuntimeError("attach() changed a native parameter")
    return cfg


class SSGModel(RTDETRDetectionModel):
    """RT-DETR model that hands its 640 input to the SSG head (for the pixel tap); nothing else changes."""

    def predict(self, x, profile=False, visualize=False, batch=None, augment=False):
        self.model[-1].ssg_pixels = x
        try:
            return super().predict(x, profile=profile, visualize=visualize, batch=batch, augment=augment)
        finally:
            self.model[-1].ssg_pixels = None


def ssg_heads(model):
    return [m for m in model.modules() if isinstance(m, SSGDecoder)]


def take_stats(*models):
    total = new_stats()
    for model in models:
        if model is None:
            continue
        for h in ssg_heads(model):
            for k in total:
                total[k] += float(h.ssg_stats[k]) if k != "forwards" else h.ssg_stats[k]
            h.ssg_stats = new_stats()
    return total


def summarize_stats(st):
    out = dict(forwards=st["forwards"])
    for key in ("small", "large"):
        n = st[key]
        out[f"gate_{key}"] = st[f"gate_{key}"] / n if n else None
        out[f"fine_ratio_{key}"] = st[f"ratio_{key}"] / n if n else None
    return out


def new_params(model):
    head = model.model[-1]
    return sum(p.numel() for n, p in head.named_parameters() if n.startswith("ssg_"))
