"""ZoomQuery: scale-gated original-resolution evidence for small decoder queries.

Before the last decoder layer, every query whose current box is small (sqrt(w*h) below tau in the 640
input) reads a 2x-context patch of the ORIGINAL frame at the box, encodes it with a small CNN and adds the
result to its content embedding. The last layer then refines box and score with that evidence.

Design rules
- The added projection is zero-initialized: at initialization the outputs and the loss equal native R18
  exactly, and the native parameters are bit-identical to E0 for the same seed.
- Gating, selection and patch positions use detached boxes; no random numbers are consumed.
- At most `max_queries` matching queries per image (highest current score among the gated ones) and, in
  training, `max_dn` denoising queries per image are zoomed. The same rule holds in training and inference.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.models.utils.ops import get_cdn_group
from ultralytics.nn.modules.head import RTDETRDecoder
from ultralytics.nn.modules.utils import inverse_sigmoid

SOURCES = ("native", "input")
DEFAULTS = dict(
    source="native",  # native: original frame; input: the 640 network input (control, no extra pixels)
    tau_px=12.0,  # gate centre on sqrt(w*h) of the current box in input pixels; None = ungated (all queries)
    temp_px=1.5,  # gate softness; g = sigmoid((tau - s) / temp)
    gate_min=0.05,  # queries with g below this are not zoomed at all
    max_queries=32,  # zoomed matching queries per image, highest current score first
    max_dn=96,  # zoomed denoising queries per image (training only)
    crop=40,  # patch resolution
    context=2.0,  # patch side = context * box side (per axis)
    min_ctx_px=12.0,  # minimum patch side in input pixels
    imgsz=640,
)


class _Context:
    """Evidence of the current batch, set right before a forward and consumed by it."""

    def __init__(self):
        self.value = None

    def set(self, images, T, scale):
        self.value = (images, T, float(scale))

    def clear(self):
        self.value = None

    def pop(self):
        v, self.value = self.value, None
        return v


CTX = _Context()


def settings(cfg):
    cfg = dict(DEFAULTS, **(cfg or {}))
    if cfg["source"] not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}")
    if cfg["tau_px"] is not None:
        cfg["tau_px"] = float(cfg["tau_px"])
    for k in ("temp_px", "gate_min", "context", "min_ctx_px"):
        cfg[k] = float(cfg[k])
    for k in ("max_queries", "max_dn", "crop", "imgsz"):
        cfg[k] = int(cfg[k])
    if cfg["max_queries"] < 1 or cfg["crop"] % 8:
        raise ValueError(cfg)
    return cfg


def windows(boxes, cfg):
    """Normalized xywh boxes -> xyxy patch windows in input pixels."""
    s = cfg["imgsz"]
    c = boxes[..., :2] * s
    wh = (boxes[..., 2:] * s * cfg["context"]).clamp(min=cfg["min_ctx_px"])
    return torch.cat([c - wh / 2, c + wh / 2], -1)


def sample_patches(image, Tinv, win, size, scale=1.0, sub=2):
    """Bilinear patches with sub x sub supersampling (like roi_align with sampling_ratio=sub).

    image (3,H,W) source frame; Tinv (3,3) maps input pixels -> source pixels; win (N,4) xyxy input pixels.
    Returns (N,3,size,size) in [0,1].
    """
    n = len(win)
    if n == 0:
        return image.new_zeros((0, 3, size, size), dtype=torch.float32)
    S = size * sub
    t = (torch.arange(S, device=win.device, dtype=torch.float32) + 0.5) / S
    x = win[:, 0:1] + t * (win[:, 2:3] - win[:, 0:1])  # N,S
    y = win[:, 1:2] + t * (win[:, 3:4] - win[:, 1:2])
    X, Y = x[:, None, :].expand(n, S, S), y[:, :, None].expand(n, S, S)
    P = torch.stack([X, Y, torch.ones_like(X)], -1) @ Tinv.T.float()  # N,S,S,3 source pixels
    px, py = P[..., 0] / P[..., 2], P[..., 1] / P[..., 2]
    H, W = image.shape[-2:]
    grid = torch.stack([px / W * 2 - 1, py / H * 2 - 1], -1).reshape(1, n * S, S, 2)
    src = image.float()[None] / scale
    out = F.grid_sample(src, grid, mode="bilinear", padding_mode="zeros", align_corners=False)  # 1,3,n*S,S
    out = out.view(3, n, S, S).transpose(0, 1)
    return F.avg_pool2d(out, sub)


class ZoomEncoder(nn.Module):
    """Patch (3,crop,crop) + 4 geometry scalars -> a delta for the query content (zero-initialized)."""

    def __init__(self, hd, crop=40, width=128):
        super().__init__()

        def block(ci, co, s):
            return nn.Sequential(nn.Conv2d(ci, co, 3, s, 1, bias=False), nn.GroupNorm(8, co), nn.ReLU(inplace=True))

        self.cnn = nn.Sequential(block(3, 24, 1), block(24, 48, 2), block(48, 96, 2), block(96, width, 2))
        flat = width * (crop // 8) ** 2
        self.mlp = nn.Sequential(nn.Linear(flat + 4, 256), nn.ReLU(inplace=True), nn.Linear(256, hd))
        self.proj = nn.Linear(hd, hd)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, patches, geom):
        f = self.cnn(patches * 2.0 - 1.0).flatten(1)
        return self.proj(F.relu(self.mlp(torch.cat([f, geom], 1))))


class ZoomDecoder(RTDETRDecoder):
    """RTDETRDecoder whose last layer sees original-resolution patches of small queries."""

    def forward(self, x, batch=None):
        feats, shapes = self._get_encoder_input(x)
        dn_embed, dn_bbox, attn_mask, dn_meta = get_cdn_group(
            batch, self.nc, self.num_queries, self.denoising_class_embed.weight, self.num_denoising,
            self.label_noise_ratio, self.box_noise_scale, self.training)
        embed, refer_bbox, enc_bboxes, enc_scores = self._get_decoder_input(feats, shapes, dn_embed, dn_bbox)
        n_dn = dn_meta["dn_num_split"][0] if (self.training and dn_meta is not None) else 0
        dec_bboxes, dec_scores = self._decode(embed, refer_bbox, feats, shapes, attn_mask, n_dn)
        x = dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta
        if self.training:
            return x
        y = torch.cat((dec_bboxes.squeeze(0), dec_scores.squeeze(0).sigmoid()), -1)
        return y if self.export else (y, x)

    def _decode(self, embed, refer_bbox, feats, shapes, attn_mask, n_dn):
        # DeformableTransformerDecoder.forward with the zoom injection before layer `zq_layer`.
        dec = self.decoder
        ctx = CTX.pop()
        output, dec_bboxes, dec_cls, last_refined_bbox = embed, [], [], None
        refer_bbox = refer_bbox.sigmoid()
        for i, layer in enumerate(dec.layers):
            if i == self.zq_layer:
                output = output + self._zoom(output, refer_bbox, ctx, n_dn, i)
            output = layer(output, refer_bbox, feats, shapes, None, attn_mask, self.query_pos_head(refer_bbox))
            bbox = self.dec_bbox_head[i](output)
            refined_bbox = torch.sigmoid(bbox + inverse_sigmoid(refer_bbox))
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

    # ------------------------------------------------------------------ zoom
    def select(self, output, refer, n_dn, i):
        """Gate (bs,nq) and selection mask (bs,nq) for the queries entering layer i."""
        cfg = self.zq_cfg
        boxes = refer.detach()
        s = torch.sqrt((boxes[..., 2] * boxes[..., 3]).clamp(min=0)) * cfg["imgsz"]
        if cfg["tau_px"] is None:
            gate = torch.ones_like(s)
        else:
            gate = torch.sigmoid((cfg["tau_px"] - s) / cfg["temp_px"])
        cand = gate >= cfg["gate_min"]
        with torch.no_grad():
            score = self.dec_score_head[i - 1](output.detach()).sigmoid().max(-1).values
        sel = torch.zeros_like(cand)
        nq = s.shape[1] - n_dn
        key = torch.where(cand[:, n_dn:], score[:, n_dn:], torch.full_like(score[:, n_dn:], -1.0))
        k = min(cfg["max_queries"], nq)
        top = key.topk(k, dim=1)
        sel[:, n_dn:].scatter_(1, top.indices, top.values > -0.5)
        if n_dn:
            dn = cand[:, :n_dn]
            sel[:, :n_dn] = dn & (dn.long().cumsum(1) <= cfg["max_dn"])
        return gate, sel

    def _zoom(self, output, refer, ctx, n_dn, i):
        st = self.zq_stats
        st["forwards"] += 1
        bs = output.shape[0]
        if ctx is None or len(ctx[0]) != bs:
            st["skipped"] += 1
            return torch.zeros_like(output)
        images, T, scale = ctx
        gate, sel = self.select(output, refer, n_dn, i)
        b_idx, q_idx = torch.nonzero(sel, as_tuple=True)
        delta = torch.zeros_like(output)
        if len(b_idx) == 0:
            return delta
        cfg = self.zq_cfg
        boxes = refer.detach()[b_idx, q_idx]
        win = windows(boxes, cfg)
        Tinv = torch.linalg.inv(T.double()).float()
        patches, geoms = [], []
        for b in range(bs):
            m = b_idx == b
            if not bool(m.any()):
                continue
            patches.append(sample_patches(images[b], Tinv[b], win[m], cfg["crop"], scale))
            # source pixels per input pixel along x and y, and the box size in input pixels
            sx = Tinv[b, :2, 0].norm().clamp(min=1e-6)
            sy = Tinv[b, :2, 1].norm().clamp(min=1e-6)
            bw, bh = boxes[m, 2] * cfg["imgsz"], boxes[m, 3] * cfg["imgsz"]
            geoms.append(torch.stack([bw.clamp(min=0.5).log(), bh.clamp(min=0.5).log(),
                                      sx.log().expand_as(bw), sy.log().expand_as(bw)], 1))
        # rows were produced image by image; b_idx from nonzero is already sorted by image
        z = self.zoom(torch.cat(patches), torch.cat(geoms))
        delta[b_idx, q_idx] = gate[b_idx, q_idx, None] * z.to(delta.dtype)
        n_match = int((q_idx >= n_dn).sum())
        st["images"] += bs
        st["match"] += n_match
        st["dn"] += len(q_idx) - n_match
        st["gate_sum"] += float(gate[b_idx, q_idx].sum())
        return delta


def new_stats():
    return dict(forwards=0, skipped=0, images=0, match=0, dn=0, gate_sum=0.0)


def attach(model, cfg, seed=0):
    """Turn a native RT-DETR into ZoomQuery in place. Native parameters are left untouched.

    The new modules are initialized from their own generator, so the global RNG state (and therefore
    the data order and DN noise of the run) is the same as for the paired E0 run.
    """
    cfg = settings(cfg)
    head = model.model[-1]
    if type(head) is not RTDETRDecoder:
        raise TypeError(f"Expected a native RTDETRDecoder, got {type(head).__name__}")
    native = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(10_000 + int(seed))
        zoom = ZoomEncoder(head.hidden_dim, cfg["crop"])
    head.__class__ = ZoomDecoder
    head.zoom = zoom
    head.zq_cfg = cfg
    head.zq_layer = len(head.decoder.layers) - 1
    head.zq_stats = new_stats()
    state = model.state_dict()
    if any(not torch.equal(state[k], v) for k, v in native.items()):
        raise RuntimeError("attach() changed a native parameter")
    if head.zq_layer < 1:
        raise RuntimeError("ZoomQuery needs at least two decoder layers")
    return cfg


def zoom_heads(model):
    return [m for m in model.modules() if isinstance(m, ZoomDecoder)]


def take_stats(*models):
    """Sum and reset the zoom counters of all ZoomDecoders in the given models."""
    total = new_stats()
    for model in models:
        if model is None:
            continue
        for h in zoom_heads(model):
            for k in total:
                total[k] += h.zq_stats[k]
            h.zq_stats = new_stats()
    return total


def summarize_stats(st):
    n = max(st["images"], 1)
    zoomed = st["match"] + st["dn"]
    return dict(forwards=st["forwards"], skipped=st["skipped"], match_per_image=st["match"] / n,
                dn_per_image=st["dn"] / n, mean_gate=st["gate_sum"] / zoomed if zoomed else None)


def flops_per_patch(crop=40, width=128, hd=256):
    """Multiply-accumulates of ZoomEncoder for one patch (convolutions and linears)."""
    c = crop
    macs = c * c * 3 * 24 * 9 + (c // 2) ** 2 * 24 * 48 * 9 + (c // 4) ** 2 * 48 * 96 * 9 + (c // 8) ** 2 * 96 * width * 9
    macs += (width * (c // 8) ** 2 + 4) * 256 + 256 * hd + hd * hd
    return macs


assert math.isfinite(flops_per_patch())
