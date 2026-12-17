"""DSF: dense soft-foreground supervision on the neck P3 output of native RT-DETR-R18
(reports/dsf_dense_soft_foreground_design_zh.md). 640 input only, from scratch, native R18 everywhere else.

Why: RT-DETR supervises encoder classification only on its own top-300 tokens, so ~8100 of 8400 tokens never
get a "this is not a target" gradient; on frozen E0 the far-background tokens that outrank small GTs coincide
with the final hard negatives. DSF predicts a foreground map m on X3 (layer 19, 256 x 80 x 80) and supervises it
at every position with a soft, scale-aware target.

Target T (box PRPS), on the 640 stretched image, per GT box (cx, cy, w, h in pixels):
    G = exp(-(u-cx)^2 / 2 sx^2 - (v-cy)^2 / 2 sy^2), sx = max(kappa w, sigma_min), cut at 3 sigma (peak 1)
    C = |gray - median(gray on the ring outside the box, within 2x the box)|, min-max normalised on the support
    H = G * (alpha + (1 - alpha) C) / max                        ("prps"; "gauss" uses H = G)
    T = maxpool_8x8(max_k H)                                     (80 x 80; a 4 px target keeps value 1)
Branch: DW3x3(256) - PW 256->64 - BN - ReLU - DW3x3(64) - PW 64->1, bias -4.6. Loss: quality focal loss on all
positions, normalised by max(1, sum T), weight lambda. Added to the total loss only (the three logged RT-DETR loss
items are unchanged).
Uses:
  aux     U0: the branch exists only in training; at inference it is skipped (zero cost).
  gate    U2 (gate_form=add, default): X3' = X3 + (1 - sg(sigmoid(m))) * U(D(X3)), D = PW 256->64 - DW3x3,
              U = PW 64->256 zero-initialised. gate_form=replace (originally registered, failed the +3% latency gate):
              X3' = X3 + gamma * (1 - sg(sigmoid(m))) * (Sm(X3) - X3), gamma zero-initialised.
              X3' replaces layer 19's output (decoder memory and PAN path).
  select  U1: top-k query selection by log sigmoid(s_enc) + eta * log p, p = sigmoid(m) average-pooled to P4/P5;
              the encoder loss still uses the native s_enc.
Equivalence: native parameters bit-identical to E0 for the same seed (private generator, global RNG untouched).
aux and gate give native outputs at initialisation exactly (gate: gamma = 0) and the native RT-DETR loss items;
select changes the query choice from the first step (p is not constant), by design.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.models.utils.ops import get_cdn_group
from ultralytics.nn.modules.block import RepC3
from ultralytics.nn.modules.head import RTDETRDecoder
from ultralytics.nn.tasks import RTDETRDetectionModel
from SubStride_Suite.core import _fold_bn, isolated_rng
from DSF_Suite.specs import DEFAULTS, settings  # noqa: F401

SITE = 19  # X3: neck P3 output, first decoder input
STRIDE = 8
# ---------------------------------------------------------------- target
@torch.no_grad()
def soft_target(img, bboxes, batch_idx, cfg, stride=STRIDE):
    """img (B, 3, H, W) in [0, 1]; bboxes (N, 4) normalised xywh; batch_idx (N,). Returns T (B, 1, H/s, W/s)."""
    B, _, H, W = img.shape
    full = img.new_zeros(B, H, W)
    gray = img.float().mean(1) if cfg["target"] == "prps" else None
    u = torch.arange(W, device=img.device, dtype=torch.float32) + 0.5
    v = torch.arange(H, device=img.device, dtype=torch.float32) + 0.5
    for box, b in zip(bboxes.float(), batch_idx.long()):
        cx, cy, w, h = box[0] * W, box[1] * H, box[2] * W, box[3] * H
        sx, sy = torch.clamp(cfg["kappa"] * w, min=cfg["sigma_min"]), torch.clamp(cfg["kappa"] * h, min=cfg["sigma_min"])
        dx, dy = (u - cx) / sx, (v - cy) / sy  # W, H
        g = torch.exp(-0.5 * (dy[:, None] ** 2 + dx[None, :] ** 2))
        g = g * ((dx.abs() <= 3)[None, :] & (dy.abs() <= 3)[:, None])
        if gray is not None:
            ax, ay = torch.clamp(w / 2, min=cfg["sigma_min"]), torch.clamp(h / 2, min=cfg["sigma_min"])
            ox, oy = (u - cx).abs(), (v - cy).abs()
            outer = (ox <= 2 * ax)[None, :] & (oy <= 2 * ay)[:, None]
            inner = (ox <= ax)[None, :] & (oy <= ay)[:, None]
            ring = gray[b][outer & ~inner]
            med = ring.median() if ring.numel() else gray[b][inner].median()
            sup = g > 0
            c = (gray[b] - med).abs()
            cs = c[sup]
            lo, hi = cs.min(), cs.max()
            c = torch.where(sup, (c - lo) / (hi - lo).clamp_min(1e-6), torch.zeros_like(c))
            g = g * (cfg["alpha"] + (1 - cfg["alpha"]) * c)
        g = g / g.max().clamp_min(1e-6)  # peak 1 at the pixel nearest the centre, so a tiny target's cell is 1
        full[b] = torch.maximum(full[b], g)
    return F.max_pool2d(full[:, None], stride)


def quality_focal(logit, target, beta):
    p = logit.sigmoid()
    bce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    return ((target - p).abs().pow(beta) * bce).sum() / target.sum().clamp_min(1.0)


# ---------------------------------------------------------------- modules
class DSFHead(nn.Module):
    """Foreground logit m on X3; only fast-path kernels (3x3 depthwise, 1x1)."""

    def __init__(self, c=256, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False), nn.Conv2d(c, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden, bias=False), nn.Conv2d(hidden, 1, 1))
        nn.init.constant_(self.net[-1].bias, -4.6)  # p ~ 0.01 at start

    def forward(self, x):
        return self.net(x)

    def switch_to_deploy(self):
        self.net = _fold_bn(self.net)


class DSFSmoother(nn.Module):
    """U2: low-rank smoothed copy of X3 (PW down - DW3x3 - PW up)."""

    def __init__(self, c=256, hidden=64, form="replace"):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c, hidden, 1, bias=False), nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden),
                                 nn.Conv2d(hidden, c, 1))
        self.form = form
        if form == "replace":
            self.gamma = nn.Parameter(torch.zeros(c))
        else:  # add: the zero-initialised up projection plays gamma's role
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, logit):
        bg = 1 - logit.detach().sigmoid()  # B, 1, H, W
        if self.form == "add":  # x + bg * U(D(x)): one pass over x after the projection
            return torch.addcmul(x, bg, self.net(x))
        # x + gamma * bg * (Sm(x) - x), as two fused passes over x (no full-size gamma * bg tensor)
        g = self.gamma.view(1, -1, 1, 1)
        s = self.net(x) if getattr(self, "folded", False) else self.net(x) * g
        return torch.addcmul(x, bg, torch.addcmul(s, x, g, value=-1))

    @torch.no_grad()
    def switch_to_deploy(self):
        """Fold gamma into the last 1x1 convolution (idempotent; fuse() calls it more than once)."""
        if self.form == "add" or getattr(self, "folded", False):
            return
        last = self.net[-1]
        last.weight.mul_(self.gamma.view(-1, 1, 1, 1))
        last.bias.mul_(self.gamma)
        self.folded = True


class DSFRepC3(RepC3):
    """RepC3 at X3 with the DSF branch (native parameters and their names unchanged)."""

    def forward(self, x):
        out = super().forward(x)
        use = self.dsf_use
        if not (self.training or use != "aux" or getattr(self, "dsf_force", False)):
            return out  # U0 inference: branch skipped
        logit = self.dsf_head(out)
        self.dsf_logit = logit
        if use == "gate":
            out = self.dsf_smooth(out, logit)
        return out

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("dsf_logit", None)
        return state


class DSFDecoder(RTDETRDecoder):
    """U1: native decoder whose top-k selection is weighted by the foreground map."""

    def forward(self, x, batch=None):
        logit, self.dsf_logit = getattr(self, "dsf_logit", None), None
        if logit is None:
            raise RuntimeError("DSF select head called without the foreground map (use DSFModel.predict)")
        feats, shapes = self._get_encoder_input(x)
        dn_embed, dn_bbox, attn_mask, dn_meta = get_cdn_group(
            batch, self.nc, self.num_queries, self.denoising_class_embed.weight, self.num_denoising,
            self.label_noise_ratio, self.box_noise_scale, self.training)
        embed, refer_bbox, enc_bboxes, enc_scores = self._select_input(feats, shapes, logit, dn_embed, dn_bbox)
        dec_bboxes, dec_scores = self.decoder(embed, refer_bbox, feats, shapes, self.dec_bbox_head,
                                              self.dec_score_head, self.query_pos_head, attn_mask=attn_mask)
        x = dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta
        if self.training:
            return x
        y = torch.cat((dec_bboxes.squeeze(0), dec_scores.squeeze(0).sigmoid()), -1)
        return y if self.export else (y, x)

    def selection_prior(self, logit, shapes):
        p = logit.detach().float().sigmoid()
        if tuple(p.shape[-2:]) != tuple(shapes[0]):
            raise RuntimeError(f"Foreground map {tuple(p.shape)} does not match P3 {shapes[0]}")
        maps = [p] + [F.avg_pool2d(p, 2 ** i) for i in range(1, len(shapes))]
        for m, (h, w) in zip(maps, shapes):
            if tuple(m.shape[-2:]) != (h, w):
                raise RuntimeError("Foreground map pyramid does not match the levels")
        return torch.cat([m.flatten(1) for m in maps], 1).clamp_min(1e-6).log()  # bs, N

    def _select_input(self, feats, shapes, logit, dn_embed=None, dn_bbox=None):
        # RTDETRDecoder._get_decoder_input with the foreground-weighted selection score
        bs = len(feats)
        anchors, valid_mask = self._generate_anchors(shapes, dtype=feats.dtype, device=feats.device)
        features = self.enc_output(valid_mask * feats)
        enc_outputs_scores = self.enc_score_head(features)
        sel = F.logsigmoid(enc_outputs_scores.max(-1).values.float()) + self.dsf_cfg["eta"] * self.selection_prior(logit, shapes)
        topk_ind = torch.topk(sel, self.num_queries, dim=1).indices
        batch_ind = torch.arange(end=bs, dtype=topk_ind.dtype, device=topk_ind.device).unsqueeze(-1).expand(-1, self.num_queries)
        top_k_features = features[batch_ind, topk_ind]
        top_k_anchors = anchors.expand(bs, -1, -1)[batch_ind, topk_ind]
        refer_bbox = self.enc_bbox_head(top_k_features) + top_k_anchors
        enc_bboxes = refer_bbox.sigmoid()
        if dn_bbox is not None:
            refer_bbox = torch.cat([dn_bbox, refer_bbox], 1)
        enc_scores = enc_outputs_scores[batch_ind, topk_ind]
        embeddings = self.tgt_embed.weight.unsqueeze(0).repeat(bs, 1, 1) if self.learnt_init_query else top_k_features
        if self.training:
            refer_bbox = refer_bbox.detach()
            if not self.learnt_init_query:
                embeddings = embeddings.detach()
        if dn_embed is not None:
            embeddings = torch.cat([dn_embed, embeddings], 1)
        return embeddings, refer_bbox, enc_bboxes, enc_scores

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("dsf_logit", None)
        return state


class DSFModel(RTDETRDetectionModel):
    """Adds the DSF loss to the RT-DETR loss and relays the foreground map to the head (U1)."""

    def predict(self, x, profile=False, visualize=False, batch=None, augment=False):
        site, head = self.model[SITE], self.model[-1]
        handle = None
        if isinstance(head, DSFDecoder):
            handle = site.register_forward_hook(lambda mod, i, o: setattr(head, "dsf_logit", mod.dsf_logit))
        try:
            return super().predict(x, profile=profile, visualize=visualize, batch=batch, augment=augment)
        finally:
            if handle is not None:
                handle.remove()
            head.__dict__.pop("dsf_logit", None)
            if not self.training:  # training keeps the map for loss(); evaluation never leaves it behind
                site.__dict__.pop("dsf_logit", None)

    def loss(self, batch, preds=None):
        site = self.model[SITE]
        site.__dict__.pop("dsf_logit", None)  # never score a stale map
        total, items = super().loss(batch, preds)
        logit = site.__dict__.pop("dsf_logit", None)
        if self.training and logit is not None:
            cfg = self.dsf_cfg
            target = soft_target(batch["img"], batch["bboxes"].to(batch["img"].device),
                                 batch["batch_idx"].to(batch["img"].device), cfg)
            loss = cfg["lam"] * quality_focal(logit.float(), target, cfg["beta"])
            self.dsf_acc = getattr(self, "dsf_acc", 0) + loss.detach()  # device tensor: no sync per step
            self.dsf_cnt = getattr(self, "dsf_cnt", 0) + 1
            total = total + loss
        return total, items

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("dsf_acc", None)
        state.pop("dsf_cnt", None)
        return state


def attach(model, cfg, seed=0):
    """Turn a native RT-DETR-R18 into a DSF model in place. Native parameters stay untouched."""
    cfg = settings(cfg)
    head = model.model[-1]
    if type(head) is not RTDETRDecoder or type(model) is not RTDETRDetectionModel:
        raise TypeError(f"Expected a native RT-DETR model, got {type(model).__name__}/{type(head).__name__}")
    if list(head.f) != [19, 22, 25] or head.nl != 3 or type(model.model[SITE]) is not RepC3:
        raise ValueError("Expected the native R18 head wiring with a RepC3 at layer 19")
    site = model.model[SITE]
    c = site.cv3.conv.out_channels
    native = {k: v.clone() for k, v in model.state_dict().items()}
    with isolated_rng(40_000 + int(seed)):
        branch = DSFHead(c, cfg["hidden"])
        smooth = DSFSmoother(c, cfg["hidden"], cfg["gate_form"]) if cfg["use"] == "gate" else None
    site.__class__ = DSFRepC3
    site.dsf_use = cfg["use"]
    site.dsf_head = branch
    if smooth is not None:
        site.dsf_smooth = smooth
    if cfg["use"] == "select":
        head.__class__ = DSFDecoder
        head.dsf_cfg = cfg
    model.__class__ = DSFModel
    model.dsf_cfg = cfg
    state = model.state_dict()
    if any(not torch.equal(state[k], v) for k, v in native.items()):
        raise RuntimeError("attach() changed a native parameter")
    return cfg


def new_params(model):
    return sum(p.numel() for n, p in model.named_parameters() if ".dsf_" in n)


@torch.no_grad()
def param_stats(model, reset=False):
    site = model.model[SITE]
    out = dict(head_bias=float(site.dsf_head.net[-1].bias))
    if getattr(model, "dsf_cnt", 0):
        out["dsf_loss_mean"] = float(model.dsf_acc) / model.dsf_cnt
    if reset:
        model.__dict__.pop("dsf_acc", None)
        model.__dict__.pop("dsf_cnt", None)
    if hasattr(site, "dsf_smooth"):
        sm = site.dsf_smooth
        out["gamma_rms" if sm.form == "replace" else "up_rms"] = float(
            (sm.gamma if sm.form == "replace" else sm.net[-1].weight).pow(2).mean().sqrt())
    return out
