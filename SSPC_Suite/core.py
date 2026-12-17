"""SSPC-DETR, revised after G0 (reports/sspc_detr_structural_redesign_zh.md sections 5.2, 5.4 and 12):
M1 SSConv (scale-space shared convolution) in the backbone and neck, M3 measured anchors from M1's scale code.
PSP and M2 PCF were removed by the G0 gates. 640 input only, from scratch, native R18 everywhere else.

M1  SSConv(x), x in R^{C x H x W}, anisotropic dilations D = {(dx, dy)} = {1,2}^2 (S = 4):
      x_d  = G_{sigma(dx), sigma(dy)} * x          fixed separable Gaussian, sigma(d) = 0.5 sqrt(d^2 - 1),
                                                     3 taps (sigma(2) = 0.87 -> [0.253, 0.493, 0.253])
      y_d  = W (*)_{(dy, dx)} x_d                   ONE depthwise 3x3 kernel W shared by every scale
      a_d  = softmax_d((u^T y_d + c_d) / tau)        per-pixel competition, shared 1x1 selector u, prior c_d
      out  = x + gamma . BN(PW(sum_d a_d y_d))       gamma zero-initialised per channel
      code = [s_x, s_y, H] = [sum_d a_d log2 dx, sum_d a_d log2 dy, entropy(a) / log S], each in [0, 1]
    Sites: after the 2nd BasicBlock of S3, S4, S5 (layers 5, 6, 7) and inside the 4 RepC3 (14, 19, 22, 25),
    after the RepConv chain and before cv3 (128 channels). The RepC3 of X3, F4, F5 (19, 22, 25) emit the code.
    Control "sum": the same sites, blur and dilations but an independent kernel per scale and z = sum_d y_d
    (no selection, no code); same FLOPs.
M3  Measured anchors. For token p of level l with code q(p):
      log w(p) = log(0.05 * 2^l) + b_x[l] . [q(p), 1],   log h(p) likewise with b_y[l]     (b zero-initialised)
    and the memory is written m(p) <- m(p) + E q(p) (E zero-initialised), so the encoder heads and the
    decoder's deformable attention read the code. The decoder input refer_bbox stays detached as in RT-DETR.
    Control "fixed": q = 0, i.e. only the per-level bias b[l, :, 3] is learned (a learned anchor size per level),
    and there is no memory write.

Equivalence: native parameters are bit-identical to E0 for the same seed (new modules come from a private
generator, global CPU/CUDA RNG untouched). Because gamma, b and E start at zero, outputs and losses at
initialisation equal native R18 exactly for every arm.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.models.utils.ops import get_cdn_group
from ultralytics.nn.modules.block import BasicBlock, RepC3
from ultralytics.nn.modules.head import RTDETRDecoder
from ultralytics.nn.tasks import RTDETRDetectionModel
from SubStride_Suite.core import _fold_bn, isolated_rng
from SSPC_Suite.specs import BACKBONE_SITES, CODE_SITES, NECK_SITES, settings

DILATIONS = ((1, 1), (2, 1), (1, 2), (2, 2))  # (dx, dy)


def gaussian_taps(sigma, radius=1):
    """Sampled Gaussian on [-radius, radius], normalised. radius=1 with sigma(2)=0.87 gives [0.253, 0.493, 0.253]
    (the [1,2,1]/4 anti-alias filter up to 1%)."""
    t = torch.arange(-radius, radius + 1, dtype=torch.float64)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    return (k / k.sum()).float()


def _place(w, dx, dy):
    """Depthwise 3x3 kernels (C, 1, 3, 3) -> the equivalent dense 5x5 kernels of dilation (dx, dy)."""
    out = w.new_zeros(w.shape[0], 1, 5, 5)
    out[:, :, 2 - dy:3 + dy:dy, 2 - dx:3 + dx:dx] = w
    return out


class SSConv(nn.Module):
    """M1 (mode "select") or its independent-kernel control (mode "sum"); a zero-initialised residual.

    Implementation: only kernels on cuDNN's fast depthwise paths (square 3x3 / 5x5, channel multiplier 1). The
    anti-alias filter is a 3-tap sampled Gaussian applied as a 3x3 depthwise kernel; a dilation-2 3x3 kernel is
    applied as the equivalent dense 5x5 kernel (zeros between taps). Measured 3-10x faster than dilated or
    non-square depthwise convolutions on fp16 (SSPC_Suite/README.md).
    """

    def __init__(self, c, mode="select", sigma0=0.5, prior=True, emit=False):
        super().__init__()
        if mode not in ("select", "sum"):
            raise ValueError(mode)
        self.c, self.mode, self.emit = int(c), mode, bool(emit and mode == "select")
        g = gaussian_taps(sigma0 * math.sqrt(3.0))  # sigma(2)
        d = torch.tensor([0.0, 1.0, 0.0])
        aa = torch.stack([torch.outer(d, g), torch.outer(g, d)])  # blur along x, along y
        self.register_buffer("aa", aa[:, None, None].expand(2, c, 1, 3, 3).contiguous(), persistent=False)
        n = 1 if mode == "select" else len(DILATIONS)
        w = torch.stack([nn.Conv2d(c, c, 3, groups=c, bias=False).weight.detach() for _ in range(n)])
        self.weight = nn.Parameter(w)  # n, C, 1, 3, 3 (default Conv2d initialisation)
        if mode == "select":
            self.select = nn.Conv2d(c, 1, 1, bias=False)  # shared selector u
            self.prior = nn.Parameter(torch.zeros(len(DILATIONS))) if prior else None  # c_d
            self.log_tau = nn.Parameter(torch.zeros(()))  # tau = exp(log_tau), starts at 1
        self.pw = nn.Conv2d(c, c, 1, bias=False)
        self.bn = nn.BatchNorm2d(c)
        self.gamma = nn.Parameter(torch.zeros(c))

    def branches(self, x):
        """y_d for d in DILATIONS, each (B, C, H, W)."""
        aa = self.aa.to(x.dtype)
        bx = F.conv2d(x, aa[0], padding=1, groups=self.c)
        src = (x, bx, F.conv2d(x, aa[1], padding=1, groups=self.c), F.conv2d(bx, aa[1], padding=1, groups=self.c))
        ys = []
        for i, (dx, dy) in enumerate(DILATIONS):
            w = self.weight[0 if self.mode == "select" else i]
            if dx == dy == 1:
                ys.append(F.conv2d(src[i], w, padding=1, groups=self.c))
            else:
                ys.append(F.conv2d(src[i], _place(w, dx, dy), padding=2, groups=self.c))
        return ys

    def forward(self, x):
        ys = self.branches(x)
        if self.mode == "sum":
            z = ys[0] + ys[1] + ys[2] + ys[3]
        else:
            logits = torch.cat([self.select(y) for y in ys], 1)  # B, S, H, W
            if self.prior is not None:
                logits = logits + self.prior.view(1, -1, 1, 1)
            a = F.softmax(logits / self.log_tau.exp(), 1)
            z = ys[0] * a[:, 0:1]
            for i in range(1, len(ys)):
                z = torch.addcmul(z, ys[i], a[:, i:i + 1])
            if self.emit:
                sx = a[:, 1] + a[:, 3]  # log2 dx = 1 for (2,1), (2,2)
                sy = a[:, 2] + a[:, 3]
                ent = -(a * a.clamp_min(1e-8).log()).sum(1) / math.log(len(DILATIONS))
                self.code = torch.stack([sx, sy, ent], 1)  # B, 3, H, W; read by SSPCDecoder in the same forward
        return x + self.gamma.view(1, -1, 1, 1) * self.bn(self.pw(z))

    def switch_to_deploy(self):
        """Fold BN into PW (called by model.fuse(); exact up to rounding, idempotent)."""
        if isinstance(self.bn, nn.BatchNorm2d):
            fused = _fold_bn(nn.Sequential(self.pw, self.bn))[0]
            self.pw, self.bn = fused, nn.Identity()

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("code", None)
        return state


class SSBasicBlock(BasicBlock):
    """BasicBlock followed by M1 (native parameters and their names unchanged)."""

    def forward(self, x):
        return self.sspc_m1(super().forward(x))


class SSRepC3(RepC3):
    """RepC3 with M1 between the RepConv chain and cv3 (native parameters and their names unchanged)."""

    def forward(self, x):
        return self.cv3(self.sspc_m1(self.m(self.cv1(x))) + self.cv2(x))


class SSPCDecoder(RTDETRDecoder):
    """RTDETRDecoder with M3. Native when m3 is None (only M1 changes the features)."""

    def forward(self, x, batch=None):
        cfg = self.sspc_cfg
        codes, self.sspc_codes = getattr(self, "sspc_codes", None), None
        feats, shapes = self._get_encoder_input(x)
        q = None
        if cfg["m3"] is not None:
            if codes is None or len(codes) != len(shapes):
                raise RuntimeError("SSPC head called without the neck scale codes (use SSPCModel.predict)")
            for c, (h, w) in zip(codes, shapes):
                if tuple(c.shape[-2:]) != (h, w):
                    raise RuntimeError(f"Scale code {tuple(c.shape)} does not match level {h}x{w}")
            q = torch.cat([c.flatten(2).transpose(1, 2) for c in codes], 1).to(feats.dtype)  # bs, N, 3
            if cfg["m3"] == "code":
                feats = feats + self.sspc_write(q)
            else:
                q = torch.zeros_like(q)
        dn_embed, dn_bbox, attn_mask, dn_meta = get_cdn_group(
            batch, self.nc, self.num_queries, self.denoising_class_embed.weight, self.num_denoising,
            self.label_noise_ratio, self.box_noise_scale, self.training)
        embed, refer_bbox, enc_bboxes, enc_scores = self._decoder_input(feats, shapes, q, dn_embed, dn_bbox)
        dec_bboxes, dec_scores = self.decoder(embed, refer_bbox, feats, shapes, self.dec_bbox_head,
                                              self.dec_score_head, self.query_pos_head, attn_mask=attn_mask)
        x = dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta
        if self.training:
            return x
        y = torch.cat((dec_bboxes.squeeze(0), dec_scores.squeeze(0).sigmoid()), -1)
        return y if self.export else (y, x)

    def measured_anchors(self, shapes, q, dtype, device, grid_size=0.05, eps=1e-2):
        """Native _generate_anchors with w, h multiplied by exp(b[l] . [q, 1]). Returns (bs|1, N, 4) logits and the
        native valid mask (validity is decided on the native anchor, as in RT-DETR)."""
        native, valid = self._generate_anchors(shapes, grid_size, dtype, device, eps)
        if q is None:
            return native, valid
        lvl = torch.cat([torch.full((h * w,), i, dtype=torch.long, device=device) for i, (h, w) in enumerate(shapes)])
        wh0 = torch.cat([torch.ones(h * w, 2, dtype=dtype, device=device) * grid_size * (2.0 ** i)
                         for i, (h, w) in enumerate(shapes)])  # same arithmetic as the native anchors
        qa = torch.cat([q, torch.ones_like(q[..., :1])], -1)  # bs, N, 4
        dlog = torch.einsum("bnk,nak->bna", qa, self.sspc_b.to(dtype)[lvl])  # bs, N, 2
        wh = (wh0 * dlog.exp()).clamp(eps, 1 - eps)
        xy = native[..., :2].expand(q.shape[0], -1, -1)
        out = torch.cat([xy, torch.log(wh / (1 - wh))], -1)
        return out.masked_fill(~valid, float("inf")), valid

    def _decoder_input(self, feats, shapes, q, dn_embed=None, dn_bbox=None):
        # RTDETRDecoder._get_decoder_input with per-image anchors.
        bs = len(feats)
        anchors, valid_mask = self.measured_anchors(shapes, q, feats.dtype, feats.device)
        features = self.enc_output(valid_mask * feats)
        enc_outputs_scores = self.enc_score_head(features)
        topk_ind = torch.topk(enc_outputs_scores.max(-1).values, self.num_queries, dim=1).indices  # bs, nq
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
        state.pop("sspc_codes", None)
        return state


class SSPCModel(RTDETRDetectionModel):
    """Hands the neck scale codes of this forward to the head (M3). Nothing else changes."""

    def predict(self, x, profile=False, visualize=False, batch=None, augment=False):
        head = self.model[-1]
        sites = [self.model[i].sspc_m1 for i in CODE_SITES]

        def hook(*_):  # layer 25 runs last of the three, right before the head
            head.sspc_codes = [s.__dict__.pop("code") for s in sites]

        handle = self.model[CODE_SITES[-1]].register_forward_hook(hook)
        try:
            return super().predict(x, profile=profile, visualize=visualize, batch=batch, augment=augment)
        finally:
            handle.remove()
            head.sspc_codes = None
            for s in sites:
                s.__dict__.pop("code", None)


def attach(model, cfg, seed=0):
    """Turn a native RT-DETR-R18 into an SSPC model in place. Native parameters stay untouched."""
    cfg = settings(cfg)
    head = model.model[-1]
    if type(head) is not RTDETRDecoder or type(model) is not RTDETRDetectionModel:
        raise TypeError(f"Expected a native RT-DETR model, got {type(model).__name__}/{type(head).__name__}")
    if list(head.f) != [19, 22, 25] or head.nl != 3:
        raise ValueError(f"Expected the native R18 head wiring, got {head.f}")
    for i in BACKBONE_SITES:
        if type(model.model[i].blocks[1]) is not BasicBlock:
            raise TypeError(f"Layer {i} is not an R18 stage")
    for i in NECK_SITES:
        if type(model.model[i]) is not RepC3:
            raise TypeError(f"Layer {i} is not a RepC3")
    native = {k: v.clone() for k, v in model.state_dict().items()}
    with isolated_rng(30_000 + int(seed)):
        new_bb, new_neck = {}, {}
        if cfg["m1"] is not None:
            mk = lambda c, emit=False: SSConv(c, cfg["m1"], cfg["sigma0"], cfg["prior"], emit)
            # Consume the same private RNG draws as A5 even for omitted stages.
            # Only selected sites are registered, optimized or used in forward.
            for i in BACKBONE_SITES:
                candidate = mk(model.model[i].blocks[1].branch2b.conv.out_channels)
                if i in cfg["backbone"]:
                    new_bb[i] = candidate
            if cfg["neck"]:
                for i in NECK_SITES:
                    new_neck[i] = mk(model.model[i].cv1.conv.out_channels, emit=cfg["m3"] is not None and i in CODE_SITES)
        write = None
        if cfg["m3"] == "code":
            write = nn.Linear(3, head.hidden_dim)
            nn.init.zeros_(write.weight)
            nn.init.zeros_(write.bias)
    for i, m in new_bb.items():
        blk = model.model[i].blocks[1]
        blk.__class__ = SSBasicBlock
        blk.sspc_m1 = m
    for i, m in new_neck.items():
        model.model[i].__class__ = SSRepC3
        model.model[i].sspc_m1 = m
    head.__class__ = SSPCDecoder
    head.sspc_cfg = cfg
    head.sspc_codes = None
    if cfg["m3"] is not None:
        head.sspc_b = nn.Parameter(torch.zeros(head.nl, 2, 4))  # level, (w, h), (s_x, s_y, H, 1)
        if write is not None:
            head.sspc_write = write
        model.__class__ = SSPCModel
    state = model.state_dict()
    if any(not torch.equal(state[k], v) for k, v in native.items()):
        raise RuntimeError("attach() changed a native parameter")
    return cfg


def sites(model):
    """name -> SSConv for every M1 site (works on EMA copies and loaded checkpoints)."""
    out = {}
    for i in BACKBONE_SITES:
        blk = model.model[i].blocks[1]
        if hasattr(blk, "sspc_m1"):
            out[f"bb{i}"] = blk.sspc_m1
    for i in NECK_SITES:
        if hasattr(model.model[i], "sspc_m1"):
            out[f"neck{i}"] = model.model[i].sspc_m1
    return out


def new_params(model):
    return sum(p.numel() for n, p in model.named_parameters() if "sspc_" in n)


@torch.no_grad()
def param_stats(model):
    """Per-epoch record of the new parameters: residual strength, selection temperature and prior, M3 weights."""
    out = {}
    for name, m in sites(model).items():
        r = dict(gamma_rms=float(m.gamma.float().pow(2).mean().sqrt()))
        if m.mode == "select":
            r["tau"] = float(m.log_tau.exp())
            if m.prior is not None:
                r["prior"] = [round(float(v), 4) for v in m.prior]
        out[name] = r
    head = model.model[-1]
    if hasattr(head, "sspc_b"):
        out["anchor_b"] = [[[round(float(v), 4) for v in ax] for ax in lv] for lv in head.sspc_b]
    if hasattr(head, "sspc_write"):
        out["write_norm"] = float(head.sspc_write.weight.norm())
    return out
