"""PSD stem (backbone), TDN (neck) and FDR + LQE (decoder) on the native RT-DETR-R18.
Evidence: docs/arch_exploration_v2.md, reports/neck_paths_20261219/README.md.

PSD   Phase-stable downsampling. The stride-2 stem operators run at stride 1 and a fixed [1,2,1]x[1,2,1]/16 low-pass
      takes the samples, so the result no longer depends on where a target falls inside the sampling grid.
      "full": first convolution and max-pool; "first": first convolution only. No parameters are added and the
      samples sit on the same pixels as in the native stem.
TDN   Top-down neck. The bottom-up PAN (layers 20-25) is removed: cutting it changed the AP50:95 of two trained models by
      +0.01 / -0.07. The decoder keeps its three levels; levels 2 and 3 become one global token each, pooled from the
      top-down P4 and P5, so the memory has 6402 instead of 8400 tokens. The tokens skip the BN of the decoder input
      projection, whose statistics would come from 8 values per batch, and are scaled by a LayerNorm instead.
FDR   Layer 0 predicts a reference box as before. Every layer adds logits to a residual distribution over the four
      edges of that detached box (after D-FINE, without GO-LSD). Box arithmetic always runs in FP32.
LQE   A score correction from the shape of the edge distributions (top-4 probabilities and their mean per edge).

Losses added to the unchanged native ones: the fine-grained localization loss (FGL) of every decoder layer, for the
matched AND the denoising queries, and an L1+GIoU loss of the reference box for the same two groups. The reference
box is detached inside the distribution branch, so without its own loss that head would receive no gradient.

`attach` changes a native model in place. Parameters shared with native R18 stay bit-identical, new ones come from a
private generator. Parts without a role (dec_bbox_head[1:] under FDR, the PAN and two input projections under TDN) are
removed, so that every parameter gets a gradient.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from SubStride_Suite.core import isolated_rng
from ultralytics.models.utils.loss import RTDETRDetectionLoss
from ultralytics.nn.modules.block import ConvNormLayer
from ultralytics.nn.modules.head import RTDETRDecoder
from ultralytics.nn.modules.transformer import MLP, DeformableTransformerDecoder
from ultralytics.nn.modules.utils import inverse_sigmoid
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils.metrics import bbox_iou

STEM, POOL = 0, 3  # layer ids in rtdetr-r18.yaml
X3, Y4, Y5, PAN = 19, 15, 10, range(20, 26)
DEFAULTS = dict(
    psd=None,  # None | "full" | "first"
    tdn=False,
    fdr=False,
    lqe=False,  # needs fdr
    reg_max=32,  # bins per edge - 1
    reg_scale=4.0,  # edge displacement = W(n) * box side / reg_scale, i.e. at most one box side
    fgl_weight=0.15,  # D-FINE
)


def settings(cfg):
    cfg = dict(DEFAULTS, **(cfg or {}))
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown keys {sorted(unknown)}")
    if cfg["psd"] not in (None, "full", "first"):
        raise ValueError("psd must be None, 'full' or 'first'")
    if cfg["lqe"] and not cfg["fdr"]:
        raise ValueError("lqe reads the FDR distributions")
    if not (cfg["psd"] or cfg["tdn"] or cfg["fdr"]):
        raise ValueError("Enable at least one mechanism; use the native model otherwise")
    if cfg["reg_max"] < 4 or cfg["reg_max"] % 2 or cfg["reg_scale"] <= 0 or cfg["fgl_weight"] <= 0:
        raise ValueError("reg_max must be even and >= 4, reg_scale and fgl_weight > 0")
    return cfg


# ---------------------------------------------------------------- PSD


def blur_kernel(c):
    t = torch.tensor([1.0, 2.0, 1.0]) / 4
    return (t[:, None] * t[None]).expand(c, 1, 3, 3).clone()


def _sample(x, kernel):
    return F.conv2d(x, kernel, stride=2, padding=1, groups=x.shape[1])


class PSDConvNorm(ConvNormLayer):
    """Dense convolution, BN and ReLU, then low-pass and subsample (conv.stride is 1)."""

    def forward(self, x):
        return _sample(self.act(self.norm(self.conv(x))), self.psd_kernel)

    def forward_fuse(self, x):
        return _sample(self.act(self.conv(x)), self.psd_kernel)


class PSDMaxPool(nn.MaxPool2d):
    """Dense max-pool, then low-pass and subsample (stride is 1)."""

    def forward(self, x):
        return _sample(super().forward(x), self.psd_kernel)


def _attach_psd(model, mode):
    conv, pool = model.model[STEM], model.model[POOL]
    if type(conv) is not ConvNormLayer or conv.conv.stride != (2, 2) or conv.conv.kernel_size != (3, 3):
        raise TypeError(f"Expected the native stride-2 3x3 ConvNormLayer at layer {STEM}")
    if type(pool) is not nn.MaxPool2d or (pool.kernel_size, pool.stride, pool.padding) != (3, 2, 1):
        raise TypeError(f"Expected the native MaxPool2d(3, 2, 1) at layer {POOL}")
    conv.__class__ = PSDConvNorm
    conv.conv.stride = (1, 1)
    conv.register_buffer("psd_kernel", blur_kernel(conv.conv.out_channels), persistent=False)
    if mode == "full":
        pool.__class__ = PSDMaxPool
        pool.stride = 1
        pool.register_buffer("psd_kernel", blur_kernel(64), persistent=False)


# ---------------------------------------------------------------- TDN


class GlobalToken(nn.Module):
    """One token for the whole image, as a 1x1 map."""

    def __init__(self, c=256):
        super().__init__()
        self.proj = nn.Linear(c, c)
        self.norm = nn.LayerNorm(c)

    def forward(self, x):
        return self.norm(self.proj(x.mean((2, 3))))[:, :, None, None]


def _attach_tdn(model, seed):
    layers, head = model.model, model.model[-1]
    if [type(layers[i]).__name__ for i in PAN] != ["Conv", "Concat", "RepC3"] * 2 or (
            [layers[21].f, layers[24].f] != [[-1, Y4], [-1, Y5]]):
        raise TypeError("Expected the native bottom-up PAN at layers 20-25")
    with isolated_rng(60_000 + int(seed)):
        tokens = {PAN[2]: (GlobalToken(head.hidden_dim), Y4), PAN[5]: (GlobalToken(head.hidden_dim), Y5)}
    for i in PAN:  # indices stay, so the decoder still reads layers 19, 22 and 25
        m, f = tokens.get(i, (nn.Identity(), -1))
        m.i, m.f, m.type, m.np = i, f, type(m).__name__, sum(p.numel() for p in m.parameters())
        layers[i] = m
    if not {X3, Y4, Y5, PAN[2], PAN[5]} <= set(model.save):
        raise RuntimeError("A layer read by TDN is not saved")
    for level in (1, 2):
        head.input_proj[level] = nn.Identity()


# ---------------------------------------------------------------- FDR + LQE


def weighting(reg_max=32, reg_scale=4.0, up=0.5):
    """D-FINE W(n): fine steps near zero, coarse ones at the ends, symmetric."""
    a, b = up * reg_scale, up * reg_scale * 2
    s = (a + 1) ** (2 / (reg_max - 2))
    right = [s ** i - 1 for i in range(1, reg_max // 2)]
    return torch.tensor([-b] + [-v for v in right[::-1]] + [0.0] + right + [b])


def corners(b):
    return torch.cat([b[..., :2] - b[..., 2:] / 2, b[..., :2] + b[..., 2:] / 2], -1)


def decode(ref, logits, w, reg_scale):
    """Edge distributions (..., 4, n) around `ref` (cxcywh) -> box. Always FP32, also under autocast and .half()."""
    with torch.autocast(ref.device.type, enabled=False):
        d = (logits.float().softmax(-1) * w.float()).sum(-1) / reg_scale
        c, s = ref.float().split(2, -1)
        lo, hi = c - s * (0.5 + d[..., :2]), c + s * (0.5 + d[..., 2:])
        return torch.cat([(lo + hi) / 2, (hi - lo).clamp_min(1e-5)], -1)  # the native floor (inverse_sigmoid eps)


def target_distribution(ref, gt, w, reg_scale):
    """Two-bin target (N, 4, n) whose mean is the displacement of each GT edge from `ref`, clamped to the range of W."""
    w = w.double()
    sign = torch.tensor([-1.0, -1.0, 1.0, 1.0], device=gt.device, dtype=torch.float64)
    side = ref[:, [2, 3, 2, 3]].double()
    t = (corners(gt.double()) - corners(ref.double())) * sign / side * reg_scale
    t = t.clamp(w[0], w[-1])
    right = torch.searchsorted(w, t.contiguous()).clamp(1, len(w) - 1)
    hi = (t - w[right - 1]) / (w[right] - w[right - 1])
    n = len(w)
    return (F.one_hot(right - 1, n) * (1 - hi)[..., None] + F.one_hot(right, n) * hi[..., None]).float()


class FDRTransformerDecoder(DeformableTransformerDecoder):
    """Native decoder layers with edge-distribution refinement. `fdr_state` hands the distributions to the loss; in
    eval mode it is only kept when `fdr_keep` is set (mechanism statistics)."""

    def forward(self, embed, refer_bbox, feats, shapes, bbox_head, score_head, pos_mlp, attn_mask=None,
                padding_mask=None):
        output, dtype = embed, feats.dtype
        refer = refer_bbox.sigmoid()
        boxes, scores, logits, dist = [], [], [], 0.0
        for i, layer in enumerate(self.layers):
            output = layer(output, refer, feats, shapes, padding_mask, attn_mask, pos_mlp(refer))
            if i == 0:
                raw = bbox_head[0](output)
                with torch.autocast(raw.device.type, enabled=False):
                    ref_box = torch.sigmoid(raw.float() + inverse_sigmoid(refer.float()))
                anchor = ref_box.detach() if self.training else ref_box
            dist = dist + self.fdr_heads[i](output).unflatten(-1, (4, -1))
            box = decode(anchor, dist, self.bins(anchor.device), self.fdr_scale)
            if self.training or i == self.eval_idx:
                s = score_head[i](output)
                if self.fdr_lqe is not None:
                    p = dist.softmax(-1).topk(4, -1).values
                    s = s + self.fdr_lqe[i](torch.cat([p, p.mean(-1, keepdim=True)], -1).flatten(-2))
                boxes.append(box), scores.append(s), logits.append(dist)
                if i == self.eval_idx and not self.training:
                    break
            refer = (box.detach() if self.training else box).to(dtype)
        if self.training or getattr(self, "fdr_keep", False):
            self.fdr_state = dict(logits=logits, anchor=anchor, ref_box=ref_box)
        return torch.stack(boxes), torch.stack(scores)

    def bins(self, device):
        """W(n) as a plain FP32 tensor: a buffer would be rounded by the .half() of every saved checkpoint."""
        w = self.__dict__.get("fdr_w_cache")
        if w is None or w.device != device:
            w = self.__dict__["fdr_w_cache"] = self.fdr_w.to(device)
        return w

    def __getstate__(self):
        state = dict(self.__dict__)
        for k in ("fdr_state", "fdr_w_cache"):  # never copied to the EMA or saved
            state.pop(k, None)
        return state


class FDRDetectionLoss(RTDETRDetectionLoss):
    """Native RT-DETR loss plus FGL and the reference-box loss, for the matched and the denoising queries.

    Every term uses the assignment the native box loss of the same decoder layer uses: `_get_loss` records it. The
    native order is last layer, then encoder, L0, L1 (matched queries) and last layer, L0, L1 (denoising queries).
    """

    def __init__(self, *args, fgl_weight=0.15, w=None, reg_scale=4.0, **kw):
        super().__init__(*args, **kw)
        if self.use_uni_match:
            raise ValueError("FGL follows the per-layer assignment")
        self.fgl_weight, self.w, self.reg_scale = fgl_weight, w, reg_scale
        self.state, self._seen = None, []

    def _get_loss(self, pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups, masks=None, gt_mask=None, postfix='',
                  match_indices=None):
        if match_indices is None:
            match_indices = self.matcher(pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups)
        self._seen.append((postfix, match_indices))
        return super()._get_loss(pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups, postfix=postfix,
                                 match_indices=match_indices)

    def _group(self, state, boxes, match, gt_bboxes, postfix):
        """`state`/`boxes`: tensors of one query group; `match`: assignment of each decoder layer."""
        fgl, w = 0.0, self.w.to(gt_bboxes.device)
        for logits, box, m in zip(state["logits"], boxes, match):
            idx, gi = self._get_index(m)
            gt = gt_bboxes[gi]
            if not len(gt):
                fgl = fgl + logits.sum() * 0
                continue
            target = target_distribution(state["anchor"][idx], gt, w, self.reg_scale)
            iou = bbox_iou(box[idx].detach().float(), gt.float(), xywh=True).clamp(0, 1)  # (N, 1)
            ce = -(target * logits[idx].float().log_softmax(-1)).sum(-1)  # (N, 4)
            fgl = fgl + (ce * iou).sum() / len(gt)
        idx, gi = self._get_index(match[0])  # the reference box belongs to layer 0
        ref = self._get_loss_bbox(state["ref_box"][idx], gt_bboxes[gi], "_ref" + postfix)
        return {f"loss_fgl{postfix}": self.fgl_weight * fgl, **ref}

    def forward(self, preds, batch, dn_bboxes=None, dn_scores=None, dn_meta=None, **kw):
        self._seen, state, self.state = [], self.state, None
        try:
            loss = super().forward(preds, batch, dn_bboxes, dn_scores, dn_meta)
            if state is None:  # validation: the validator only reports the native terms
                return loss
            layers = len(state["logits"])
            own = [m for p, m in self._seen if p == ""]
            dn = [m for p, m in self._seen if p == "_dn"]
            if len(own) != layers + 1 or len(dn) not in (0, layers):
                raise RuntimeError(f"Unexpected assignments: {len(own)} matched, {len(dn)} denoising")
            split = [0, state["anchor"].shape[1]] if dn_meta is None else dn_meta["dn_num_split"]
            part = lambda t, k: t.split(split, 1)[k]
            group = lambda k: dict(logits=[part(t, k) for t in state["logits"]], anchor=part(state["anchor"], k),
                                   ref_box=part(state["ref_box"], k))
            gt = batch["bboxes"]
            loss.update(self._group(group(1), preds[0][1:], own[2:] + own[:1], gt, ""))  # L0, L1, L2
            if dn_meta is not None:
                loss.update(self._group(group(0), dn_bboxes, dn[1:] + dn[:1], gt, "_dn"))
            self.last = {k: float(v.detach()) for k, v in loss.items() if "fgl" in k or "_ref" in k}
            return loss
        finally:
            self._seen = []


class PhaseFDRModel(RTDETRDetectionModel):
    """Native model class; only the loss differs, and only with FDR on."""

    def init_criterion(self):
        if not self.phase_cfg["fdr"]:
            return super().init_criterion()
        d = self.model[-1].decoder
        return FDRDetectionLoss(nc=self.nc, use_vfl=True, fgl_weight=self.phase_cfg["fgl_weight"],
                                w=d.fdr_w, reg_scale=d.fdr_scale)

    def predict(self, x, *args, **kw):
        out = super().predict(x, *args, **kw)
        if self.training and self.phase_cfg["fdr"]:
            d = self.model[-1].decoder
            if getattr(self, "criterion", None) is not None:
                self.criterion.state = d.fdr_state
            d.fdr_state = None
        return out


def _attach_fdr(model, cfg, seed):
    head = model.model[-1]
    dec, hd, n = head.decoder, head.hidden_dim, head.num_decoder_layers
    if type(dec) is not DeformableTransformerDecoder or dec.eval_idx != n - 1:
        raise TypeError("Expected the native decoder evaluated at its last layer")
    with isolated_rng(50_000 + int(seed)):
        heads = nn.ModuleList(MLP(hd, hd, 4 * (cfg["reg_max"] + 1), 3) for _ in range(n))
        lqe = nn.ModuleList(MLP(20, 64, 1, 2) for _ in range(n)) if cfg["lqe"] else None
    for m in [*heads, *(lqe or [])]:  # start from the reference box and from the native scores
        nn.init.zeros_(m.layers[-1].weight)
        nn.init.zeros_(m.layers[-1].bias)
    dec.__class__ = FDRTransformerDecoder
    dec.fdr_heads, dec.fdr_lqe, dec.fdr_scale = heads, lqe, cfg["reg_scale"]
    dec.fdr_w = weighting(cfg["reg_max"], cfg["reg_scale"])
    head.dec_bbox_head = head.dec_bbox_head[:1]


def attach(model, cfg, seed=0):
    """Turn a native RT-DETR-R18 into the configured model in place and verify that shared parameters are untouched."""
    cfg = settings(cfg)
    head = model.model[-1]
    if type(model) is not RTDETRDetectionModel or type(head) is not RTDETRDecoder or list(head.f) != [19, 22, 25]:
        raise TypeError("Expected the native RT-DETR-R18")
    native = {k: v.clone() for k, v in model.state_dict().items()}
    if cfg["psd"]:
        _attach_psd(model, cfg["psd"])
    if cfg["tdn"]:
        _attach_tdn(model, seed)
    if cfg["fdr"]:
        _attach_fdr(model, cfg, seed)
    model.__class__ = PhaseFDRModel
    model.phase_cfg = cfg
    model.yaml["phase_fdr"] = dict(cfg)  # recorded in every checkpoint
    state = model.state_dict()
    gone = {k for k in native if k not in state}
    allowed = {"fdr": (".dec_bbox_head.1.", ".dec_bbox_head.2."),
               "tdn": tuple(f"model.{i}." for i in PAN) + (".input_proj.1.", ".input_proj.2.")}
    parts = [p for k, v in allowed.items() if cfg[k] for p in v]
    if any(not any(p in k for p in parts) for k in gone) or any(not any(p in k for k in gone) for p in parts if p not in ("model.21.", "model.24.")):
        raise RuntimeError(f"attach() removed {sorted(gone)[:3]}")
    if any(not torch.equal(state[k], v) for k, v in native.items() if k in state):
        raise RuntimeError("attach() changed a native parameter")
    return cfg
