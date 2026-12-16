"""PTQ and CA-DN. Attached to a freshly built native R18 at training time only.

Design rules
- With PTQ off and CA-DN inactive, every tensor op equals the native RT-DETR path.
- No new parameters: the model state_dict and its seeded initialization match E0 exactly.
- `plain()` swaps back to the native classes, so pickled checkpoints never reference this suite.
"""

from contextlib import contextmanager

import torch
import torch.nn.functional as F

from ultralytics.models.utils.loss import RTDETRDetectionLoss
from ultralytics.models.utils.ops import get_cdn_group
from ultralytics.nn.modules.head import RTDETRDecoder
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.ops import xywh2xyxy, xyxy2xywh

QUALITIES = ("iou", "ptq", "mal")
CADN_DEFAULTS = dict(
    enabled=False,
    mode="hard",  # hard: highest-scoring far peaks; random: uniform among the same far positions
    num=8,  # clutter queries per image at full strength
    start_epoch=3,  # zero-based; epochs 0-2 are inside the 2000-iteration warmup
    full_epoch=10,  # linear ramp of the count from start_epoch to full_epoch
    iou_thr=0.1,  # candidate must overlap every GT less than this
    margin_factor=1.0,  # and its centre must lie outside every GT box grown on each side by
    stride_factor=2.0,  # max(margin_factor * max(w, h), stride_factor * stride of the candidate level)
    jitter=0.2,  # CDN-style corner jitter relative to the half size of the clutter box
    peak_kernel=3,  # local maxima on each level's score map
)


# ----------------------------------------------------------------------------- PTQ
def ptq_iou(pred, gt, delta):
    """IoU after growing both xywh boxes by `delta` (normalized units) on every side.

    delta=0 is the plain IoU. Equal boxes give 1. For boxes much larger than delta it tends to IoU.
    """
    if delta == 0:
        return bbox_iou(pred, gt, xywh=True)
    grow = torch.zeros_like(pred)
    grow[..., 2:] = 2.0 * delta
    return bbox_iou(pred + grow, gt + grow, xywh=True)


class SparcCriterion(RTDETRDetectionLoss):
    """RT-DETR loss with a selectable positive soft label. Matching and box losses are untouched.

    quality='iou' reproduces the native VFL target exactly, 'ptq' uses `ptq_iou`, and 'mal' is the
    repository MALoss (IoU**gamma for every size), kept as the size-agnostic control.
    """

    def __init__(self, nc, quality="iou", ptq_delta_px=2.0, imgsz=640):
        if quality not in QUALITIES:
            raise ValueError(f"quality must be one of {QUALITIES}")
        mal = quality == "mal"
        super().__init__(nc=nc, use_vfl=not mal, use_sl=False, use_emasl=False, use_svfl=False,
                         use_emasvfl=False, use_mal=mal)
        self.quality = quality
        self.delta = float(ptq_delta_px) / float(imgsz) if quality == "ptq" else 0.0

    def _get_loss(self, pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups, masks=None, gt_mask=None,
                  postfix="", match_indices=None):
        # Same as DETRLoss._get_loss except for the soft label of matched queries.
        if match_indices is None:
            match_indices = self.matcher(pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups,
                                         masks=masks, gt_mask=gt_mask)
        idx, gt_idx = self._get_index(match_indices)
        pred_bboxes, gt_bboxes = pred_bboxes[idx], gt_bboxes[gt_idx]
        bs, nq = pred_scores.shape[:2]
        targets = torch.full((bs, nq), self.nc, device=pred_scores.device, dtype=gt_cls.dtype)
        targets[idx] = gt_cls[gt_idx]
        gt_scores = torch.zeros([bs, nq], device=pred_scores.device)
        if len(gt_bboxes):
            gt_scores[idx] = ptq_iou(pred_bboxes.detach(), gt_bboxes, self.delta).squeeze(-1)
        loss = {}
        loss.update(self._get_loss_class(pred_scores, targets, gt_scores, len(gt_bboxes), postfix))
        loss.update(self._get_loss_bbox(pred_bboxes, gt_bboxes, postfix))
        return loss


# ----------------------------------------------------------------------------- CA-DN
def cadn_count(cfg, epoch):
    if not cfg.get("enabled"):
        return 0
    start, full, num = int(cfg["start_epoch"]), int(cfg["full_epoch"]), int(cfg["num"])
    if epoch < start:
        return 0
    if epoch >= full or full <= start:
        return num
    return max(1, round(num * (epoch - start + 1) / (full - start + 1)))


def mine_clutter(scores, boxes, valid, shapes, gt_boxes, gt_batch, m, cfg, generator=None):
    """Pick m far-from-GT positions per image.

    scores (bs,N) sigmoid encoder scores; boxes (bs,N,4) normalized xywh encoder boxes;
    valid (N,) bool anchor mask; gt_boxes (G,4) normalized xywh; gt_batch (G,) image index.
    Returns idx (bs,m) and slot_ok (bs,m). An image without any admissible position (e.g. a close-up
    UAV that fills the frame) gets slot_ok all False; images with fewer than m repeat their best one.
    """
    bs, n = scores.shape
    k = int(cfg["peak_kernel"])
    peaks, strides, start = [], [], 0
    for h, w in shapes:
        s = scores[:, start:start + h * w].view(bs, 1, h, w)
        pooled = F.max_pool2d(s, k, stride=1, padding=k // 2)
        peaks.append((s >= pooled).view(bs, -1))
        strides.append(torch.full((h * w,), 1.0 / max(h, w), device=scores.device))
        start += h * w
    peak = torch.cat(peaks, 1)
    stride = torch.cat(strides)  # normalized stride of each position (square input)
    ok = peak & valid.view(1, n)
    for b in range(bs):
        g = gt_boxes[gt_batch == b]
        if not len(g):
            continue
        iou = bbox_iou(boxes[b].unsqueeze(1), g.unsqueeze(0), xywh=True).squeeze(-1)  # N,G
        off = (boxes[b, :, None, :2] - g[None, :, :2]).abs()  # N,G,2 centre offsets
        size = g[:, 2:].max(-1).values.unsqueeze(0)  # 1,G
        margin = torch.maximum(cfg["margin_factor"] * size, cfg["stride_factor"] * stride.unsqueeze(1))  # N,G
        outside = (off > g[None, :, 2:] / 2 + margin.unsqueeze(-1)).any(-1)  # N,G
        far = ((iou < cfg["iou_thr"]) & outside).all(-1)
        ok[b] &= far
    counts = ok.sum(1)
    if cfg["mode"] == "hard":
        key = scores.masked_fill(~ok, float("-inf"))
    elif cfg["mode"] == "random":
        key = torch.rand(scores.shape, device=scores.device, generator=generator).masked_fill(~ok, float("-inf"))
    else:
        raise ValueError(cfg["mode"])
    idx = key.topk(m, dim=1).indices
    # Images with fewer than m admissible peaks repeat their best one: duplicates are harmless negatives.
    short = torch.arange(m, device=scores.device).unsqueeze(0) >= counts.unsqueeze(1)
    idx = torch.where(short, idx[:, :1].expand_as(idx), idx)
    slot_ok = (counts > 0).unsqueeze(1).expand(-1, m)
    return idx, slot_ok


class SparcDecoder(RTDETRDecoder):
    """RTDETRDecoder whose training forward can append a clutter block after the CDN queries.

    Attributes set by `attach`: sparc_cadn (dict), sparc_epoch (int), sparc_last (dict, diagnostics).
    """

    def forward(self, x, batch=None):
        cfg = getattr(self, "sparc_cadn", None) or {}
        m = cadn_count(cfg, int(getattr(self, "sparc_epoch", 0))) if self.training else 0
        if m == 0:
            self.sparc_last = dict(clutter=0)
            return super().forward(x, batch)
        feats, shapes = self._get_encoder_input(x)
        dn_embed, dn_bbox, attn_mask, dn_meta = get_cdn_group(
            batch, self.nc, self.num_queries, self.denoising_class_embed.weight, self.num_denoising,
            self.label_noise_ratio, self.box_noise_scale, self.training)
        if dn_meta is not None:
            dn_embed, dn_bbox, attn_mask, dn_meta = self._append_clutter(
                feats, shapes, batch, dn_embed, dn_bbox, attn_mask, dn_meta, m, cfg)
        else:
            self.sparc_last = dict(clutter=0)
        embed, refer_bbox, enc_bboxes, enc_scores = self._get_decoder_input(feats, shapes, dn_embed, dn_bbox)
        dec_bboxes, dec_scores = self.decoder(embed, refer_bbox, feats, shapes, self.dec_bbox_head,
                                              self.dec_score_head, self.query_pos_head, attn_mask=attn_mask)
        return dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta

    def _append_clutter(self, feats, shapes, batch, dn_embed, dn_bbox, attn_mask, dn_meta, m, cfg):
        with torch.no_grad():
            anchors, valid = self._generate_anchors(shapes, dtype=feats.dtype, device=feats.device)
            features = self.enc_output(valid * feats)
            logits = self.enc_score_head(features)
            scores = logits.max(-1).values.sigmoid()
            boxes = (self.enc_bbox_head(features) + anchors).sigmoid()
            idx, slot_ok = mine_clutter(scores, boxes, valid.view(-1), shapes, batch["bboxes"], batch["batch_idx"],
                                        m, cfg)
            if not bool(slot_ok.any()):
                self.sparc_last = dict(clutter=0)
                return dn_embed, dn_bbox, attn_mask, dn_meta
            sel = boxes.gather(1, idx.unsqueeze(-1).expand(-1, -1, 4))  # bs,m,4 xywh
            labels = logits.argmax(-1).gather(1, idx)  # bs,m
            picked = scores.gather(1, idx)[slot_ok]
            xyxy = xywh2xyxy(sel)
            half = (sel[..., 2:] * 0.5).repeat(1, 1, 2) * float(cfg["jitter"])
            xyxy = (xyxy + (torch.rand_like(xyxy) * 2.0 - 1.0) * half).clamp_(0.0, 1.0)
            sel = xyxy2xywh(xyxy)
            sel[..., 2:] = sel[..., 2:].clamp(min=1e-4)
            # Slots of images without far clutter become padding exactly like native CDN padding
            # (zero embedding, zero box logit), which the native loss also treats as background.
            clutter_bbox = torch.logit(sel, eps=1e-6).masked_fill(~slot_ok.unsqueeze(-1), 0.0)
        keep = slot_ok.unsqueeze(-1).to(dn_embed.dtype)
        clutter_embed = self.denoising_class_embed.weight[labels] * keep  # same embedding as the positives
        nd, nq = dn_meta["dn_num_split"]
        total = nd + m + nq
        new = torch.zeros((total, total), dtype=torch.bool, device=attn_mask.device)
        new[:nd, :nd] = attn_mask[:nd, :nd]  # CDN groups keep their isolation
        new[:nd, nd + m:] = attn_mask[:nd, nd:]  # CDN -> matching, as native
        new[nd + m:, nd + m:] = attn_mask[nd:, nd:]  # matching -> matching, as native
        new[nd + m:, :nd + m] = True  # matching queries see no denoising query
        new[:nd, nd:nd + m] = True  # CDN groups cannot see the clutter block
        new[nd:nd + m, :nd] = True  # clutter block cannot see CDN groups
        meta = dict(dn_meta, dn_num_split=[nd + m, nq], sparc_clutter=m)
        self.sparc_last = dict(clutter=m, clutter_images=int(slot_ok[:, 0].sum()), images=int(slot_ok.shape[0]),
                               clutter_enc_score=float(picked.mean()))
        return (torch.cat([dn_embed, clutter_embed], 1), torch.cat([dn_bbox, clutter_bbox], 1), new, meta)


# ----------------------------------------------------------------------------- wiring
def settings(cfg):
    """Normalize the `sparc` YAML block."""
    cfg = dict(cfg or {})
    quality = cfg.get("quality", "iou")
    if quality not in QUALITIES:
        raise ValueError(quality)
    cadn = dict(CADN_DEFAULTS, **(cfg.get("cadn") or {}))
    if cadn["mode"] not in ("hard", "random") or cadn["num"] < 1:
        raise ValueError(cadn)
    return dict(quality=quality, ptq_delta_px=float(cfg.get("ptq_delta_px", 2.0)),
                imgsz=int(cfg.get("imgsz", 640)), cadn=cadn)


def attach(model, cfg):
    """Turn a native RT-DETR model into its SPARC training form in place. Adds no parameters."""
    cfg = settings(cfg)
    head = model.model[-1]
    if type(head) is not RTDETRDecoder:
        raise TypeError(f"Expected a native RTDETRDecoder, got {type(head).__name__}")
    before = sorted((k, tuple(v.shape)) for k, v in model.state_dict().items())
    head.__class__ = SparcDecoder
    head.sparc_cadn = cfg["cadn"]
    head.sparc_epoch = 0
    head.sparc_last = dict(clutter=0)
    model.criterion = SparcCriterion(model.nc, cfg["quality"], cfg["ptq_delta_px"], cfg["imgsz"])
    if before != sorted((k, tuple(v.shape)) for k, v in model.state_dict().items()):
        raise RuntimeError("SPARC must not change the state_dict")
    return cfg


def set_epoch(model, epoch):
    for m in model.modules():
        if isinstance(m, SparcDecoder):
            m.sparc_epoch = int(epoch)


@contextmanager
def plain(*models):
    """Temporarily restore native classes and drop the custom criterion, e.g. while pickling."""
    saved = []
    for model in models:
        if model is None:
            continue
        heads = [m for m in model.modules() if isinstance(m, SparcDecoder)]
        crit = getattr(model, "criterion", None)
        if crit is not None:
            delattr(model, "criterion")  # an nn.Module child, so it lives in _modules
        for h in heads:
            h.__class__ = RTDETRDecoder
        saved.append((model, heads, crit))
    try:
        yield
    finally:
        for model, heads, crit in saved:
            for h in heads:
                h.__class__ = SparcDecoder
            if crit is not None:
                model.criterion = crit
