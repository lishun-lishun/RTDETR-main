"""Eight independent RT-DETR supervision ablations.

The baseline matcher, auxiliary decoder supervision and DN losses are preserved
unless a variant explicitly acts on that branch. No new inference parameters.
"""

import math

import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from ultralytics.models.utils.loss import RTDETRDetectionLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.ops import xywh2xyxy


MODES = (
    "axis_overlap", "edge_tolerance", "area_aspect", "ambiguity_cost",
    "layer_consensus", "local_query_rank", "tight_quality", "dn_pair_margin",
)


def _iou(pred, target):
    return bbox_iou(pred.detach().float(), target.detach().float(), xywh=True).squeeze(-1)


def _geometry_cost(pred, target, gains):
    pred, target = pred.float().unsqueeze(1), target.float().unsqueeze(0)
    distance = (pred - target).abs().sum(-1)
    giou = bbox_iou(pred, target, xywh=True, GIoU=True).squeeze(-1)
    return gains["bbox"] * distance + gains["giou"] * (1 - giou)


def _box_penalty(mode, pred, target, image_hw):
    pred, target = pred.float(), target.float()
    height, width = image_hw
    pixel = pred.new_tensor((1 / width, 1 / height))
    if mode == "axis_overlap":
        p, g = xywh2xyxy(pred), xywh2xyxy(target)
        overlap = (torch.minimum(p[:, 2:], g[:, 2:]) - torch.maximum(p[:, :2], g[:, :2])).clamp_min(0)
        union = pred[:, 2:] + target[:, 2:] - overlap
        # Focus the more poorly aligned axis, with baseline GIoU for disjoint intervals.
        return 0.25 * (1 - (overlap / union.clamp_min(1e-7)).amin(dim=1)).mean()
    if mode == "edge_tolerance":
        dims = torch.maximum(target[:, 2:], 8 * pixel).repeat(1, 2)
        edge_error = (xywh2xyxy(pred) - xywh2xyxy(target)).abs()
        excess = ((edge_error - 0.5 * pixel.repeat(2)).clamp_min(0) / dims)
        # Smooth saturation limits the contribution of a very far-away match.
        return 0.25 * (excess / (1 + excess)).mean()
    if mode != "area_aspect":
        raise ValueError(f"Unknown box penalty: {mode}")
    # Center reliability is detached so the shape term cannot improve by moving away.
    pred_dims = torch.maximum(pred[:, 2:], pixel)
    target_dims = torch.maximum(target[:, 2:], pixel)
    log_ratio = (pred_dims / target_dims).log()
    area, aspect = log_ratio.sum(-1) * 0.5, log_ratio[:, 0] - log_ratio[:, 1]
    offset = ((pred[:, :2] - target[:, :2]) / torch.maximum(target_dims, 4 * pixel)).abs().sum(-1)
    shape_error = F.smooth_l1_loss(area, torch.zeros_like(area), reduction="none", beta=0.25)
    shape_error += 0.5 * F.smooth_l1_loss(aspect, torch.zeros_like(aspect), reduction="none", beta=0.25)
    return 0.25 * (shape_error * (-offset.detach()).exp()).mean()


class Imp3V3Criterion(RTDETRDetectionLoss):
    """Change a single final-decoder or denoising objective per model configuration."""

    def __init__(self, nc, mode):
        super().__init__(nc=nc, use_vfl=True)
        if mode not in MODES:
            raise ValueError(f"Unknown Imp3 v3 mode: {mode}")
        self.mode = mode
        self._pending_main = False
        self._use_main_terms = False
        self._image_hw = None
        self._final_matches = None

    @torch.no_grad()
    def _special_matches(self, boxes, scores, batch):
        """Compute per-image one-to-one main-layer assignment only."""
        matcher = self.matcher
        results = []
        offset = 0
        # Layer 0 is encoder output. Never treat its query indices as decoder tracks.
        previous_layers = boxes[max(1, len(boxes) - 3):-1]
        for i, count in enumerate(batch["gt_groups"]):
            if count == 0:
                empty = torch.empty(0, dtype=torch.long)
                results.append((empty, empty))
                continue
            target = batch["bboxes"][offset:offset + count]
            cls = batch["cls"][offset:offset + count]
            logits = scores[-1, i].index_select(1, cls).float()
            prob = logits.sigmoid()
            pos = matcher.alpha * (1 - prob).pow(matcher.gamma) * F.softplus(-logits)
            neg = (1 - matcher.alpha) * prob.pow(matcher.gamma) * F.softplus(logits)
            cost_cls = matcher.cost_gain["class"] * (pos - neg)
            geometry = _geometry_cost(boxes[-1, i], target, matcher.cost_gain)
            if self.mode == "ambiguity_cost" and geometry.shape[0] > 1:
                best = geometry.topk(2, dim=0, largest=False).values
                # Use classification more strongly if two queries are geometrically close.
                cost_cls = cost_cls * (0.25 + 0.75 * (-(best[1] - best[0]) / 0.25).exp())
            if self.mode == "layer_consensus" and len(previous_layers):
                history = torch.stack([_geometry_cost(layer[i], target, matcher.cost_gain)
                                       for layer in previous_layers]).mean(0)
                geometry = geometry + 0.25 * (history - history.amin(dim=0))
            cost = (cost_cls + geometry).nan_to_num(nan=1e6, posinf=1e6, neginf=-1e6).cpu()
            row, col = linear_sum_assignment(cost)
            results.append((torch.as_tensor(row, dtype=torch.long), torch.as_tensor(col, dtype=torch.long) + offset))
            offset += count
        return results

    @staticmethod
    def _local_rank(boxes, scores, gt_boxes, gt_cls, gt_groups, matches):
        """Rank a matched query above an inferior unmatched query near the same target."""
        total = scores.float().sum() * 0
        count = total.detach().clone()
        offset = 0
        for i, (n, (query, gt)) in enumerate(zip(gt_groups, matches)):
            if n == 0:
                continue
            local = gt - offset
            target = gt_boxes[offset:offset + n]
            offset += n
            if not len(query):
                continue
            with torch.no_grad():
                ious = _iou(boxes[i, :, None], target[None])
                unmatched = torch.ones(ious.shape[0], dtype=torch.bool, device=boxes.device)
                unmatched[query] = False
                assigned = ious.argmax(dim=1)
                options = unmatched[:, None] & (assigned[:, None] == local.to(boxes.device)[None])
                best, rival = ious[:, local].masked_fill(~options, -1).max(dim=0)
                valid = (best >= 0.1) & (ious[query, local] >= best + 0.05)
            cls = gt_cls[gt]
            pos = scores[i, query, cls].float()
            neg = scores[i, rival, cls].float()
            total = total + (F.softplus(neg - pos + 0.5) * valid).sum()
            count = count + valid.sum()
        return 0.15 * total / count.clamp_min(1)

    def _dn_rank(self, boxes, scores, batch, meta):
        matches = self.get_dn_match_indices(meta["dn_pos_idx"], meta["dn_num_group"], batch["gt_groups"])
        (batch_idx, pos), g = self._get_index(matches)
        if g.numel() == 0:
            return scores.new_zeros(())
        # CDN packs all positive groups first, then the corresponding negative groups.
        neg = pos + meta["dn_num_split"][0] // 2
        classes, gt = batch["cls"][g], batch["bboxes"][g]
        valid = _iou(boxes[-1, batch_idx, pos], gt) >= _iou(boxes[-1, batch_idx, neg], gt) + 0.05
        logits = scores[-1].float()
        margin = F.softplus(logits[batch_idx, neg, classes] - logits[batch_idx, pos, classes] + 0.5)
        return 0.15 * (valid * margin).sum() / valid.sum().clamp_min(1)

    def forward(self, preds, batch, dn_bboxes=None, dn_scores=None, dn_meta=None, *, apply_extra=False, image_hw=None):
        if not apply_extra:
            return super().forward(preds, batch, dn_bboxes, dn_scores, dn_meta)
        self._pending_main = True
        self._image_hw = image_hw
        try:
            if self.mode in ("ambiguity_cost", "layer_consensus"):
                self._final_matches = self._special_matches(*preds, batch)
            losses = super().forward(preds, batch, dn_bboxes, dn_scores, dn_meta)
            if self.mode == "dn_pair_margin" and dn_meta is not None:
                losses["loss_dn_pair_rank"] = self._dn_rank(dn_bboxes, dn_scores, batch, dn_meta)
            return losses
        finally:
            self._pending_main = False
            self._use_main_terms = False
            self._image_hw = None
            self._final_matches = None

    def _get_loss(self, pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups,
                  masks=None, gt_mask=None, postfix="", match_indices=None):
        main = self._pending_main
        self._pending_main = False
        rank = main and self.mode == "local_query_rank"
        if main and self._final_matches is not None:
            match_indices = self._final_matches
        if rank and match_indices is None:
            match_indices = self.matcher(pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups)
        self._use_main_terms = main
        try:
            losses = super()._get_loss(pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups,
                                       masks, gt_mask, postfix, match_indices)
        finally:
            self._use_main_terms = False
        if rank:
            losses["loss_local_query_rank"] = self._local_rank(pred_bboxes, pred_scores, gt_bboxes, gt_cls,
                                                               gt_groups, match_indices)
        return losses

    def _get_loss_bbox(self, pred_bboxes, gt_bboxes, postfix=""):
        losses = super()._get_loss_bbox(pred_bboxes, gt_bboxes, postfix)
        if self._use_main_terms and len(gt_bboxes) and self.mode in ("axis_overlap", "edge_tolerance", "area_aspect"):
            losses[f"loss_giou{postfix}"] += _box_penalty(self.mode, pred_bboxes, gt_bboxes, self._image_hw)
        return losses

    def _get_loss_class(self, pred_scores, targets, gt_scores, num_gts, postfix=""):
        if self._use_main_terms and self.mode == "tight_quality":
            normalizer = 1 / (1 + math.exp(-2.5))
            gt_scores = gt_scores * (0.5 + 0.5 * ((gt_scores - 0.75) / 0.10).sigmoid() / normalizer)
        return super()._get_loss_class(pred_scores, targets, gt_scores, num_gts, postfix)
