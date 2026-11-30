"""Imp3D: MPDIoU Regression Loss + Scale-Aware Varifocal Loss (ScaleMPDIoU).

Pure training-time improvement with ZERO inference overhead.
1. MPDIoU directly minimizes normalized Euclidean distances between top-left and
   bottom-right corners, unifying center, area, and aspect-ratio gradients without
   the gradient conflict seen in Inner-GIoU + NWD.
2. Mild exponential scale-aware weighting on VFL positive samples boosts small UAV
   classification gradients while preserving performance on medium/large objects.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def mpdiou_loss(
    pred_boxes: torch.Tensor,
    target_boxes: torch.Tensor,
    boxes_in_cxcywh: bool = True,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute element-wise MPDIoU loss for normalized boxes in [0, 1].

    For normalized coordinates (W=1, H=1), d1^2 + d2^2 is normalized by W^2 + H^2 = 2.0.

    Args:
        pred_boxes: (N, 4) predicted boxes.
        target_boxes: (N, 4) target boxes.
        boxes_in_cxcywh: If True, converts [cx, cy, w, h] to [x1, y1, x2, y2].

    Returns:
        Element-wise loss tensor of shape (N,), values in [0, 2].
    """
    if boxes_in_cxcywh:
        p = box_cxcywh_to_xyxy(pred_boxes)
        t = box_cxcywh_to_xyxy(target_boxes)
    else:
        p = pred_boxes
        t = target_boxes

    px1, py1, px2, py2 = p.unbind(-1)
    tx1, ty1, tx2, ty2 = t.unbind(-1)

    # Intersection & Union
    ix1 = torch.maximum(px1, tx1)
    iy1 = torch.maximum(py1, ty1)
    ix2 = torch.minimum(px2, tx2)
    iy2 = torch.minimum(py2, ty2)
    inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)

    area_p = (px2 - px1).clamp(min=0.0) * (py2 - py1).clamp(min=0.0)
    area_t = (tx2 - tx1).clamp(min=0.0) * (ty2 - ty1).clamp(min=0.0)
    union = (area_p + area_t - inter).clamp(min=eps)
    iou = inter / union

    # Minimum Point Distance terms (normalized image: W=1, H=1 -> W^2 + H^2 = 2.0)
    d1_sq = (px1 - tx1).pow(2) + (py1 - ty1).pow(2)
    d2_sq = (px2 - tx2).pow(2) + (py2 - ty2).pow(2)
    mpdiou = iou - (d1_sq + d2_sq) / 2.0
    return 1.0 - mpdiou


def compute_scale_aware_vfl_weights(
    gt_boxes_cxcywh: torch.Tensor,
    boost_alpha: float = 0.5,
    ref_area: float = 0.01,
) -> torch.Tensor:
    """Compute mild scale-aware positive sample weights: 1 + alpha * exp(-area / ref_area).

    Args:
        gt_boxes_cxcywh: (N_pos, 4) normalized [cx, cy, w, h].
        boost_alpha: Maximum extra weight for infinitesimally small targets (default 0.5).
        ref_area: Area decay constant (default 0.01).

    Returns:
        Positive sample weight tensor of shape (N_pos,).
    """
    area = (gt_boxes_cxcywh[:, 2] * gt_boxes_cxcywh[:, 3]).clamp(min=0.0)
    return 1.0 + boost_alpha * torch.exp(-area / ref_area)


class ScaleAwareVFLLoss(nn.Module):
    """Varifocal Loss with mild small-target positive weighting."""

    def __init__(
        self,
        alpha: float = 0.75,
        gamma: float = 2.0,
        boost_alpha: float = 0.5,
        ref_area: float = 0.01,
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.boost_alpha = boost_alpha
        self.ref_area = ref_area

    def forward(
        self,
        pred_logits: torch.Tensor,
        target_score: torch.Tensor,
        target_onehot: torch.Tensor,
        pos_scale_weights: torch.Tensor = None,
    ) -> torch.Tensor:
        """Compute scale-aware VFL.

        Args:
            pred_logits: (B, N_q, num_classes)
            target_score: (B, N_q, num_classes) IoU-weighted positive targets, 0 for negatives.
            target_onehot: (B, N_q, num_classes) 1 for positive class, 0 otherwise.
            pos_scale_weights: Optional (B, N_q, 1) scale weights (1.0 for negatives, >=1.0 for positives).

        Returns:
            Sum-reduced VFL tensor (caller normalizes by num_boxes as in RT-DETR).
        """
        pred_prob = pred_logits.sigmoid()
        focal_weight = (
            self.alpha * pred_prob.pow(self.gamma) * (1.0 - target_onehot)
            + target_score
        )
        if pos_scale_weights is not None:
            # Apply scale boost strictly on positive positions
            scale_factor = 1.0 + (pos_scale_weights - 1.0) * target_onehot
            focal_weight = focal_weight * scale_factor

        loss = F.binary_cross_entropy_with_logits(
            pred_logits, target_score, reduction="none"
        ) * focal_weight
        return loss.sum()
