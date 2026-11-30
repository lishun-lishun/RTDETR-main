"""Imp3C: Scale-Adaptive Hungarian Matcher + Auxiliary One-to-Many Supervision.

Pure training-time improvement with ZERO inference overhead.
1. Adds a normalized center-distance cost for small targets (area < small_area_thresh)
   to stabilize Hungarian matching when GIoU fluctuates sharply on tiny UAVs.
2. Computes a lightweight auxiliary Top-K (K=2) one-to-many loss on the final decoder
   layer for small targets to enrich positive supervision gradients.
"""
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_small_target_center_cost(
    pred_boxes_cxcywh: torch.Tensor,
    gt_boxes_cxcywh: torch.Tensor,
    small_area_thresh: float = 0.01,
    center_cost_weight: float = 1.0,
) -> torch.Tensor:
    """Compute extra normalized center-distance cost matrix for small GT boxes.

    Args:
        pred_boxes_cxcywh: (N_pred, 4) normalized [cx, cy, w, h].
        gt_boxes_cxcywh: (N_gt, 4) normalized [cx, cy, w, h].
        small_area_thresh: Area threshold below which center cost is activated.
        center_cost_weight: Weight of the center distance cost term.

    Returns:
        Cost matrix of shape (N_pred, N_gt), zero for non-small GT boxes.
    """
    if gt_boxes_cxcywh.numel() == 0:
        return pred_boxes_cxcywh.new_zeros((pred_boxes_cxcywh.shape[0], 0))

    gt_area = gt_boxes_cxcywh[:, 2] * gt_boxes_cxcywh[:, 3]  # (N_gt,)
    small_mask = (gt_area < small_area_thresh).to(pred_boxes_cxcywh.dtype)  # (N_gt,)

    # Pairwise Euclidean distance between predicted and GT centers
    pred_xy = pred_boxes_cxcywh[:, :2]  # (N_pred, 2)
    gt_xy = gt_boxes_cxcywh[:, :2]      # (N_gt, 2)
    center_dist = torch.cdist(pred_xy, gt_xy, p=2)  # (N_pred, N_gt)

    return center_cost_weight * center_dist * small_mask.unsqueeze(0)


def build_o2m_small_target_indices(
    cost_matrix: torch.Tensor,
    gt_boxes_cxcywh: torch.Tensor,
    top_k: int = 2,
    small_area_thresh: float = 0.01,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select Top-K lowest-cost predicted queries for each small GT box.

    Args:
        cost_matrix: Matching cost matrix (N_pred, N_gt) for one image.
        gt_boxes_cxcywh: (N_gt, 4) normalized [cx, cy, w, h].
        top_k: Number of positive queries assigned per small target.
        small_area_thresh: Area threshold defining small targets.

    Returns:
        Tuple (src_idx, tgt_idx) of 1D LongTensors for auxiliary O2M supervision.
    """
    device = cost_matrix.device
    if gt_boxes_cxcywh.numel() == 0 or cost_matrix.shape[0] == 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty

    gt_area = gt_boxes_cxcywh[:, 2] * gt_boxes_cxcywh[:, 3]
    small_gt_indices = torch.nonzero(gt_area < small_area_thresh, as_tuple=False).squeeze(-1)
    if small_gt_indices.numel() == 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty

    k = min(top_k, cost_matrix.shape[0])
    sub_cost = cost_matrix[:, small_gt_indices]  # (N_pred, N_small)
    _, topk_pred = torch.topk(sub_cost, k=k, dim=0, largest=False)  # (k, N_small)

    src_idx = topk_pred.reshape(-1)
    tgt_idx = small_gt_indices.unsqueeze(0).expand(k, -1).reshape(-1)
    return src_idx, tgt_idx


class AuxiliarySmallO2MLoss(nn.Module):
    """Lightweight auxiliary One-to-Many box + classification loss for small targets
    on the final decoder layer. Disabled automatically during inference.
    """

    def __init__(
        self,
        top_k: int = 2,
        small_area_thresh: float = 0.01,
        loss_weight: float = 0.25,
        l1_weight: float = 5.0,
        cls_weight: float = 1.0,
    ):
        super().__init__()
        self.top_k = top_k
        self.small_area_thresh = small_area_thresh
        self.loss_weight = loss_weight
        self.l1_weight = l1_weight
        self.cls_weight = cls_weight

    def forward(
        self,
        pred_logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        targets: List[Dict[str, torch.Tensor]],
        cost_matrices: List[torch.Tensor],
    ) -> torch.Tensor:
        """Compute auxiliary O2M loss across a batch.

        Args:
            pred_logits: Final decoder logits (B, N_q, num_classes).
            pred_boxes: Final decoder boxes (B, N_q, 4) in normalized [cx, cy, w, h].
            targets: List of length B, each dict containing 'labels' (N_gt,) and 'boxes' (N_gt, 4).
            cost_matrices: List of length B, each cost matrix (N_q, N_gt) detached from matcher.

        Returns:
            Scalar auxiliary O2M loss tensor.
        """
        total_loss = pred_boxes.new_tensor(0.0)
        total_pairs = 0

        for b_idx, (tgt, cost_mat) in enumerate(zip(targets, cost_matrices)):
            gt_boxes = tgt["boxes"]
            gt_labels = tgt["labels"]
            with torch.no_grad():
                src_idx, tgt_idx = build_o2m_small_target_indices(
                    cost_mat.detach(),
                    gt_boxes,
                    top_k=self.top_k,
                    small_area_thresh=self.small_area_thresh,
                )
            if src_idx.numel() == 0:
                continue

            matched_boxes = pred_boxes[b_idx, src_idx]
            target_boxes = gt_boxes[tgt_idx]
            l1_loss = F.l1_loss(matched_boxes, target_boxes, reduction="sum") / 4.0

            matched_logits = pred_logits[b_idx, src_idx]
            target_onehot = F.one_hot(
                gt_labels[tgt_idx], num_classes=matched_logits.shape[-1]
            ).to(matched_logits.dtype)
            cls_loss = F.binary_cross_entropy_with_logits(
                matched_logits, target_onehot, reduction="sum"
            )

            total_loss = total_loss + self.l1_weight * l1_loss + self.cls_weight * cls_loss
            total_pairs += int(src_idx.numel())

        if total_pairs == 0:
            return pred_boxes.new_tensor(0.0)

        return self.loss_weight * (total_loss / max(total_pairs, 1))
