"""Imp3A: Scale-Adaptive Contrastive Denoising (ScaleAdaptiveCDN).

Pure training-time improvement with ZERO inference overhead.
Dynamically scales positive denoising box noise according to each GT box's
normalized area so tiny UAV targets are not pushed to IoU=0 during CDN training.
"""
import torch


def compute_scale_adaptive_noise_ratio(
    boxes_cxcywh: torch.Tensor,
    base_box_noise_scale: float = 1.0,
    ref_area: float = 0.01,
    min_factor: float = 0.25,
    max_factor: float = 1.0,
    gamma: float = 0.25,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute per-GT adaptive positive noise scale factor.

    Args:
        boxes_cxcywh: Normalized GT boxes of shape (..., 4) in [cx, cy, w, h].
        base_box_noise_scale: Original RT-DETR `box_noise_scale` (typically 1.0).
        ref_area: Reference normalized area threshold (0.01 = 1% of image area).
        min_factor: Minimum scaling factor for extremely tiny targets.
        max_factor: Maximum scaling factor (1.0 preserves default behavior on normal objects).
        gamma: Power exponent controlling smoothness of scaling.

    Returns:
        Adaptive noise scale tensor of shape (..., 1).
    """
    w = boxes_cxcywh[..., 2].clamp(min=eps)
    h = boxes_cxcywh[..., 3].clamp(min=eps)
    area = w * h
    factor = torch.clamp((area / ref_area).pow(gamma), min=min_factor, max=max_factor)
    return (base_box_noise_scale * factor).unsqueeze(-1)


def apply_scale_adaptive_cdn_box_noise(
    known_bboxs: torch.Tensor,
    negative_idx: torch.Tensor,
    box_noise_scale: float = 1.0,
    ref_area: float = 0.01,
    min_factor: float = 0.25,
    max_factor: float = 1.0,
    gamma: float = 0.25,
) -> torch.Tensor:
    """Drop-in replacement for the box noise perturbation block in RT-DETR's
    `get_contrastive_denoising_training_group`.

    Args:
        known_bboxs: Tensor of shape (B, N_dn, 4) in normalized [cx, cy, w, h].
        negative_idx: Boolean mask of shape (B, N_dn) or (N_dn,) where True indicates
            negative denoising queries (kept at full noise scale so hard negatives stay hard).
        box_noise_scale: Base RT-DETR box noise scale.

    Returns:
        Perturbed boxes of shape (B, N_dn, 4) clamped to [0, 1].
    """
    if box_noise_scale <= 0.0:
        return known_bboxs

    diff = torch.zeros_like(known_bboxs)
    diff[..., :2] = known_bboxs[..., 2:] * 0.5
    diff[..., 2:] = known_bboxs[..., 2:] * 0.5

    # Standard RT-DETR CDN random sign & uniform magnitude in [0, 1]
    rand_sign = torch.randint_like(known_bboxs, 0, 2, dtype=known_bboxs.dtype) * 2.0 - 1.0
    rand_part = torch.rand_like(known_bboxs)

    if negative_idx.dim() == 1:
        neg_mask = negative_idx.unsqueeze(0).unsqueeze(-1).expand_as(known_bboxs)
    elif negative_idx.dim() == 2:
        neg_mask = negative_idx.unsqueeze(-1).expand_as(known_bboxs)
    else:
        neg_mask = negative_idx

    # Negative queries: [1.0, 2.0] * base_scale; Positive queries: [0.0, 1.0] * adaptive_scale
    pos_scale = compute_scale_adaptive_noise_ratio(
        known_bboxs,
        base_box_noise_scale=box_noise_scale,
        ref_area=ref_area,
        min_factor=min_factor,
        max_factor=max_factor,
        gamma=gamma,
    )
    neg_scale = torch.full_like(pos_scale, float(box_noise_scale))
    effective_scale = torch.where(neg_mask[..., :1], neg_scale, pos_scale)

    rand_part = torch.where(neg_mask, rand_part + 1.0, rand_part)
    delta = rand_sign * rand_part * diff * effective_scale

    # Perturb in xyxy or cxcywh (following RT-DETR official xyxy perturbation to avoid invalid boxes)
    cx, cy, w, h = known_bboxs.unbind(-1)
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    known_xyxy = torch.stack([x1, y1, x2, y2], dim=-1)

    perturbed_xyxy = (known_xyxy + delta).clamp(min=0.0, max=1.0)
    px1, py1, px2, py2 = perturbed_xyxy.unbind(-1)
    # Ensure x2 >= x1 and y2 >= y1
    nx1 = torch.minimum(px1, px2)
    ny1 = torch.minimum(py1, py2)
    nx2 = torch.maximum(px1, px2)
    ny2 = torch.maximum(py1, py2)

    nw = (nx2 - nx1).clamp(min=1e-4)
    nh = (ny2 - ny1).clamp(min=1e-4)
    ncx = (nx1 + nx2) * 0.5
    ncy = (ny1 + ny2) * 0.5
    return torch.stack([ncx, ncy, nw, nh], dim=-1)
