# -*- coding: utf-8 -*-
"""
Shared mathematical and AMP-safe utilities for the 5 RT-DETR post-Encoder backend innovations (`rtdetr_imp3_v2`).
All nonlinear / power / softmax / KL / Wasserstein primitives run in FP32 (`autocast(enabled=False)`)
to guarantee zero FP16 overflow/underflow under AMP.
"""

from __future__ import annotations

import contextlib
import torch
import torch.nn as nn

from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.ops import xywh2xyxy


def fp32_autocast_disabled(tensor: torch.Tensor):
    """Return a device-appropriate `torch.amp.autocast(..., enabled=False)` context."""
    dev_type = tensor.device.type if tensor.device.type in ("cuda", "cpu", "xpu", "mps") else "cpu"
    return torch.amp.autocast(dev_type, enabled=False)


def compute_nwd_xywh(box1: torch.Tensor, box2: torch.Tensor, const: float = 0.025, eps: float = 1e-8) -> torch.Tensor:
    """
    Compute Normalized Wasserstein Distance (NWD) similarity in (0, 1] between normalized `xywh` boxes.

    Uses `W2 = sqrt((cx1-cx2)^2 + (cy1-cy2)^2 + 0.25*((w1-w2)^2 + (h1-h2)^2) + eps)` so gradients stay
    bounded and finite even when `box1 == box2`, executing strictly in FP32.
    """
    with fp32_autocast_disabled(box1):
        b1 = box1.float()
        b2 = box2.float()
        dx = b1[..., 0] - b2[..., 0]
        dy = b1[..., 1] - b2[..., 1]
        dw = b1[..., 2] - b2[..., 2]
        dh = b1[..., 3] - b2[..., 3]
        w2_sq = dx * dx + dy * dy + 0.25 * (dw * dw + dh * dh)
        return torch.exp(-torch.sqrt(w2_sq + eps) / max(float(const), 1e-6))


def compute_pairwise_iou_xywh(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """
    Compute pairwise IoU matrix `[N, M]` between normalized `xywh` box tensors `[N, 4]` and `[M, 4]` in FP32.
    """
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros((boxes1.shape[0], boxes2.shape[0]), device=boxes1.device, dtype=torch.float32)
    with fp32_autocast_disabled(boxes1):
        b1 = xywh2xyxy(boxes1.float())
        b2 = xywh2xyxy(boxes2.float())
        lt = torch.maximum(b1[:, None, :2], b2[None, :, :2])
        rb = torch.minimum(b1[:, None, 2:], b2[None, :, 2:])
        wh = (rb - lt).clamp_(min=0.0)
        inter = wh[..., 0] * wh[..., 1]
        area1 = (b1[:, 2] - b1[:, 0]).clamp_(min=0.0) * (b1[:, 3] - b1[:, 1]).clamp_(min=0.0)
        area2 = (b2[:, 2] - b2[:, 0]).clamp_(min=0.0) * (b2[:, 3] - b2[:, 1]).clamp_(min=0.0)
        union = area1[:, None] + area2[None, :] - inter + eps
        return inter / union


def split_gt_by_image(gt_bboxes: torch.Tensor, gt_cls: torch.Tensor, gt_groups: list[int]):
    """Split concatenated batch GTs into per-image lists of `(bboxes_b, cls_b, start_offset)`."""
    out = []
    offset = 0
    for count in gt_groups:
        n = int(count)
        out.append((gt_bboxes[offset : offset + n], gt_cls[offset : offset + n], offset))
        offset += n
    return out


__all__ = [
    "fp32_autocast_disabled",
    "compute_nwd_xywh",
    "compute_pairwise_iou_xywh",
    "split_gt_by_image",
]
