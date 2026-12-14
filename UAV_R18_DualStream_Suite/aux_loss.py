"""Training-only P2 stride-4 auxiliary supervision loss (GT-only, zero external data/teachers).

Targets live on the stride-4 grid (160x160 for 640x640 input), cell centres at ((j+0.5)*4, (i+0.5)*4):

  1) heat   : CenterNet-style Gaussian focal heatmap Y_ij = max_k exp(-((x_j-cx_k)^2+(y_i-cy_k)^2)/(2*sigma_k^2)),
              with exact peak Y[b_k, qy_k, qx_k] = 1 at q = floor(c / 4).
              Penalty-reduced focal loss (alpha=2, beta=4), normalised by max(N_pos, 1).
  2) offset : Continuous sub-cell centre offset at peak cell q = (qx, qy):
              o* = c/4 - q - 0.5 in [-0.5, 0.5)^2, supervised with L1 loss.
  3) ltrb   : Smooth positive distances d_hat = softplus(z_ltrb) + 0.05 (in stride-4 grid units)
              from peak cell centre (qx+0.5, qy+0.5) to the four continuous GT box edges (x1, y1, x2, y2).
              Supervised jointly by scale-weighted GIoU loss (coupling all 4 edges & aspect ratio) plus
              0.5 * log-space L1 distance loss, weighted by w_k = 1 / (1 + (max(w_px, h_px) / 48.0)^2)
              so tiny/small UAVs receive full weight while rare oversized targets exceeding shallow
              receptive fields are smoothly down-weighted.

Empty-label batches contribute background focal supervision on heat and exact connected 0.0 on offset/ltrb.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

STRIDE = 4
MIN_DIST = 0.05


def gaussian_radius(h: torch.Tensor, w: torch.Tensor, min_overlap: float = 0.7) -> torch.Tensor:
    """Vectorised CornerNet Gaussian radius."""
    a1, b1 = 1.0, h + w
    c1 = w * h * (1.0 - min_overlap) / (1.0 + min_overlap)
    r1 = (b1 + torch.sqrt((b1 ** 2 - 4.0 * a1 * c1).clamp_min(1e-8))) / 2.0
    a2, b2 = 4.0, 2.0 * (h + w)
    c2 = (1.0 - min_overlap) * w * h
    r2 = (b2 + torch.sqrt((b2 ** 2 - 4.0 * a2 * c2).clamp_min(1e-8))) / 2.0
    a3, b3 = 4.0 * min_overlap, -2.0 * min_overlap * (h + w)
    c3 = (min_overlap - 1.0) * w * h
    r3 = (b3 + torch.sqrt((b3 ** 2 - 4.0 * a3 * c3).clamp_min(1e-8))) / 2.0
    return torch.minimum(torch.minimum(r1, r2), r3)


@torch.no_grad()
def build_targets(bboxes: torch.Tensor, batch_idx: torch.Tensor, bs: int, H: int, W: int, img_hw: tuple[int, int]):
    """Build stride-4 supervision targets from normalised xywh GT boxes."""
    dev = bboxes.device
    heat = torch.zeros(bs, 1, H, W, device=dev, dtype=torch.float32)
    if bboxes.numel() == 0:
        empty = torch.zeros(0, device=dev, dtype=torch.long)
        z2 = torch.zeros(0, 2, device=dev, dtype=torch.float32)
        z4 = torch.zeros(0, 4, device=dev, dtype=torch.float32)
        z1 = torch.zeros(0, device=dev, dtype=torch.float32)
        return heat, empty, empty, empty, z2, z4, z4, z1

    ih, iw = img_hw
    cx = bboxes[:, 0] * iw / STRIDE
    cy = bboxes[:, 1] * ih / STRIDE
    bw = (bboxes[:, 2] * iw / STRIDE).clamp_min(1e-3)
    bh = (bboxes[:, 3] * ih / STRIDE).clamp_min(1e-3)
    qx = cx.floor().long().clamp(0, W - 1)
    qy = cy.floor().long().clamp(0, H - 1)
    sigma = (gaussian_radius(bh, bw) / 3.0).clamp_min(0.5)

    ys = torch.arange(H, device=dev, dtype=torch.float32) + 0.5
    xs = torch.arange(W, device=dev, dtype=torch.float32) + 0.5
    for k in range(bboxes.shape[0]):
        b = int(batch_idx[k])
        g = torch.exp(-((xs[None, :] - cx[k]) ** 2 + (ys[:, None] - cy[k]) ** 2) / (2.0 * sigma[k] ** 2))
        heat[b, 0] = torch.maximum(heat[b, 0], g)
    heat[batch_idx.long(), 0, qy, qx] = 1.0

    pcx, pcy = qx.float() + 0.5, qy.float() + 0.5
    off = torch.stack((cx - qx.float() - 0.5, cy - qy.float() - 0.5), dim=1)
    x1, y1 = cx - 0.5 * bw, cy - 0.5 * bh
    x2, y2 = cx + 0.5 * bw, cy + 0.5 * bh
    gt_xyxy = torch.stack((x1, y1, x2, y2), dim=1)
    ltrb_dist = torch.stack((pcx - x1, pcy - y1, x2 - pcx, y2 - pcy), dim=1).clamp_min(MIN_DIST)

    # Receptive-field scale weight: full weight (~1.0) on tiny/small UAVs, smooth decay on >48 px targets
    max_side_px = torch.maximum(bw, bh) * STRIDE
    scale_w = 1.0 / (1.0 + (max_side_px / 48.0) ** 2)
    return heat, batch_idx.long(), qy, qx, off, ltrb_dist, gt_xyxy, scale_w


def focal_heat(logit: torch.Tensor, target: torch.Tensor, alpha: float = 2.0, beta: float = 4.0) -> torch.Tensor:
    p = logit.sigmoid().clamp(1e-4, 1.0 - 1e-4)
    pos = target.eq(1.0).to(logit.dtype)
    neg = 1.0 - pos
    pos_loss = -(torch.log(p) * ((1.0 - p) ** alpha) * pos).sum()
    neg_loss = -(torch.log(1.0 - p) * (p ** alpha) * ((1.0 - target) ** beta) * neg).sum()
    return (pos_loss + neg_loss) / pos.sum().clamp_min(1.0)


def giou_xyxy_1d(pred_xyxy: torch.Tensor, gt_xyxy: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Exact differentiable GIoU for paired boxes [N, 4] in xyxy format."""
    ix1 = torch.maximum(pred_xyxy[:, 0], gt_xyxy[:, 0])
    iy1 = torch.maximum(pred_xyxy[:, 1], gt_xyxy[:, 1])
    ix2 = torch.minimum(pred_xyxy[:, 2], gt_xyxy[:, 2])
    iy2 = torch.minimum(pred_xyxy[:, 3], gt_xyxy[:, 3])
    inter = (ix2 - ix1).clamp_min(0.0) * (iy2 - iy1).clamp_min(0.0)

    ap = (pred_xyxy[:, 2] - pred_xyxy[:, 0]).clamp_min(0.0) * (pred_xyxy[:, 3] - pred_xyxy[:, 1]).clamp_min(0.0)
    ag = (gt_xyxy[:, 2] - gt_xyxy[:, 0]).clamp_min(0.0) * (gt_xyxy[:, 3] - gt_xyxy[:, 1]).clamp_min(0.0)
    union = ap + ag - inter + eps
    iou = inter / union

    cx1 = torch.minimum(pred_xyxy[:, 0], gt_xyxy[:, 0])
    cy1 = torch.minimum(pred_xyxy[:, 1], gt_xyxy[:, 1])
    cx2 = torch.maximum(pred_xyxy[:, 2], gt_xyxy[:, 2])
    cy2 = torch.maximum(pred_xyxy[:, 3], gt_xyxy[:, 3])
    c_area = (cx2 - cx1).clamp_min(0.0) * (cy2 - cy1).clamp_min(0.0) + eps
    return iou - (c_area - union) / c_area


def p2_aux_loss(
    aux,
    batch: dict,
    img_hw: tuple[int, int],
    w_heat: float = 1.0,
    w_off: float = 1.0,
    w_ltrb: float = 1.5,
    dtype: torch.dtype = torch.float32,
):
    """Compute stride-4 P2 auxiliary supervision loss (heatmap + sub-cell offset + scale-weighted GIoU/log-L1)."""
    heat_logit, off_pred, ltrb_raw = aux
    bs, _, H, W = heat_logit.shape
    heat_logit = heat_logit.to(dtype)
    off_pred = off_pred.to(dtype)
    ltrb_raw = ltrb_raw.to(dtype)

    bboxes = batch["bboxes"].to(heat_logit.device).float()
    bidx = batch["batch_idx"].to(heat_logit.device).view(-1)
    heat_t, b, qy, qx, off_t, ltrb_dist_t, gt_xyxy, scale_w = build_targets(bboxes, bidx, bs, H, W, img_hw)
    heat_t = heat_t.to(dtype)
    off_t = off_t.to(dtype)
    ltrb_dist_t = ltrb_dist_t.to(dtype)
    gt_xyxy = gt_xyxy.to(dtype)
    scale_w = scale_w.to(dtype)

    l_heat = focal_heat(heat_logit, heat_t)
    if b.numel() > 0:
        n = float(b.numel())
        l_off = F.l1_loss(off_pred[b, :, qy, qx], off_t, reduction="sum") / n

        d_pred = F.softplus(ltrb_raw[b, :, qy, qx]) + MIN_DIST
        pcx = qx.to(dtype) + 0.5
        pcy = qy.to(dtype) + 0.5
        pred_xyxy = torch.stack((
            pcx - d_pred[:, 0],
            pcy - d_pred[:, 1],
            pcx + d_pred[:, 2],
            pcy + d_pred[:, 3],
        ), dim=1)
        loss_giou = 1.0 - giou_xyxy_1d(pred_xyxy, gt_xyxy)
        loss_log = F.l1_loss(torch.log(d_pred), torch.log(ltrb_dist_t), reduction="none").mean(dim=1)
        w_norm = scale_w.sum().clamp_min(1e-6)
        l_ltrb = ((loss_giou + 0.5 * loss_log) * scale_w).sum() / w_norm
    else:
        l_off = off_pred.sum() * 0.0
        l_ltrb = ltrb_raw.sum() * 0.0

    total = w_heat * l_heat + w_off * l_off + w_ltrb * l_ltrb
    return total, torch.stack((l_heat.detach(), l_off.detach(), l_ltrb.detach()))
