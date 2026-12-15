"""SURE-HNP: post-P3 ring aggregation with joint (V1) or marginal (V2) routing.
Pure PyTorch, no external weights. GT is used only by the training loss and offline diagnostics.
"""

import functools
import math

import torch
import torch.nn.functional as F
from torch import nn

# SURE_MUG_V2
from .mug_math import (
    effective_gates,
    marginal_kl,
    marginal_targets,
    route_probabilities,
)

MODES = ("00", "10", "01", "11")


class RingDW(nn.Module):
    """Only train ring coefficients; execution uses dense masked depthwise convolution."""

    def __init__(self, channels, radius):
        super().__init__()
        self.channels, self.radius = channels, radius
        k = 2 * radius + 1
        idx = [
            i * k + j for i in range(k) for j in range(k) if max(abs(i - radius), abs(j - radius)) == radius
        ]
        self.register_buffer("indices", torch.tensor(idx, dtype=torch.long))
        self.weight = nn.Parameter(torch.empty(channels, len(idx)))
        nn.init.uniform_(self.weight, -1 / math.sqrt(len(idx)), 1 / math.sqrt(len(idx)))

    def kernel(self):
        k = 2 * self.radius + 1
        return (
            self.weight.new_zeros(self.channels, k * k)
            .scatter(1, self.indices.expand(self.channels, -1), self.weight)
            .reshape(self.channels, 1, k, k)
        )

    def forward(self, x):
        return F.conv2d(x, self.kernel(), padding=self.radius, groups=self.channels)


def ring_mean(x, radius):
    """Valid-pixel means, without zero-padding bias; FP32 accumulation."""
    xf = x.float()
    k = 2 * radius + 1

    def sums(a, kk):
        return F.avg_pool2d(a, kk, 1, kk // 2, count_include_pad=True, divisor_override=1)

    ones = torch.ones_like(xf[:, :1])
    s = sums(xf, k) - sums(xf, k - 2)
    n = sums(ones, k) - sums(ones, k - 2)
    return (s / n.clamp_min(1)).to(x.dtype)


class PointProbe(nn.Module):
    """Shared pointwise head: object logit, center offsets, log2 normalized w/h."""

    def __init__(self, c, width=32):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(c, width), nn.LayerNorm(width), nn.SiLU())
        self.head = nn.Linear(width, 5)
        with torch.no_grad():
            self.head.bias[0] = -2.0
            self.head.bias[3:] = -4.0

    def forward(self, x):
        return self.head(self.trunk(x))


class SureTap(nn.Module):
    """E1 identity in deployment. Capture is enabled only by the loss wrapper."""

    def __init__(self, c, probe_width=32):
        super().__init__()
        self.probe = PointProbe(c, probe_width)
        self.capture = False
        self.cache = None
        self.epoch = 0
        self.use_scale = False
        self.use_utility = False

    def forward(self, x):
        if self.capture and self.training:
            self.cache = (x, None, None, None, None)
        return x


class SureHNP(SureTap):
    def __init__(
        self, c, width=16, mode="dynamic", use_scale=False, use_utility=False, alpha=0.1, probe_width=32
    ):
        super().__init__(c, probe_width)
        marginal = mode == "marginal"
        if mode not in ("fixed", "static", "dynamic", "marginal"):
            raise ValueError(mode)
        if (use_scale or use_utility) and mode not in ("dynamic", "marginal"):
            raise ValueError("scale/utility require dynamic route")
        self.mode = mode
        self.use_scale = bool(use_scale)
        self.use_utility = bool(use_utility)
        self.alpha = float(alpha)
        self.project = nn.Conv2d(c, width, 1, bias=False)
        self.norm = nn.GroupNorm(1, width)
        self.near = RingDW(width, 2)
        self.far = RingDW(width, 3)
        self.out = nn.Conv2d(width, c, 1, bias=False)
        if mode == "static":
            self.route_logits = nn.Parameter(torch.zeros(4))
        if mode in ("dynamic", "marginal"):
            self.descriptor = nn.Sequential(nn.Conv2d(6 * width, 32, 1), nn.SiLU())
            if self.use_scale:
                self.scale_head = nn.Conv2d(32, 1, 1)
                nn.init.constant_(self.scale_head.bias, -4.0)
            self.route_head = nn.Conv2d(32 + int(self.use_scale), 2 if marginal else 4, 1)
            nn.init.zeros_(self.route_head.weight)
            nn.init.zeros_(self.route_head.bias)
        self.override = None
        self.record = False
        self.last_stats = None

    def _weights(self, z, *, diagnostic=True):
        b, _, h, w = z.shape
        scale = None
        if self.mode == "fixed":
            logits = z.new_zeros(b, 4, h, w)
        elif self.mode == "static":
            logits = self.route_logits[None, :, None, None].expand(b, -1, h, w)
        else:
            m0 = F.avg_pool2d(z, 3, 1, 1, count_include_pad=False)
            m1 = ring_mean(z, 2)
            m2 = ring_mean(z, 3)
            d = self.descriptor(torch.cat((z, m0, m1, m2, (z - m1).abs(), (z - m2).abs()), 1))
            if self.use_scale:
                scale = self.scale_head(d)
                d = torch.cat((d, ((scale + 4.0) / 4.0).clamp(-3, 3)), 1)
            logits = self.route_head(d)
        if self.mode == "marginal":
            # Keep the 4-channel diagnostic representation off the normal inference path.
            p = route_probabilities(logits) if diagnostic else None
        else:
            p = logits.float().softmax(1).to(z.dtype)
        return p, scale, logits

    def forward(self, x):
        z = self.norm(self.project(x))
        r1 = self.near(z)
        r2 = self.far(z)
        p, scale, logits = self._weights(z, diagnostic=self.record or self.override is not None)
        if self.override is not None:
            if self.training:
                raise RuntimeError("Route interventions are eval-only")
            if self.override in MODES:
                p = torch.zeros_like(p)
                p[:, MODES.index(self.override)] = 1
            elif self.override == "mean":
                p = p.mean((2, 3), keepdim=True).expand_as(p)
            elif self.override == "shuffle":
                b, k, h, w = p.shape
                idx = torch.randperm(h * w, device=p.device)
                p = p.reshape(b, k, -1)[:, :, idx].reshape(b, k, h, w)
            else:
                raise ValueError(self.override)
        if self.mode == "marginal":
            # Direct execution uses two actual gates; p is only a diagnostic view.
            gates = logits.float().sigmoid() if self.override is None else effective_gates(p)
            g1, g2 = gates.to(r1.dtype).split(1, dim=1)
        else:
            g1 = p[:, 1:2] + p[:, 3:4]
            g2 = p[:, 2:3] + p[:, 3:4]
        y = x + self.alpha * self.out(g1 * r1 + g2 * r2)
        if self.capture and self.training:
            self.cache = (x, r1, r2, scale, logits)
        if self.record:
            with torch.no_grad():
                actual = torch.cat((g1, g2), 1).float()
                spatial = actual.var((2, 3), unbiased=False)
                means = actual.mean((2, 3)).double()
                self.last_stats = {
                    "intervention": self.override or "learned",
                    "mode_mean": p.float().mean((0, 2, 3)).cpu().tolist(),
                    "spatial_std": p.float().std((2, 3), unbiased=False).mean(0).cpu().tolist(),
                    "near_mean": float(means[:, 0].mean()),
                    "far_mean": float(means[:, 1].mean()),
                    "gate_spatial_std": spatial.sqrt().mean(0).tolist(),
                    "gate_spatial_var": spatial.mean(0).tolist(),
                    "gate_image_second": means.square().mean(0).tolist(),
                }
        return y


def select_points(boxes, ids, base_logits, neg_per_gt=8, neg_cap=32, empty_neg=16, ignore_cells=1.0):
    """Use transformed normalized xywh; one positive center per occupied cell.
    Collisions retain objectness but omit geometry/scale. Hard negatives are selected
    identically across modes, using detached BASE scores outside expanded GT boxes.
    Returns b,y,x,obj,geo_mask,box_target.
    """
    B, H, W = base_logits.shape
    dev = base_logits.device
    boxes = boxes.detach().to(dev, torch.float32).reshape(-1, 4)
    ids = ids.detach().to(dev).flatten()
    if len(ids) != len(boxes):
        raise ValueError("box/id count mismatch")
    if len(boxes) and not (
        torch.isfinite(boxes).all()
        & (boxes[:, 2:] > 0).all()
        & (boxes <= 1).all()
        & (boxes[:, :2] >= 0).all()
        & (ids == ids.long()).all()
        & (ids >= 0).all()
        & (ids < B).all()
    ):
        raise ValueError("Invalid normalized xywh or batch index")
    if min(neg_per_gt, neg_cap, empty_neg, ignore_cells) < 0:
        raise ValueError("Negative sampling settings")
    grid_y, grid_x = torch.meshgrid(
        (torch.arange(H, device=dev) + 0.5) / H, (torch.arange(W, device=dev) + 0.5) / W, indexing="ij"
    )
    parts = []
    for b in range(B):
        bb = boxes[ids == b]
        flat = (bb[:, 1] * H).floor().long().clamp(0, H - 1) * W + (bb[:, 0] * W).floor().long().clamp(
            0, W - 1
        )
        # Sort once per image. All duplicates are objectness-only, independent of GT order.
        flat, order = flat.sort()
        occupied, counts = torch.unique_consecutive(flat, return_counts=True)
        iy, ix = occupied // W, occupied % W
        first = bb[order[counts.cumsum(0) - counts]]
        target = torch.stack(
            (first[:, 0] * W - ix - 0.5, first[:, 1] * H - iy - 0.5, first[:, 2].log2(), first[:, 3].log2()),
            1,
        )
        target = target.masked_fill((counts > 1)[:, None], 0)
        safe = torch.ones(H, W, device=dev, dtype=torch.bool)
        for v in bb:
            safe &= ~(
                ((grid_x - v[0]).abs() <= v[2] / 2 + ignore_cells / W)
                & ((grid_y - v[1]).abs() <= v[3] / 2 + ignore_cells / H)
            )
        safe.view(-1)[occupied] = False
        idx = safe.flatten().nonzero().flatten()
        k = min(len(idx), min(neg_cap, neg_per_gt * len(bb)) if len(bb) else empty_neg)
        chosen = idx[base_logits[b].detach().flatten()[idx].topk(k).indices]
        cells = torch.cat([occupied, chosen])
        obj = boxes.new_zeros(len(cells))
        obj[: len(occupied)] = 1.0
        geo = torch.cat([counts == 1, counts.new_zeros(k, dtype=torch.bool)])
        parts.append(
            (
                torch.full_like(cells, b),
                cells // W,
                cells % W,
                obj,
                geo,
                torch.cat([target, boxes.new_zeros(k, 4)]),
            )
        )
    return tuple(torch.cat(v) for v in zip(*parts))


def balanced_mean(x, obj):
    """Equal positive/negative group weighting when both groups exist."""
    terms = [x[obj == v].mean() for v in (0, 1) if (obj == v).any()]
    return sum(terms) / len(terms) if terms else x.sum() * 0


@torch.no_grad()
def utility_targets(ell, temperature=0.3, threshold=0.05):
    """Detached KL target and absolute confidence, with no renormalization."""
    if temperature <= 0 or threshold <= 0:
        raise ValueError("invalid temperature/min_gap")
    gap = ell.amax(1) - ell.amin(1)
    conf = (gap / threshold).clamp(0, 1) * (gap >= threshold * 0.25)
    return (-ell / temperature).softmax(1), gap, conf


def probe_errors(tap, x, r1, r2, batch, settings):
    """Shared definition for training and post-forward validation diagnostics."""
    # Hard-negative selection scores computed with the shared probe on base features only.
    # No gradient through sampling or GT-derived routing targets.
    # Disable autocast for the detached scoring pass: otherwise AMP may cache
    # no-grad parameter casts and suppress gradients in the later probe pass.
    with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
        base = tap.probe(x.detach().permute(0, 2, 3, 1).to(next(tap.probe.parameters()).dtype))[
            ..., 0
        ].float()
    b, y, p, obj, geo, target = select_points(
        batch["bboxes"],
        batch["batch_idx"],
        base,
        int(settings.get("neg_per_gt", 8)),
        int(settings.get("neg_cap", 32)),
        int(settings.get("empty_neg", 16)),
        float(settings.get("ignore_cells", 1)),
    )
    feat = x[b, :, y, p]
    variants = [feat]
    if r1 is not None:
        # Exactly equivalent to sampling the four dense feature candidates: shared linear 1x1 without bias.
        w = tap.out.weight[:, :, 0, 0]
        u1 = tap.alpha * F.linear(r1[b, :, y, p], w)
        u2 = tap.alpha * F.linear(r2[b, :, y, p], w)
        variants = [feat, feat + u1, feat + u2, feat + u1 + u2]
    pred = tap.probe(torch.stack(variants, 1)).float()  # [N,M,5]
    cls = F.binary_cross_entropy_with_logits(
        pred[:, :, 0], obj[:, None].expand_as(pred[:, :, 0]), reduction="none"
    )
    box = F.smooth_l1_loss(
        pred[:, :, 1:], target[:, None, :].expand_as(pred[:, :, 1:]), reduction="none", beta=0.25
    ).mean(-1)
    return b, y, p, obj, geo, target, cls, box


def auxiliary_loss(tap, batch, settings, *, return_terms=False):
    if tap.cache is None or tap.probe is None:
        raise RuntimeError("SURE capture missing (external preds or stripped checkpoint?)")
    x, r1, r2, scale, logits = tap.cache
    b, y, p, obj, geo, target, cls, box = probe_errors(tap, x, r1, r2, batch, settings)
    # classification balanced between fg/bg; geometry only unambiguous positives
    cls_loss = balanced_mean(cls.mean(1), obj)
    geo_loss = box[geo].mean() if geo.any() else box.sum() * 0
    probe = cls_loss + geo_loss
    scale_loss = probe.new_zeros(())
    route = probe.new_zeros(())
    q = gap = conf = per = None
    if scale is not None:
        # w,h are already normalized by image width and height.
        t = target[:, 2:].mean(1)
        pred_s = scale[b, 0, y, p].float()
        scale_loss = F.smooth_l1_loss(pred_s[geo], t[geo], beta=0.5) if geo.any() else pred_s.sum() * 0
    if tap.use_utility:
        ell = cls.detach() + box.detach() * geo[:, None]
        if logits.shape[1] == 2:
            q, target_g, gain_g, gap, conf_g = marginal_targets(
                ell,
                float(settings.get("temperature", 0.3)),
                float(settings.get("min_gap", 0.05)),
                settings.get("mug_confidence", "shared"),
            )
            per_g = marginal_kl(logits[b, :, y, p], target_g)
            per = per_g.sum(1)
            conf = conf_g.mean(1)  # legacy aggregate metric only
            route = balanced_mean((per_g * conf_g).sum(1), obj)
        else:
            with torch.no_grad():
                q, gap, conf = utility_targets(
                    ell, float(settings.get("temperature", 0.3)), float(settings.get("min_gap", 0.05))
                )
            logp = logits[b, :, y, p].float().log_softmax(1)
            per = F.kl_div(logp, q, reduction="none").sum(1)
            route = balanced_mean(per * conf, obj)
    warm = int(settings.get("warmup_epochs", 10))
    ramp = max(1, int(settings.get("ramp_epochs", 10)))
    strength = min(1.0, max(0.0, (tap.epoch - warm + 1) / ramp)) if tap.use_utility else 0.0
    weighted_probe = float(settings.get("probe_weight", 0.1)) * probe
    weighted_scale = float(settings.get("scale_weight", 0.1)) * scale_loss
    weighted_route = strength * float(settings.get("utility_weight", 0.1)) * route
    loss = weighted_probe + weighted_scale + weighted_route
    with torch.no_grad():
        metrics = {
            "images": len(x),
            "probe": float(probe.detach()),
            "probe_cls": float(cls_loss.detach()),
            "probe_geo": float(geo_loss.detach()),
            "scale": float(scale_loss.detach()),
            "route": float(route.detach()),
            "route_strength": strength,
            "n_pos": int(obj.sum()),
            "n_neg": int((obj == 0).sum()),
            "n_geo": int(geo.sum()),
        }
        if q is not None and len(q):
            metrics.update(
                utility_q_mean=q.mean(0).tolist(),
                utility_gap=float(gap.mean()),
                utility_entropy=float(torch.special.entr(q).sum(1).mean()),
                confidence=float(conf.mean()),
                active_frac=float((conf > 0).float().mean()),
                kl=float(per.mean()),
                route_weighted=float(route) * strength * float(settings.get("utility_weight", 0.1)),
            )
        if q is not None and len(q) and logits.shape[1] == 2:
            metrics.update(
                mug_target=target_g.mean(0).tolist(),
                mug_abs_gain=gain_g.abs().mean(0).tolist(),
                mug_confidence=conf_g.mean(0).tolist(),
                mug_active=(conf_g > 0).float().mean(0).tolist(),
                mug_kl=per_g.mean(0).tolist(),
            )
        if logits is not None:
            dense = route_probabilities(logits.detach())
            pp = dense[b, :, y, p]
            means = dense.mean((2, 3))
            gates = logits.detach().float().sigmoid() if logits.shape[1] == 2 else effective_gates(dense)
            gate_means = gates.mean((2, 3)).double()
            metrics.update(
                gate_mean=gate_means.mean(0).tolist(),
                gate_image_second=gate_means.square().mean(0).tolist(),
                gate_spatial_var=gates.var((2, 3), unbiased=False).mean(0).tolist(),
            )
            metrics.update(
                p_mean=means.mean(0).tolist(),
                p_image_second=means.square().mean(0).tolist(),
                p_spatial_var=dense.var((2, 3), unbiased=False).mean(0).tolist(),
                gate_saturation=((gates <= 0.01) | (gates >= 0.99)).float().mean((0, 2, 3)).tolist(),
            )
            for name, mask in [("positive", obj == 1), ("negative", obj == 0)]:
                if mask.any():
                    metrics["route_" + name] = pp[mask].mean(0).tolist()
            img_h, img_w = batch["img"].shape[-2:] if "img" in batch else (x.shape[-2] * 8, x.shape[-1] * 8)
            side = 2 ** target[:, 2:].mean(1) * math.sqrt(img_h * img_w)
            metrics["route_by_size"] = {}
            for lo, hi in ((0, 8), (8, 16), (16, 32), (32, 96), (96, float("inf"))):
                mask = geo & (side >= lo) & (side < hi)
                if mask.any():
                    ps = pp[mask]
                    metrics["route_by_size"][f"{lo}-{hi}"] = {
                        "count": int(mask.sum()),
                        "near": float((ps[:, 1] + ps[:, 3]).mean()),
                        "far": float((ps[:, 2] + ps[:, 3]).mean()),
                    }
            if scale is not None and geo.any():
                metrics["scale_mae_log2"] = float((pred_s[geo] - t[geo]).abs().mean())
    if return_terms:
        return loss, metrics, dict(probe=weighted_probe, scale=weighted_scale, utility=weighted_route)
    return loss, metrics


def sure_loss_wrapper(fn):
    @functools.wraps(fn)
    def wrapped(self, batch, preds=None):
        cfg = self.yaml.get("sure_hnp")
        if not cfg or not self.training:
            return fn(self, batch, preds)
        taps = [m for m in self.modules() if isinstance(m, SureTap)]
        if len(taps) != 1 or preds is not None:
            raise RuntimeError("SURE needs exactly one tap and fresh forward in loss")
        tap = taps[0]
        # RTDETRTrainer adds the zero-based epoch, including after a resume.
        if "epoch" in batch:
            tap.epoch = int(batch["epoch"])
        tap.capture = True
        try:
            total, items = fn(self, batch, preds)
            extra, metrics = auxiliary_loss(tap, batch, cfg)
            metrics.update(native=float(total.detach()), auxiliary=float(extra.detach()))
            self.sure_last_metrics = metrics
            return total + extra, items  # preserve host's original three logged losses
        finally:
            tap.capture = False
            tap.cache = None

    return wrapped


def set_epoch(model, epoch):
    for m in model.modules():
        if isinstance(m, SureTap):
            m.epoch = int(epoch)


def strip_aux(model):
    for m in model.modules():
        if isinstance(m, SureTap):
            m.probe = None
            m.cache = None
            m.capture = False
    if hasattr(model, "yaml"):
        model.yaml.pop("sure_hnp", None)
    if hasattr(model, "sure_last_metrics"):
        del model.sure_last_metrics
    set_route(model)
    return model


def set_route(model, mode=None, record=False):
    for m in model.modules():
        if isinstance(m, SureHNP):
            m.override = mode
            m.record = record
            m.last_stats = None
