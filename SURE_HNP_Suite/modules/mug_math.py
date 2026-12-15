"""MUG-V2 math: four candidate utilities, two effective gates. Pure PyTorch."""

import torch
import torch.nn.functional as F


def route_probabilities(logits):
    """B,K,H,W -> diagnostic 4-mode probabilities in FP32, order 00/10/01/11."""
    x = logits.float()
    if x.shape[1] == 4:
        return x.softmax(1)
    if x.shape[1] != 2:
        raise ValueError("Expected two marginal or four joint logits")
    a, b = x.sigmoid().split(1, dim=1)
    return torch.cat(((1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b), dim=1)


def effective_gates(p):
    return torch.stack((p[:, 1] + p[:, 3], p[:, 2] + p[:, 3]), dim=1)


@torch.no_grad()
def marginal_targets(ell, temperature=0.3, min_gap=0.05, confidence="shared"):
    """Return detached Gibbs target, marginal labels, free-energy gains, confidence.
    Stable logsumexp; no max-gap renormalization or batch-dependent temperature.
    confidence='shared' reproduces V1 cutoff; 'per_gate' is an exploratory ablation.
    """
    if ell.ndim != 2 or ell.shape[1] != 4 or temperature <= 0 or min_gap <= 0:
        raise ValueError("Invalid utility target arguments")
    if confidence not in ("shared", "per_gate"):
        raise ValueError(confidence)
    ell = ell.detach().float()
    if not torch.isfinite(ell).all():
        raise FloatingPointError("Nonfinite candidate loss")
    # Subtract minimum before scaling to avoid large common offsets.
    s = -(ell - ell.amin(1, keepdim=True)) / temperature
    q = s.softmax(1)
    d1 = torch.logsumexp(s[:, [1, 3]], 1) - torch.logsumexp(s[:, [0, 2]], 1)
    d2 = torch.logsumexp(s[:, [2, 3]], 1) - torch.logsumexp(s[:, [0, 1]], 1)
    d = torch.stack((d1, d2), 1)
    target = d.sigmoid()
    gain = d * temperature
    gap = ell.amax(1) - ell.amin(1)
    strength = gap[:, None].expand_as(gain) if confidence == "shared" else gain.abs()
    weight = (strength / min_gap).clamp(0, 1) * (strength >= min_gap * 0.25)
    return q, target, gain, gap, weight


def marginal_kl(logits, target):
    """Unweighted per-gate KL, fp32. Stable for saturated logits/labels.
    BCE minus target entropy; gradient sigmoid(logit)-target. No gradient into labels.
    """
    x, q = logits.float(), target.detach().float()
    if x.shape != q.shape or x.shape[-1] != 2:
        raise ValueError("Expected matched [N,2] tensors")
    bce = F.binary_cross_entropy_with_logits(x, q, reduction="none")
    return bce - torch.special.entr(q) - torch.special.entr(1 - q)
