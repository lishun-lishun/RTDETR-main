"""Seven independent Neck experiments. No custom CUDA operators required.
All multi-scale interfaces use [P3,P4,P5], channels [36,72,144] for HRNet.
N54-57 output a tuple of three BCHW tensors, each 256 channels.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch
from torch import nn
from torch.nn import functional as F


def conv(a, b, k=1, s=1, act=True, groups=1):
    from ultralytics.nn.modules.conv import Conv

    return Conv(a, b, k, s, g=groups, act=act)


def up(x, ref):
    return F.interpolate(x, size=ref.shape[-2:], mode="nearest")


def down(x, ref):
    # Area/average only for context transfer; not a lossless operation.
    if x.shape[-2] == 2 * ref.shape[-2] and x.shape[-1] == 2 * ref.shape[-1]:
        return F.avg_pool2d(x, 2, 2)
    return F.adaptive_avg_pool2d(x, ref.shape[-2:])


def native_repc3(a, b, n=2):
    # Deliberately use the user's actual implementation (not a substitute).
    from ultralytics.nn.modules.block import RepC3

    return RepC3(a, b, n=n, e=0.5)


class NRFeature(nn.Module):
    def __init__(self, index):
        super().__init__()
        self.index = int(index)

    def forward(self, x):
        return x[self.index]


class NativePreservingFusion(nn.Module):
    """N51: fixed native-channel bypass + compressed context, no auxiliary loss."""

    def __init__(self, channels, out=256, evidence=64, context=64, n=2, control=False):
        super().__init__()
        fine, coarse = channels
        if not fine <= evidence < out:
            raise ValueError("invalid evidence width")
        self.keep = conv(fine, fine, act=False) if control else nn.Identity()
        self.extra = conv(fine, evidence - fine, act=False) if evidence > fine else None
        self.local = conv(fine, context, act=False)
        self.coarse = conv(coarse, context, act=False)
        self.fuse = native_repc3(2 * context, out - evidence, n)

    def forward(self, x):
        f, c = x
        pieces = [self.keep(f)]
        if self.extra is not None:
            pieces.append(self.extra(f))
        pieces.append(self.fuse(torch.cat((self.local(f), up(self.coarse(c), f)), 1)))
        return torch.cat(pieces, 1)


class _ConflictSplit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, strength, diag_sink=None):
        ctx.strength = float(strength)
        ctx.diag_sink = diag_sink
        ctx.set_materialize_grads(False)
        return x.view_as(x), x.view_as(x)

    @staticmethod
    def backward(ctx, gd, gp):
        if gd is None:
            return gp, None, None
        if gp is None:
            return gd, None, None
        # Scale each example before dot products for AMP robustness. Preserve dtype.
        # Under DDP, backward runs locally on each rank before AllReduce bucket sync.
        dtype = gd.dtype
        a = gd.flatten(1).float()
        b = gp.flatten(1).float()
        scale = torch.maximum(a.abs().amax(1, keepdim=True), b.abs().amax(1, keepdim=True)).clamp_min(1e-20)
        u = a / scale
        v = b / scale
        u_sq = u.square().sum(1, keepdim=True).clamp_min(1e-20)
        uv = (u * v).sum(1, keepdim=True)
        coef = uv.clamp(max=0.0) / u_sq
        b_proj = b - ctx.strength * coef * a
        if ctx.diag_sink is not None:
            with torch.no_grad():
                v_sq = v.square().sum(1, keepdim=True).clamp_min(1e-20)
                cos_before = (uv / (u_sq.sqrt() * v_sq.sqrt())).squeeze(1)
                bp = (b_proj / scale)
                bp_sq = bp.square().sum(1, keepdim=True).clamp_min(1e-20)
                cos_after = ((u * bp).sum(1, keepdim=True) / (u_sq.sqrt() * bp_sq.sqrt())).squeeze(1)
                ctx.diag_sink.append(
                    {
                        "cos_mean": float(cos_before.mean().item()),
                        "cos_min": float(cos_before.min().item()),
                        "cos_after_mean": float(cos_after.mean().item()),
                        "conflict_rate": float((uv.squeeze(1) < 0).float().mean().item()),
                        "gd_norm": float(a.norm(dim=1).mean().item()),
                        "gp_norm": float(b.norm(dim=1).mean().item()),
                    }
                )
        return (a + b_proj).reshape_as(gd).to(dtype), None, None


class ConflictAwarePAN(nn.Module):
    """N52: direct detection gradient has priority over conflicting PAN gradient."""

    def __init__(self, strength=1.0, diag: bool = False):
        super().__init__()
        self.strength = float(strength)
        if not 0.0 <= self.strength <= 1.0:
            raise ValueError("strength must be in [0,1]")
        self.diag_enabled = bool(diag)
        self.diag_history: List[Dict[str, float]] = []

    def set_diag(self, enabled: bool = True) -> None:
        self.diag_enabled = bool(enabled)

    def pop_diag_summary(self) -> Optional[Dict[str, float]]:
        if not self.diag_history:
            return None
        n = len(self.diag_history)
        keys = self.diag_history[0].keys()
        summary = {k: sum(item[k] for item in self.diag_history) / n for k in keys}
        summary["samples"] = float(n)
        self.diag_history.clear()
        return summary

    def forward(self, x):
        if self.training:
            sink = self.diag_history if self.diag_enabled else None
            return _ConflictSplit.apply(x, self.strength, sink)
        return x, x


class PredictiveResidualFusion(nn.Module):
    """N53: learn prediction on detached targets; detector sees detached predictor.
    The trainer toggles capture_aux only during loss(); no persistent graph in EMA.
    """

    def __init__(self, channels, out=256, width=64, n=2, aux_weight=0.05, residual=True):
        super().__init__()
        fine, coarse = channels
        self.local = conv(fine, width, act=False)
        self.coarse = conv(coarse, width, act=False)
        self.predictor = nn.Conv2d(fine, width, 1, bias=True)
        self.fuse = native_repc3(2 * width, out, n)
        self.aux_weight = float(aux_weight)
        self.residual = bool(residual)
        self.capture_aux = False
        self.pred_aux = None
        self.last_stats: Optional[Dict[str, float]] = None

    def forward(self, x):
        f, c = x
        z = self.coarse(c)
        pred = self.predictor(down(f.detach(), z))
        r = z - pred.detach() if self.residual else z
        if self.training and self.capture_aux:
            # Normalize by target RMS to make the coefficient more interpretable.
            target = z.detach().float()
            denom = target.square().mean().sqrt().clamp_min(1e-3)
            aux = self.aux_weight * F.smooth_l1_loss(pred.float() / denom, target / denom)
            self.pred_aux = aux if self.aux_weight > 0.0 else None
            with torch.no_grad():
                self.last_stats = {
                    "aux_loss": float(aux.detach().item()),
                    "residual_energy": float(r.detach().float().square().mean().item()),
                    "coarse_energy": float(target.square().mean().item()),
                    "target_var": float(target.var(unbiased=False).item()),
                }
        return self.fuse(torch.cat((self.local(f), up(r, f)), 1))


class LocalResidual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.spatial = conv(c, c, 3, groups=c)
        self.mix = conv(c, c, 1, act=False)

    def forward(self, x):
        return x + self.mix(self.spatial(x))


class NativeMessagePyramid(nn.Module):
    """N54 NMP: synchronous adjacent messages at native widths, no FPN/PAN.
    Retains a global AIFI at native P5 width; output adapters only at the end.
    """

    def __init__(self, channels, out=256, rounds=1):
        super().__init__()
        self.channels = tuple(channels)
        from ultralytics.nn.modules.transformer import AIFI

        self.global5 = AIFI(channels[2], 2 * channels[2], 8 if channels[2] % 8 == 0 else 4)
        self.rounds = nn.ModuleList()
        for _ in range(rounds):
            edges = nn.ModuleDict(
                {f"{i}{j}": conv(channels[i], channels[j], act=False) for i, j in [(0, 1), (1, 0), (1, 2), (2, 1)]}
            )
            self.rounds.append(nn.ModuleDict({"edge": edges, "local": nn.ModuleList([LocalResidual(c) for c in channels])}))
        self.gains = nn.Parameter(torch.full((rounds, 4), 0.1))
        self.out = nn.ModuleList([conv(c, out, act=False) for c in channels])

    def forward(self, x):
        z = [x[0], x[1], self.global5(x[2])]
        for r, layer in enumerate(self.rounds):
            messages = [[], [], []]
            for k, (i, j) in enumerate([(0, 1), (1, 0), (1, 2), (2, 1)]):
                # Downsample before projection; upsample after projection.
                m = layer["edge"][f"{i}{j}"](down(z[i], z[j])) if i < j else up(layer["edge"][f"{i}{j}"](z[i]), z[j])
                messages[j].append(self.gains[r, k].tanh() * m)
            z = [layer["local"][j](v + sum(messages[j])) for j, v in enumerate(z)]
        return tuple(p(v) for p, v in zip(self.out, z))


def pos2d(h, w, d, device, dtype):
    if d % 4:
        raise ValueError("latent width divisible by 4")
    y, x = torch.meshgrid(torch.linspace(0, 1, h, device=device), torch.linspace(0, 1, w, device=device), indexing="ij")
    freq = torch.exp(-math.log(10000) * torch.arange(d // 4, device=device) / (d // 4)) * 2 * math.pi
    a = x.reshape(-1, 1) * freq
    b = y.reshape(-1, 1) * freq
    return torch.cat((a.sin(), a.cos(), b.sin(), b.cos()), -1).to(dtype)[None]


class LatentContextPyramid(nn.Module):
    """N55 LCP: read all scales into a small learned token bank; each scale queries it.
    No fixed spatial hub and no sequential FPN/PAN. P3 local path remains dense.
    """

    def __init__(self, channels, out=256, width=64, tokens=32, heads=4):
        super().__init__()
        self.width = width
        self.proj = nn.ModuleList([conv(c, width, act=False) for c in channels])
        self.local = nn.ModuleList([LocalResidual(c) for c in channels])
        self.latent = nn.Parameter(torch.randn(1, tokens, width) * 0.02)
        self.level = nn.Parameter(torch.randn(3, 1, width) * 0.02)
        self.read = nn.MultiheadAttention(width, heads, batch_first=True)
        self.self_attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.readnorm = nn.LayerNorm(width)
        self.latnorm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.write = nn.ModuleList([nn.MultiheadAttention(width, heads, batch_first=True) for _ in channels])
        self.qnorm = nn.ModuleList([nn.LayerNorm(width) for _ in channels])
        self.out = nn.ModuleList([conv(c + width, out, act=False) for c in channels])
        self.gain = nn.Parameter(torch.full((3,), 0.1))

    def forward(self, x):
        maps = [p(v) for p, v in zip(self.proj, x)]
        dense = []
        pooled = []
        for i, z in enumerate(maps):
            b, c, h, w = z.shape
            t = z.flatten(2).transpose(1, 2)
            dense.append(t + pos2d(h, w, c, z.device, z.dtype) + self.level[i].to(z.dtype))
            # Only token-bank reads are pooled; local output path keeps native resolution.
            a = F.adaptive_avg_pool2d(z, (min(h, 20), min(w, 20)))
            pooled.append(a.flatten(2).transpose(1, 2) + pos2d(*a.shape[-2:], c, z.device, z.dtype) + self.level[i].to(z.dtype))
        lat = self.read_context(pooled)
        outputs = []
        for i, (v, t) in enumerate(zip(x, dense)):
            msg = self.write[i](self.qnorm[i](t), lat, lat, need_weights=False)[0]
            msg = msg.transpose(1, 2).reshape(v.size(0), self.width, *v.shape[-2:])
            outputs.append(self.out[i](torch.cat((self.local[i](v), self.gain[i].tanh() * msg), 1)))
        return tuple(outputs)

    def read_context(self, pooled):
        kv = torch.cat(pooled, 1)
        q = self.latent.to(kv.dtype).expand(kv.size(0), -1, -1)
        lat = self.readnorm(q + self.read(q, kv, kv, need_weights=False)[0])
        lat = self.latnorm(lat + self.self_attn(lat, lat, lat, need_weights=False)[0])
        return lat + self.ff(lat)


class CellResidualPyramid(LatentContextPyramid):
    """N58: query shared context per cell and retain within-cell projected detail."""

    def __init__(self, channels, out=256, width=64, tokens=32, heads=4, detail=True):
        super().__init__(channels, out, width, tokens, heads)
        self.detail = detail

    @staticmethod
    def restore(z, mean, message, stride, detail):
        if stride == 1:
            return message
        # Each cell receives a constant shift, including partial cells at odd edges.
        shift = message - mean if detail else message
        expanded = F.interpolate(shift, scale_factor=stride, mode="nearest")
        expanded = expanded[..., :z.shape[-2], :z.shape[-1]]
        return z + expanded if detail else expanded

    def forward(self, x):
        strides = (4, 2, 1)
        maps = []
        means = []
        queries = []
        for i, (v, stride) in enumerate(zip(x, strides)):
            z = self.proj[i](v)
            mean = F.avg_pool2d(z, stride, stride, ceil_mode=True, count_include_pad=False) if stride > 1 else z
            maps.append(z)
            means.append(mean)
            pos = pos2d(*mean.shape[-2:], self.width, z.device, z.dtype)
            queries.append(mean.flatten(2).transpose(1, 2) + pos + self.level[i].to(z.dtype))

        lat = self.read_context(queries)
        outputs = []
        for i, (v, query) in enumerate(zip(x, queries)):
            message = self.write[i](self.qnorm[i](query), lat, lat, need_weights=False)[0]
            message = message.transpose(1, 2).reshape_as(means[i])
            context = self.restore(maps[i], means[i], message, strides[i], self.detail)
            features = torch.cat((self.local[i](v), self.gain[i].tanh() * context), dim=1)
            outputs.append(self.out[i](features))
        return tuple(outputs)


class PhaseDown(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.proj = conv(4 * a, b, act=False)

    def forward(self, x, ref):
        if x.shape[-2:] != (2 * ref.shape[-2], 2 * ref.shape[-1]):
            raise ValueError("PhaseDown requires exact factor 2; use stride-32-aligned input")
        return self.proj(F.pixel_unshuffle(x, 2))


class DetailSemanticPyramid(nn.Module):
    """N56 DSEP: independent detail-upward and semantic-downward chains.
    No feedback from merged detection outputs into either chain.
    """

    def __init__(self, channels, out=256, width=64, detail_out=96):
        super().__init__()
        self.dp = nn.ModuleList([conv(c, width) for c in channels])
        self.sp = nn.ModuleList([conv(c, width) for c in channels])
        self.dd = nn.ModuleList([PhaseDown(width, width) for _ in range(2)])
        self.dmix = nn.ModuleList([LocalResidual(width) for _ in channels])
        self.smix = nn.ModuleList([LocalResidual(width) for _ in channels])
        from ultralytics.nn.modules.transformer import AIFI

        self.global5 = AIFI(width, 2 * width, 4)
        self.dout = nn.ModuleList([conv(width, detail_out, act=False) for _ in channels])
        self.sout = nn.ModuleList([conv(width, out - detail_out, act=False) for _ in channels])
        self.ds_gain = nn.Parameter(torch.full((2,), 0.1))
        self.ss_gain = nn.Parameter(torch.full((2,), 0.1))

    def forward(self, x):
        d = [p(v) for p, v in zip(self.dp, x)]
        s = [p(v) for p, v in zip(self.sp, x)]
        d[0] = self.dmix[0](d[0])
        for i in (1, 2):
            d[i] = self.dmix[i](d[i] + self.ds_gain[i - 1].tanh() * self.dd[i - 1](d[i - 1], d[i]))
        s[2] = self.smix[2](self.global5(s[2]))
        for i in (1, 0):
            s[i] = self.smix[i](s[i] + self.ss_gain[i].tanh() * up(s[i + 1], s[i]))
        return tuple(torch.cat((a(u), b(v)), 1) for a, b, u, v in zip(self.dout, self.sout, d, s))


class LiftPair(nn.Module):
    """Triangular prediction/update pair; exactly invertible in latent space.
    Projectors before/after this pair need not be invertible.
    """

    def __init__(self, width):
        super().__init__()
        self.pred = conv(width, width, 3, act=False)
        self.update = PhaseDown(width, width)
        self.pgain = nn.Parameter(torch.tensor(0.1))
        self.ugain = nn.Parameter(torch.tensor(0.1))

    def forward(self, f, c):
        r = f - self.pgain.tanh() * up(self.pred(c), f)
        u = c + self.ugain.tanh() * self.update(r, c)
        return r, u

    def inverse(self, r, u):
        c = u - self.ugain.tanh() * self.update(r, u)
        f = r + self.pgain.tanh() * up(self.pred(c), r)
        return f, c


class LiftingPyramid(nn.Module):
    """N57 LIP: multilevel lifting factorization, local residual + updated context.
    Global context is applied to the final coarse state after factorization.
    """

    def __init__(self, channels, out=256, width=64):
        super().__init__()
        self.inp = nn.ModuleList([conv(c, width, act=False) for c in channels])
        self.l34 = LiftPair(width)
        self.l45 = LiftPair(width)
        from ultralytics.nn.modules.transformer import AIFI

        self.global5 = AIFI(width, 2 * width, 4)
        self.out = nn.ModuleList([conv(c + width, out, act=False) for c in channels])

    def forward(self, x):
        a, b, c = [p(v) for p, v in zip(self.inp, x)]
        r3, u4 = self.l34(a, b)
        r4, u5 = self.l45(u4, c)
        z = [r3, r4, self.global5(u5)]
        return tuple(p(torch.cat((v, h), 1)) for p, v, h in zip(self.out, x, z))
