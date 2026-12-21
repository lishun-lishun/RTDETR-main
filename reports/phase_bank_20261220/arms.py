"""Candidate structures for screen.py. kind = parts joined by '+':
  pb:<at>:<set>[:mean]  phase bank: layers up to <at> run with SHARED weights on shifted copies and are merged (soft content-dependent choice of the phase, starts as the mean)
  ... :hm / :pc         PhaseMerge / PhaseConv + PhaseMerge of phase_conv.py
  x2:<at>               compute control: the same layers run twice on the SAME phase (two identical copies), same merge
  psd                   the PSD stem of PhaseFDR_Suite
  lite                  S2 keeps only its first block (to pay for the second phase); write it before pb
  tdn                   the PAN-free neck of PhaseFDR_Suite
  mb, bt, a16           see reports/second_view_20261221/parts.py"""
import torch, torch.nn as nn, torch.nn.functional as F
SETS = {"2d": [(0, 0), (1, 1)], "2a": [(1, 0), (0, 1)], "22": [(0, 0), (1, 0), (0, 1), (1, 1)], "3d": [(0, 0), (1, 1), (2, 2)], "same": [(0, 0), (0, 0)]}
AT = {"pool": 4, "s21": 5, "s2": 6, "s3": 7}
class Null(nn.Module):
    def forward(s, x): return x
class Merge(nn.Module):
    """softmax over the phases, per position and channel; zero-init, so it starts as the plain mean"""
    def __init__(s, c, r=2):
        super().__init__(); s.net = nn.Sequential(nn.Conv2d(c, c // r, 1), nn.GroupNorm(8, c // r), nn.ReLU(), nn.Conv2d(c // r, c // r, 3, 1, 1, groups=c // r), nn.Conv2d(c // r, c, 1)); nn.init.zeros_(s.net[-1].weight); nn.init.zeros_(s.net[-1].bias)
    def forward(s, f): K, B = f.shape[:2]; w = s.net(f.flatten(0, 1)).view_as(f).float().softmax(0).to(f.dtype); return (w * f).sum(0)
class Bank(nn.Module):
    def __init__(s, ops, shifts, c, learn=True): super().__init__(); s.ops, s.shifts, s.merge = nn.Sequential(*ops), shifts, Merge(c) if learn else None
    def forward(s, x):
        H, W = x.shape[2:]; y = torch.cat([x if d == (0, 0) else F.pad(x, (d[0], 0, d[1], 0), mode="replicate")[:, :, :H, :W] for d in s.shifts])
        y = s.ops(y); y = y.view(len(s.shifts), len(x), *y.shape[1:]); return s.merge(y) if s.merge is not None else y.mean(0)
def attach(model, kind):
    L, dev, new = model.model, next(model.parameters()).device, []; pan = [L[22], L[25]]
    for part in kind.split("+"):
        p = part.split(":")
        if p[0] == "lite": L[4].blocks = nn.ModuleList(L[4].blocks[:1]); continue  # S2 with one block; must come before pb
        if p[0] in ("pb", "x2"):
            at, shifts = p[1], SETS["same" if p[0] == "x2" else p[2]]; front = [L[0], L[1], L[2], L[3], *L[4].blocks]; n = AT[at]
            if at == "s3": front += list(L[5].blocks)
            if at == "s2": assert len(front) in (5, 6)
            k = len(front) if at in ("s2", "s3") else n
            with torch.random.fork_rng(devices=[]): torch.random.default_generator.manual_seed(7); b = Bank(front[:k], shifts, 128 if at == "s3" else 64, "mean" not in p).to(dev)
            if "hm" in p or "pc" in p:  # hm: PhaseMerge; pc: PhaseConv in every layer after the first one, with PhaseMerge
                import phase_conv
                assert len(shifts) == 2
                with torch.random.fork_rng(devices=[]): b.merge = phase_conv.PhaseMerge(128 if at == "s3" else 64).to(dev)
                if "pc" in p: b.converted = sum(phase_conv.convert(m) for m in list(b.ops)[1:])
            slot = {"pool": 3, "s21": 3, "s2": 4, "s3": 5}[at]; rest = L[4].blocks[1:] if at == "s21" else None
            for i in range(slot + 1):
                m = b if i == 0 else Null().to(dev); m.f, m.i, m.type, m.np = -1, i, type(m).__name__, 0; L[i] = m
            if rest is not None: L[4].blocks = nn.ModuleList(rest)
            model.phase_offset = tuple(sum(d[a] for d in shifts) / len(shifts) / 640 for a in (0, 1)); new += list(b.merge.parameters()) if b.merge is not None else []
        elif p[0] in ("psd", "tdn"):
            from PhaseFDR_Suite import core
            if p[0] == "psd": core._attach_psd(model, "full"); model.to(dev)
            else:
                core._attach_tdn(model, 0); model.to(dev); new += list(L[22].parameters()) + list(L[25].parameters())
        else:
            import sys; sys.path.insert(0, "reports/second_view_20261221"); import parts; new += parts.attach(model, part, pan)
    return new
