"""Prototype: Phase-Split Convolution front (stem, S2, S3) on the ultralytics R18. C - C/P channels see phase 0 and read everything; C/P channels see P phases with shared weights."""
import torch, torch.nn as nn, torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval
R = None  # b channels = C / R; None means R = P (multiply-adds conserved)
SHIFTS = {2: ((0, 0), (1, 1)), 4: ((0, 0), (1, 0), (0, 1), (1, 1))}
class Layer(nn.Module):
    def __init__(s, i, o, k, st, P, act=True, first=False):
        super().__init__(); q = R or P; b = o // q; kw = dict(kernel_size=k, stride=st, padding=k // 2, bias=False); s.first, s.act = first, act
        s.a, s.na, s.b, s.nb = nn.Conv2d(i, o - b, **kw), nn.BatchNorm2d(o - b), nn.Conv2d(i if first else i // q, b, **kw), nn.BatchNorm2d(b)
    def fuse(s): s.a, s.na, s.b, s.nb = fuse_conv_bn_eval(s.a, s.na), nn.Identity(), fuse_conv_bn_eval(s.b, s.nb), nn.Identity()
    def forward(s, a, b):
        x = a if s.first else torch.cat([a, b[:len(a)]], 1); a, b = s.na(s.a(x)), s.nb(s.b(b)); return (F.relu(a), F.relu(b)) if s.act else (a, b)
class Block(nn.Module):
    def __init__(s, i, o, st, short, P): super().__init__(); s.c1, s.c2, s.st, s.sh = Layer(i, o, 3, st, P), Layer(o, o, 3, 1, P, False), st, None if short else Layer(i, o, 1, 1, P, False)
    def forward(s, a, b):
        ya, yb = s.c2(*s.c1(a, b))
        if s.st == 2: a, b = F.avg_pool2d(a, 2), F.avg_pool2d(b, 2)
        if s.sh is not None: a, b = s.sh(a, b)
        return F.relu(ya + a), F.relu(yb + b)
class PSCFront(nn.Module):
    def __init__(s, P=2, same=False):
        super().__init__(); s.P, s.same = P, same; s.stem = nn.ModuleList([Layer(3, 32, 3, 2, P, first=True), Layer(32, 32, 3, 1, P), Layer(32, 64, 3, 1, P)])
        s.blocks = nn.ModuleList([Block(64, 64, 1, False, P), Block(64, 64, 1, True, P), Block(64, 128, 2, False, P), Block(128, 128, 1, True, P)])
    def fuse(s): [m.fuse() for m in s.modules() if isinstance(m, Layer)]
    def forward(s, x):
        n, _, h, w = x.shape; a = b = x
        if not s.same: p = F.pad(x, (0, 1, 0, 1), mode="replicate"); b = torch.cat([p[:, :, dy:dy + h, dx:dx + w] for dx, dy in SHIFTS[s.P]])
        for l in s.stem: a, b = l(a, b)
        a, b = F.max_pool2d(a, 3, 2, 1), F.max_pool2d(b, 3, 2, 1)
        for l in s.blocks: a, b = l(a, b)
        return torch.cat([a, b if s.same else b.view(s.P, n, *b.shape[1:]).mean(0)], 1)
class Skip(nn.Module):
    def forward(s, x): return x
def attach(model, P=2, same=False, ratio=None):
    global R
    R, L = ratio, model.model
    for i in range(6): m = PSCFront(P, same) if i == 0 else Skip(); m.f, m.i, m.type, m.np = -1, i, type(m).__name__, 0; L[i] = m
