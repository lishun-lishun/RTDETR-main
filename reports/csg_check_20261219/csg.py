"""Rebuild of the pasted CSG-ScratchNet description, used only to check its parameter, FLOP and latency claims."""
import torch, torch.nn as nn, torch.nn.functional as F
from ultralytics.nn.modules.block import ConvNormLayer as C
class EMD(nn.Module):  # MaxPool + conv3x3(64->32, s2) - conv1x1(32->64), no final activation
    def __init__(s): super().__init__(); s.pool = nn.MaxPool2d(3, 2, 1); s.a = C(64, 32, 3, 2, act="relu"); s.b = C(32, 64, 1, 1)
    def forward(s, x): return s.pool(x) + s.b(s.a(x))
class Block(nn.Module):
    def __init__(s, i, o, st):
        super().__init__(); s.a = C(i, o, 3, st, act="relu"); s.b = C(o, o, 3, 1); s.s = None if st == 1 and i == o else C(i, o, 3, st)
    def forward(s, x): return F.relu(s.b(s.a(x)) + (x if s.s is None else s.s(x)))
class CSRB(nn.Module):  # reduce r=0.5, core 3x3 and two cascaded 5x5 depthwise surrounds, gate from the surround
    def __init__(s, c):
        super().__init__(); h = c // 2; s.r = C(c, h, 1, 1, act="relu"); s.core = C(h, h, 3, 1)
        s.d = nn.Sequential(nn.Conv2d(h, h, 5, 1, 2, groups=h, bias=False), nn.Conv2d(h, h, 5, 1, 2, groups=h, bias=False)); s.g = nn.Conv2d(h, h, 1); s.o = C(h, c, 3, 1)
    def forward(s, x): u = s.r(x); v = s.d(u); return x + s.o((s.core(u) - v) * s.g(v).sigmoid())
def stage(i, o, n, st, tail=()): return nn.Sequential(Block(i, o, st), *[Block(o, o, 1) for _ in range(n - 1)], *tail)
def attach(m, s3=128, s5=384, d=(2, 3, 3, 2), csrb=True, emd=True):
    L = m.model; new = {}
    if emd: new[3] = EMD()
    new[4] = stage(64, 64, d[0], 1); new[5] = stage(64, s3, d[1], 2, [CSRB(s3)] if csrb else []); new[6] = stage(s3, 256, d[2], 2, [CSRB(256)] if csrb else []); new[7] = stage(256, s5, d[3], 2)
    for i, n in new.items(): n.i, n.f, n.type = i, -1, "csg"; L[i] = n
    for i, c in ((8, s5), (17, s3)):
        o = L[i].conv; L[i].conv = nn.Conv2d(c, o.out_channels, o.kernel_size, o.stride, o.padding, bias=o.bias is not None)
    return m
