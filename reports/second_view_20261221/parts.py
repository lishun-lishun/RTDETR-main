"""New parts for reports/phase_bank_20261220/arms.py (same '+' syntax):
  mb   mirror-phase backbone: Stem-S2-S3 with SHARED weights on x and on mirror(shift(x, 1 row)); un-mirrored and rolled by one cell the second
       copy samples 1 px beside the first one in x and y. out = (a + P b) / 2, P = 1x1 conv that translates mirrored channels (left edge <-> right edge)
  bt   bottom-up BEFORE top-down: the PAN blocks (idle behind P3) refine the S4 and S5 laterals first; zero-init, needs tdn, write it after tdn
  a16  global self-attention on Y4 (40x40), zero-init residual"""
import copy, os
import torch, torch.nn as nn, torch.nn.functional as F
def index(m, i, f=-1): m.f, m.i, m.type, m.np = f, i, type(m).__name__, sum(p.numel() for p in m.parameters()); return m
def shift(x, dx, dy=0): return F.pad(x, (dx, 0, dy, 0), mode="replicate")[:, :, :x.shape[2], :x.shape[3]]
class MirrorPair(nn.Module):
    def __init__(s, ops, c=128): super().__init__(); s.ops, s.P = nn.Sequential(*ops), nn.Conv2d(c, c, 1); nn.init.dirac_(s.P.weight); nn.init.zeros_(s.P.bias)
    def forward(s, x): a, b = s.ops(torch.cat([x, shift(x, 0, 1).flip(3)])).chunk(2); return (a + s.P(shift(b.flip(3), 1))) * .5
class Null(nn.Module):
    def forward(s, x): return x
def zero(c=256): m = nn.Conv2d(c, c, 1); nn.init.zeros_(m.weight); nn.init.zeros_(m.bias); return m
class BottomUp(nn.Module):
    """layer 8, reads S3, S4, S5; returns the refined S5 lateral and leaves the refined S4 lateral for layer 12"""
    def __init__(s, lat5, lat4, r4, r5): super().__init__(); from ultralytics.nn.modules import Conv; s.lat5, s.lat4, s.r4, s.r5 = lat5, lat4, r4, r5; s.d3, s.d4, s.z4, s.z5 = Conv(128, 256, 3, 2), Conv(256, 256, 3, 2), zero(), zero()
    def forward(s, x): p3, p4, p5 = x; l4, l5 = s.lat4(p4), s.lat5(p5); f4 = s.r4(torch.cat([s.d3(p3), l4], 1)); s.out4 = l4 + s.z4(f4); return l5 + s.z5(s.r5(torch.cat([s.d4(f4), l5], 1)))
class Fetch(nn.Module):
    def __init__(s, src): super().__init__(); s.src = [src]  # a list, so it is no submodule
    def forward(s, x): y = s.src[0].out4; s.src[0].out4 = None; return y
class Global16(nn.Module):
    def __init__(s, conv, c=256, cm=1024, h=8):
        super().__init__(); s.conv, s.h = conv, h; s.n1, s.n2, s.qkv, s.o, s.ff = nn.LayerNorm(c), nn.LayerNorm(c), nn.Linear(c, 3 * c), nn.Linear(c, c), nn.Sequential(nn.Linear(c, cm), nn.GELU(), nn.Linear(cm, c)); s.z = zero(c)
    def forward(s, x):
        from ultralytics.nn.modules import AIFI
        y = s.conv(x); B, C, H, W = y.shape
        if getattr(s, "pos", None) is None or s.pos.shape[1] != H * W or s.pos.device != y.device or s.pos.dtype != y.dtype: s.pos = AIFI.build_2d_sincos_position_embedding(W, H, C).to(y)
        t = y.flatten(2).transpose(1, 2); q, k, v = s.qkv(s.n1(t) + s.pos).view(B, H * W, 3, s.h, C // s.h).permute(2, 0, 3, 1, 4)
        t = t + s.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, H * W, C)); t = t + s.ff(s.n2(t)); return y + s.z(t.transpose(1, 2).reshape(B, C, H, W))
def attach(model, part, pan=None):
    L, dev = model.model, next(model.parameters()).device
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        if part == "mb":
            b = MirrorPair([L[0], L[1], L[2], L[3], *L[4].blocks, *L[5].blocks]).to(dev); f = os.environ.get("MIRROR_P")
            if f: P = torch.load(f).to(dev); b.P.weight.data.copy_(P[:, :-1, None, None]); b.P.bias.data.copy_(P[:, -1])
            for i in range(6): L[i] = index(b if i == 0 else Null(), i)
            model.phase_offset = (.5 / 640, .5 / 640); return list(b.P.parameters())
        if part == "bt":
            b = BottomUp(L[8], L[12], *pan).to(dev); old = {id(p) for m in (b.lat5, b.lat4, b.r4, b.r5) for p in m.parameters()}
            for m in (b.d3, b.d4): m.bn.eps, m.bn.momentum = 1e-3, .03
            L[12] = index(Fetch(b), 12, 6); L[8] = index(b, 8, [5, 6, -1]); assert {5, 6} <= set(model.save); return [p for p in b.parameters() if id(p) not in old]
        if part == "a16": b = Global16(L[15]).to(dev); L[15] = index(b, 15); new = {id(p) for p in b.conv.parameters()}; return [p for p in b.parameters() if id(p) not in new]
    raise ValueError(part)
