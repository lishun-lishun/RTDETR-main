"""Top-down Neck without the bottom-up PAN (layers 20-25). The decoder is unchanged: its levels 2 and 3 become 1x1 maps holding one
global token each, so 8400 memory tokens become 6402. Optional reinvestment of the saved compute at stride 8.
kind: 'tdn' = tokens only; 'tdn_x' = tokens + two dense residual blocks on X3 (zero-init, identity at the start)."""
import torch, torch.nn as nn, torch.nn.functional as F
class Null(nn.Module):
    def forward(s, x): return x[0] if isinstance(x, (list, tuple)) else x
class Token(nn.Module):  # learned vector + zero-init projection of the pooled source map
    def __init__(s, c=256): super().__init__(); s.v = nn.Parameter(torch.zeros(1, c, 1, 1)); s.p = nn.Conv2d(c, c, 1); nn.init.zeros_(s.p.weight); nn.init.zeros_(s.p.bias)
    def forward(s, x): return s.v + s.p(x.mean((2, 3), keepdim=True))
class Res(nn.Module):
    def __init__(s, c=256, h=128):
        super().__init__(); s.a = nn.Conv2d(c, h, 1, bias=False); s.n = nn.BatchNorm2d(h); s.b = nn.Conv2d(h, h, 3, 1, 1, bias=False); s.m = nn.BatchNorm2d(h); s.c = nn.Conv2d(h, c, 1); nn.init.zeros_(s.c.weight); nn.init.zeros_(s.c.bias)
    def forward(s, x): return x + s.c(F.relu(s.m(s.b(F.relu(s.n(s.a(x)))))))
class Seq(nn.Sequential): pass
def attach_tdn(model, kind="tdn", init=None):
    """init: optional per-channel means of F4 and F5, so that a trained model starts from the cut measured by cut.py."""
    L = model.model; dev = next(model.parameters()).device; new = []
    def put(i, m, f): m.f, m.i, m.type, m.np = f, i, type(m).__name__, 0; L[i] = m.to(dev); model.save = sorted(set(model.save) | {j for j in ([f] if isinstance(f, int) else f) if j != -1}); return m
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        if kind == "tdn_x": old = L[19]; r = nn.Sequential(Res(), Res()); m = Seq(old, r); put(19, m, old.f); new.append(r)
        for i in (20, 21, 23, 24): put(i, Null(), 19)
        for i, src in ((22, 15), (25, 10)): new.append(put(i, Token(), src))
    if init is not None:
        for i, v in zip((22, 25), init): L[i].v.data.copy_(v.view(1, -1, 1, 1))
    for m in L[26:27]: model.save = sorted(set(model.save) | {19, 22, 25})
    return nn.ModuleList(new)
