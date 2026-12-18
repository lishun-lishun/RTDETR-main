"""Minimal prototypes for docs/arch_exploration_v2.md on the native R18. No training loop.
usage: protos.py check [cpu|cuda]   init equivalence, one forward/backward, FP16 vs FP32
       protos.py speed              params, GFLOPs, latency FP32 b1 / FP16 b1 / FP16 b8 (run alone)"""
import copy, os, statistics, sys, types
sys.path.insert(0, ".")
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu
bind_gpu("0"); os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode
from ultralytics.nn.modules.block import ConvNormLayer, RepC3
from ultralytics.nn.modules.transformer import MLP, DeformableTransformerDecoder, MSDeformAttn
from ultralytics.nn.modules.utils import inverse_sigmoid
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils import DEFAULT_CFG
from ultralytics.utils.metrics import bbox_iou
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
BASE = "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"


class Blur(nn.Module):
    """Fixed [1,2,1]x[1,2,1]/16 depthwise low-pass, centred on the samples a stride-2 3x3 convolution reads."""
    def __init__(self, c, s=1):
        super().__init__(); t = torch.tensor([1., 2., 1.]) / 4; self.s, self.c = s, c; self.register_buffer("k", (t[:, None] * t[None]).expand(c, 1, 3, 3).clone(), persistent=False)
    def forward(self, x): return F.conv2d(x, self.k, stride=self.s, padding=1, groups=self.c)


class PhaseStableDown(nn.Module):
    """dense stride-1 operator -> low-pass -> subsample. envelope=True also returns the LOCAL AMPLITUDE of what the
    low-pass removed (|x - Bx|, itself low-passed), through a zero-initialised per-channel weight."""
    def __init__(self, op, c, envelope=False):
        super().__init__(); self.op, self.down = op, Blur(c, 2); self.env = envelope
        if envelope: self.low, self.g = Blur(c, 1), nn.Parameter(torch.zeros(1, c, 1, 1))
    def forward(self, x):
        x = self.op(x); y = self.down(x)
        return y + self.g * self.down((x - self.low(x)).abs()) if self.env else y


class LSK(nn.Module):
    """LSKNet spatial selection (DW5 + DW7 dilation 3), residual with zero-initialised scale."""
    def __init__(self, c):
        super().__init__(); self.a, self.b = nn.Conv2d(c, c, 5, 1, 2, groups=c), nn.Conv2d(c, c, 7, 1, 9, groups=c, dilation=3); self.p, self.q = nn.Conv2d(c, c // 2, 1), nn.Conv2d(c, c // 2, 1); self.s, self.o = nn.Conv2d(2, 2, 7, 1, 3), nn.Conv2d(c // 2, c, 1); self.g = nn.Parameter(torch.zeros(1, c, 1, 1))
    def forward(self, x):
        u = self.a(x); v = self.b(u); u, v = self.p(u), self.q(v); m = torch.cat([u, v], 1); w = self.s(torch.cat([m.mean(1, True), m.amax(1, True)], 1)).sigmoid(); return x + self.g * (x * self.o(u * w[:, :1] + v * w[:, 1:]))


class LocMemory(nn.Module):
    """P3 memory for localization: the lateral S3 path with a bounded share of the coarse top-down input. Read by the
    decoder as an extra level; X3 (proposals, PAN) is untouched."""
    def __init__(self, c=256, h=128):
        super().__init__(); self.r = nn.Sequential(ConvNormLayer(c, h, 3, 1, act="relu"), ConvNormLayer(h, h, 3, 1, act="relu")); self.o = nn.Conv2d(h, c, 1); self.a = nn.Parameter(torch.zeros(1))
    def forward(self, lat, coarse): return self.o(self.r(lat + self.a.sigmoid() * coarse))


def w_n(m=32, up=.5, rs=4.):
    a, b = up * rs, up * rs * 2; s = (a + 1) ** (2 / (m - 2)); return torch.tensor([-b] + [1 - s ** i for i in range(m // 2 - 1, 0, -1)] + [0.] + [s ** i - 1 for i in range(1, m // 2)] + [b])


class FDRDecoder(DeformableTransformerDecoder):
    """Edge-distribution refinement after D-FINE: layer 0 predicts a box as before; every layer adds logits to a residual
    distribution over the four edges of that (detached) box. Box maths stays in FP32. LQE: score correction from the
    top-4 probabilities of each edge."""
    def build(self, hd, nl, m=32, rs=4., lqe=True):
        self.m, self.rs = m, rs; self.corner = nn.ModuleList(MLP(hd, hd, 4 * (m + 1), 3) for _ in range(nl)); self.lqe = nn.ModuleList(MLP(20, 64, 1, 2) for _ in range(nl)) if lqe else None; self.register_buffer("W", w_n(m, rs=rs), persistent=False)
        for h in [c.layers[-1] for c in self.corner] + ([c.layers[-1] for c in self.lqe] if lqe else []): nn.init.zeros_(h.weight); nn.init.zeros_(h.bias)
        return self
    def decode(self, ref, lg):
        d = (lg.float().softmax(-1) * self.W.float()).sum(-1) / self.rs; c, s = ref.float().split(2, -1); lo, hi = c - s * (.5 + d[..., :2]), c + s * (.5 + d[..., 2:]); return torch.cat([(lo + hi) / 2, hi - lo], -1).clamp(1e-4, 1 - 1e-4)
    def forward(self, embed, refer_bbox, feats, shapes, bbox_head, score_head, pos_mlp, attn_mask=None, padding_mask=None):
        out, ref, B, C, lg, self.logits = embed, refer_bbox.sigmoid(), [], [], 0., []
        for i, layer in enumerate(self.layers):
            out = layer(out, ref, feats, shapes, padding_mask, attn_mask, pos_mlp(ref))
            if i == 0: pre = torch.sigmoid(bbox_head[0](out).float() + inverse_sigmoid(ref.float())); self.ref0 = r0 = pre.detach() if self.training else pre
            lg = lg + self.corner[i](out).unflatten(-1, (4, self.m + 1)); box = self.decode(r0, lg)
            if self.training or i == self.eval_idx:
                s = score_head[i](out)
                if self.lqe is not None: p = lg.softmax(-1).topk(4, -1).values; s = s + self.lqe[i](torch.cat([p, p.mean(-1, True)], -1).flatten(-2))
                B.append(box); C.append(s); self.logits.append(lg); self.pre = pre
            ref = (box.detach() if self.training else box).to(embed.dtype)
        return torch.stack(B), torch.stack(C)


def fgl(dec, idx, gt, iou):
    """D-FINE fine-grained localization loss for matched queries of every layer (idx = (batch, query), gt in xywh)."""
    r, W, tot = dec.ref0[idx], dec.W.double(), 0.; e = lambda b: torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1).double(); sg = torch.tensor([-1., -1., 1., 1.], device=gt.device, dtype=torch.float64)
    t = ((e(gt) - e(r)) * sg / r[:, [2, 3, 2, 3]].double() * dec.rs).clamp(W[0] + 1e-3, W[-1] - 1e-3); j = torch.searchsorted(W, t.contiguous()).clamp(1, dec.m); wr = ((t - W[j - 1]) / (W[j] - W[j - 1])).float()
    for lg in dec.logits: l = lg[idx].float().log_softmax(-1); ce = -(l.gather(-1, (j - 1)[..., None])[..., 0] * (1 - wr) + l.gather(-1, j[..., None])[..., 0] * wr); tot = tot + (ce.mean(1) * iou).sum() / len(gt)
    pre = dec.pre[idx]; box = 5 * (pre - gt).abs().sum() + 2 * (1 - bbox_iou(pre, gt, xywh=True, GIoU=True)).sum()  # the reference box itself is detached above, so it needs its own loss
    return .15 * 4 * tot + box / len(gt)


def build(psd=None, lsk=False, loc=False, fdr=False, lqe=False):
    torch.manual_seed(0); m = RTDETRDetectionModel(BASE, nc=1, verbose=False); L, H = m.model, m.model[-1]; torch.manual_seed(1)
    def put(i, new):
        for k in ("i", "f", "type", "np"): setattr(new, k, getattr(L[i], k))
        L[i] = new
    if psd:
        e = psd.endswith("env")
        w = 16 if "16" in psd else 32
        if w == 16: i, f, t, n = (getattr(L[0], k) for k in ("i", "f", "type", "np")); L[0] = ConvNormLayer(3, 16, 3, 2, act="relu"); L[0].i, L[0].f, L[0].type, L[0].np = i, f, t, n; put(1, ConvNormLayer(16, 32, 3, 1, act="relu"))
        if not psd.startswith("pool"): L[0].conv.stride = (1, 1); put(0, PhaseStableDown(L[0], w, e))
        if "only" not in psd: put(3, PhaseStableDown(nn.MaxPool2d(3, 1, 1), 64, e))  # "only" = leave the max-pool as it is
    if lsk:
        for i, c in ((6, 256), (7, 512)): put(i, AddAfter(L[i], LSK(c)))
    if loc:
        mem, cap = LocMemory(), {}; H.loc = mem; d = H.hidden_dim
        L[16].register_forward_hook(lambda a, b, o: cap.__setitem__("u", o)); L[17].register_forward_hook(lambda a, b, o: cap.__setitem__("l", o))
        for y in H.decoder.layers: y.cross_attn = MSDeformAttn(d, 4, 8, 4)
        inner = H.decoder.forward
        def f(embed, ref, feats, shapes, *a, **k): x = mem(cap["l"], cap["u"]); return inner(embed, ref, torch.cat([feats, x.flatten(2).transpose(1, 2)], 1), list(shapes) + [list(x.shape[2:])], *a, **k)
        H.decoder.forward = f
    if fdr:
        D = H.decoder; D.__class__ = FDRDecoder; D.build(H.hidden_dim, 3, lqe=lqe)
        if loc: inner = types.MethodType(FDRDecoder.forward, D)
        for q in (1, 2): H.dec_bbox_head[q] = nn.Identity()  # replaced by the corner heads
    m.args = DEFAULT_CFG; return m


class AddAfter(nn.Module):
    def __init__(self, a, b): super().__init__(); self.a, self.b = a, b
    def forward(self, x): return self.b(self.a(x))


V = {"native": {}, "PSD full": dict(psd="stem"), "PSD first conv": dict(psd="stem-only"), "PSD first conv 16ch": dict(psd="stem-only16"), "PSD full 16ch": dict(psd="stem16"), "LSK S4+S5": dict(lsk=1), "FDR+LQE": dict(fdr=1, lqe=1),
     "PSD-fc+FDR+LQE": dict(psd="stem-only", fdr=1, lqe=1), "PSD-fc+LSK+FDR+LQE": dict(psd="stem-only", lsk=1, fdr=1, lqe=1), "PSD-fc+Loc+FDR+LQE": dict(psd="stem-only", loc=1, fdr=1, lqe=1)}
if "round1" in sys.argv: V = {"native": {}, "pool-blur (AAStem)": dict(psd="pool"), "PSD stem": dict(psd="stem"), "PSD stem+envelope": dict(psd="stem-env"), "LSK S4+S5": dict(lsk=1), "LocMemory": dict(loc=1), "FDR": dict(fdr=1), "FDR+LQE": dict(fdr=1, lqe=1),
     "PSD+FDR+LQE": dict(psd="stem", fdr=1, lqe=1), "PSD+Loc+FDR+LQE": dict(psd="stem", loc=1, fdr=1, lqe=1), "PSD+LSK+Loc+FDR+LQE": dict(psd="stem", lsk=1, loc=1, fdr=1, lqe=1)}


def batch(dev, bs=2):
    torch.manual_seed(3); wh = torch.tensor([[.009, .012], [.02, .015]]); return dict(img=torch.rand(bs, 3, 640, 640, device=dev), cls=torch.zeros(bs, 1, device=dev), bboxes=torch.cat([torch.tensor([[.41, .52], [.6, .3]]), wh], 1).to(dev), batch_idx=torch.arange(bs, device=dev).float())


if __name__ == "__main__" and sys.argv[1] == "check":
    dev = sys.argv[2] if len(sys.argv) > 2 else "cuda"; b = batch(dev); base = None
    for n, kw in V.items():
        m = build(**kw).to(dev).eval()
        with torch.no_grad(): y = m(b["img"])[0]
        base = y if base is None else base; same = "identical to native at init" if y.shape == base.shape and torch.equal(y, base) else "differs from native at init (expected unless all branches are zero-initialised)"
        m.train(); H = m.model[-1]; loss = m.loss(b)[0]
        if kw.get("fdr"):
            D = H.decoder; q = D.logits[-1].shape[1] - 300; gt = b["bboxes"]; bx = D.decode(D.ref0, D.logits[-1]).detach(); near = torch.stack([(bx[i, q:] - gt[i]).abs().sum(-1).argmin() + q for i in range(2)]); idx = (torch.arange(2, device=dev), near); u = bbox_iou(bx[idx], gt, xywh=True).squeeze(-1).clamp(.05); loss = loss + fgl(D, idx, gt, u)
        loss.backward(); bad = [k for k, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]; dead = [k for k, p in m.named_parameters() if p.requires_grad and p.grad is None]
        line = f"{n:<24} {same}; loss {loss.item():.2f}, parameters without gradient {len(dead)} {dead[:2]}, non-finite {len(bad)}"
        if dev == "cuda":
            m.eval(); x = b["img"]
            with torch.no_grad():
                def ref_layer(t): return m(t)[0]
                a = ref_layer(x); h = copy.deepcopy(m).half() if not (kw.get("loc")) else None
                if h is None: m.half(); c = m(x.half())[0]
                else: c = h(x.half())[0]
            line += f"; FP16 finite {bool(torch.isfinite(c).all())}, max box difference {640 * (a[..., :4] - c[..., :4].float()).abs().median():.3f} px (median)"
        print(line, flush=True); del m, loss
elif __name__ == "__main__":
    torch.backends.cudnn.benchmark = False; M, info, R = {}, {}, {}
    for n, kw in V.items():
        m = build(**kw).cuda().eval(); m.fuse(verbose=False)
        with torch.no_grad(), FlopCounterMode(display=False) as fc: m(torch.zeros(1, 3, 640, 640).cuda())
        M[n], info[n] = m, (sum(p.numel() for p in m.parameters()) / 1e6, fc.get_total_flops() / 1e9)
    for dt, bs, it in (("fp32", 1, 60), ("fp16", 1, 60), ("fp16", 8, 25)):
        x = torch.rand(bs, 3, 640, 640).cuda(); x = x.half() if dt == "fp16" else x; t = {n: [] for n in M}
        for n in M: M[n] = M[n].half() if dt == "fp16" else M[n].float()
        with torch.no_grad():
            for r in range(6):
                for n in (list(M) if r % 2 == 0 else list(M)[::-1]):
                    v = []
                    for k in range(it + 10):
                        a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); torch.cuda.synchronize(); a.record(); M[n](x); e.record(); torch.cuda.synchronize()
                        if k >= 10: v.append(a.elapsed_time(e))
                    t[n].append(statistics.median(v))
        R[dt, bs] = t
    print(f"{torch.cuda.get_device_name(0)}, eager, fused, 640x640; median of 6 interleaved rounds, vs native paired by round [min, max]")
    for n in M:
        s = f"{n:<24}{info[n][0]:6.2f} M {info[n][1]:6.1f} G"
        for k, t in R.items(): q = sorted(100 * (a / b - 1) for a, b in zip(t[n], t["native"])); s += f" | {k[0]} b{k[1]} {statistics.median(t[n]):6.2f} ms {statistics.median(q):+5.1f}% [{q[0]:+.1f}, {q[-1]:+.1f}]"
        print(s)
