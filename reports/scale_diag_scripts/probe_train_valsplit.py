"""Train small box-refinement probes on frozen E0 evidence (train split), evaluate on val.

Each probe predicts the residual (dx/w, dy/h, log gw/w, log gh/h) of a decoder box from one evidence source.
Reported: per size bin mean IoU of the GT's best-matching det before/after, and AP50 / AP50:95 on the top-6 dets.
"""
import sys, importlib.util
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

S = Path(sys.argv[1]); torch.manual_seed(0); np.random.seed(0)
spec = importlib.util.spec_from_file_location("sap", S / "scale_ap_lib.py"); sap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sap)
full = torch.load(S / "scale/probe_val.pt", weights_only=False)
def half(d, lo, hi):
    K = d["K"]; sl = slice(lo * K, hi * K)
    out = {k: d[k][sl] for k in ("s2", "p3", "rgb640", "rgbnat", "box", "score")}
    return dict(out, gt=d["gt"][lo:hi], res=d["res"][lo:hi], K=K)
tr, va = half(full, 0, 1300), half(full, 1300, 2600)
dev = "cuda"


def targets(d):
    K = d["K"]; box = d["box"].numpy(); n = len(box)
    tgt = np.zeros((n, 4), np.float32); ok = np.zeros(n, bool); best = np.zeros(n, np.float32)
    for i, g in enumerate(d["gt"]):
        if not len(g):
            continue
        sl = slice(i * K, (i + 1) * K); b = box[sl]
        I = sap.iou(g, b)  # G,K
        j = I.argmax(0); v = I.max(0); gg = g[j]
        t = np.stack([(gg[:, 0] - b[:, 0]) / b[:, 2], (gg[:, 1] - b[:, 1]) / b[:, 3],
                      np.log(gg[:, 2] / b[:, 2]), np.log(gg[:, 3] / b[:, 3])], 1)
        tgt[sl] = t; ok[sl] = v >= 0.3; best[sl] = v
    return torch.tensor(tgt), torch.tensor(ok)


def scalars(d):
    b = d["box"]; res = torch.tensor(d["res"], dtype=torch.float32).repeat_interleave(d["K"], 0)
    return torch.stack([torch.log(b[:, 2] * 640), torch.log(b[:, 3] * 640), torch.log(res[:, 0] / 640), torch.log(res[:, 1] / 640)], 1)


class FeatProbe(nn.Module):
    def __init__(self, chans):
        super().__init__()
        self.branches = nn.ModuleList()
        for c, kind in chans:
            if kind == "img":
                self.branches.append(nn.Sequential(
                    nn.Conv2d(c, 32, 3, 1, 1), nn.GroupNorm(8, 32), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.GroupNorm(8, 64), nn.ReLU(),
                    nn.Conv2d(64, 96, 3, 2, 1), nn.GroupNorm(8, 96), nn.ReLU(), nn.Conv2d(96, 128, 3, 2, 1), nn.GroupNorm(8, 128), nn.ReLU(),
                    nn.Flatten(), nn.LazyLinear(256), nn.ReLU()))
            else:
                self.branches.append(nn.Sequential(
                    nn.Conv2d(c, 128, 3, 1, 1), nn.GroupNorm(8, 128), nn.ReLU(), nn.Conv2d(128, 128, 3, 1, 1), nn.GroupNorm(8, 128), nn.ReLU(),
                    nn.Flatten(), nn.LazyLinear(256), nn.ReLU()))
        self.head = nn.Sequential(nn.LazyLinear(256), nn.ReLU(), nn.Linear(256, 4))

    def forward(self, xs, sc):
        return self.head(torch.cat([b(x) for b, x in zip(self.branches, xs)] + [sc], 1))


SOURCES = {"P3 (decoder's finest, s8)": ["p3"], "S2 backbone (s4)": ["s2"], "RGB640 (model input)": ["rgb640"],
           "RGBnative (original frame)": ["rgbnat"], "P3+S2": ["p3", "s2"], "P3+RGBnative": ["p3", "rgbnat"]}
KIND = {"p3": (256, "feat"), "s2": (64, "feat"), "rgb640": (3, "img"), "rgbnat": (3, "img")}
ttr, oktr = targets(tr); tva, okva = targets(va); sctr, scva = scalars(tr), scalars(va)
mu, sd = sctr.mean(0), sctr.std(0) + 1e-6
idx = torch.nonzero(oktr).squeeze(1)
print(f"train samples {len(idx)} / {len(oktr)}, val dets {len(okva)}")


def norm_inputs(d, keys, sel):
    out = []
    for k in keys:
        x = d[k][sel].float()
        out.append(x)
    return out


stats = {}
for k in KIND:  # per-channel standardization from train
    x = tr[k][idx[:4000]].float(); stats[k] = (x.mean((0, 2, 3), keepdim=True), x.std((0, 2, 3), keepdim=True) + 1e-4)


def prep(d, k, sel):
    m, s = stats[k]; return ((d[k][sel].float() - m) / s).to(dev)


def run(name, keys):
    net = FeatProbe([KIND[k] for k in keys]).to(dev)
    with torch.no_grad():
        net([prep(tr, k, idx[:2]) for k in keys], ((sctr[idx[:2]] - mu) / sd).to(dev))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    E, B = 30, 256; steps = E * (len(idx) // B); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    tgt = ttr.clamp(-1, 1)
    for e in range(E):
        perm = idx[torch.randperm(len(idx))]
        for s in range(0, len(perm) - B + 1, B):
            sel = perm[s:s + B]
            pred = net([prep(tr, k, sel) for k in keys], ((sctr[sel] - mu) / sd).to(dev))
            loss = F.smooth_l1_loss(pred, tgt[sel].to(dev), beta=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(okva), 2048):
            sel = torch.arange(s, min(s + 2048, len(okva)))
            out.append(net([prep(va, k, sel) for k in keys], ((scva[sel] - mu) / sd).to(dev)).cpu())
    delta = torch.cat(out).clamp(-1, 1).numpy()
    return delta


def apply(delta):
    b = va["box"].numpy().copy()
    nb = np.stack([b[:, 0] + delta[:, 0] * b[:, 2], b[:, 1] + delta[:, 1] * b[:, 3], b[:, 2] * np.exp(delta[:, 2]), b[:, 3] * np.exp(delta[:, 3])], 1)
    return nb


def report(name, boxes):
    K = va["K"]; recs = []; per = {}
    for i, g in enumerate(va["gt"]):
        sl = slice(i * K, (i + 1) * K)
        recs.append(dict(gt=g, box=boxes[sl], score=va["score"][sl].numpy()))
        if len(g):
            I = sap.iou(g, boxes[sl])
            # the det the validator would match at 0.5: highest score with IoU>=0.5, else best IoU
            for k in range(len(g)):
                hit = np.nonzero(I[k] >= 0.5)[0]
                v = I[k, hit[0]] if len(hit) else I[k].max()
                sz = np.sqrt(g[k, 2] * g[k, 3]) * 640
                per.setdefault(sap_bin(sz), []).append(v)
    a = sap.evaluate(recs)
    return a, {b: float(np.mean(v)) for b, v in per.items()}


BINS = [(0, 8), (8, 16), (16, 32), (32, 64), (64, 1e9)]


def sap_bin(sz):
    for lo, hi in BINS:
        if lo <= sz < hi:
            return f"[{lo},{hi if hi < 1e9 else 'inf'})"


base_a, base_p = report("E0", va["box"].numpy())
rows = [("E0 decoder (no probe)", base_a, base_p)]
for name, keys in SOURCES.items():
    d = run(name, keys); a, p = report(name, apply(d)); rows.append((name, a, p)); print("done", name, flush=True)
hdr = "| evidence | AP50 | AP75 | AP50:95 | " + " | ".join(f"IoU {sap_bin(lo + 0.1)}" for lo, _ in BINS) + " |"
print(hdr); print("|" + "---|" * (4 + len(BINS)))
for name, a, p in rows:
    print(f"| {name} | {a[0]:.4f} | {a[5]:.4f} | {a.mean():.4f} | " + " | ".join(f"{p[sap_bin(lo + 0.1)]:.3f}" for lo, _ in BINS) + " |")
