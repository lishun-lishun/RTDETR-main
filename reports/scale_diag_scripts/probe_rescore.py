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
tr, va = torch.load(S / "scale/probe_train.pt", weights_only=False), torch.load(S / "scale/probe_val.pt", weights_only=False)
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



def iou_lab(d):
    K = d["K"]; box = d["box"].numpy(); y = np.zeros(len(box), np.float32)
    for i, g in enumerate(d["gt"]):
        if len(g): y[i * K:(i + 1) * K] = sap.iou(g, box[i * K:(i + 1) * K]).max(0)
    return torch.tensor(y)
ytr, yva = iou_lab(tr), iou_lab(va)
logit = lambda p: torch.log(p.clamp(1e-4, 1 - 1e-4) / (1 - p.clamp(1e-4, 1 - 1e-4)))
def run_cls(keys):
    net = FeatProbe([KIND[k] for k in keys]).to(dev)
    allidx = torch.arange(len(ytr))
    sc_in = lambda d, scv, sel: torch.cat([((scv[sel] - mu) / sd), logit(d["score"][sel].float())[:, None]], 1).to(dev)
    with torch.no_grad(): net([prep(tr, k, allidx[:2]) for k in keys], sc_in(tr, sctr, allidx[:2]))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); E, B = 15, 256
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=E * (len(allidx) // B))
    for e in range(E):
        perm = allidx[torch.randperm(len(allidx))]
        for s in range(0, len(perm) - B + 1, B):
            sel = perm[s:s + B]
            out = net([prep(tr, k, sel) for k in keys], sc_in(tr, sctr, sel))[:, 0]
            loss = F.binary_cross_entropy_with_logits(out, (ytr[sel] >= 0.5).float().to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval(); res = []
    with torch.no_grad():
        for s in range(0, len(yva), 2048):
            sel = torch.arange(s, min(s + 2048, len(yva)))
            res.append(torch.sigmoid(net([prep(va, k, sel) for k in keys], sc_in(va, scva, sel))[:, 0]).cpu())
    return torch.cat(res).numpy()
def evaluate_scores(score):
    K = va["K"]; recs = [dict(gt=g, box=va["box"][i*K:(i+1)*K].numpy(), score=score[i*K:(i+1)*K]) for i, g in enumerate(va["gt"])]
    return sap.evaluate(recs)
base = va["score"].numpy(); a0 = evaluate_scores(base)
psz = np.sqrt(va["box"][:, 2] * va["box"][:, 3]).numpy() * 640
print(f"E0 top-6: AP50 {a0[0]:.4f} AP50:95 {a0.mean():.4f}")
for name, keys in {"P3": ["p3"], "RGB640": ["rgb640"], "RGBnative": ["rgbnat"]}.items():
    p = run_cls(keys)
    for T in (12, 16, 32, 1e9):
        g = psz < T
        sc = np.where(g, np.sqrt(base * p), base)
        a = evaluate_scores(sc)
        print(f"{name:10s} rescore pred<{T:g}px: AP50 {a[0]:.4f} ({100*(a[0]-a0[0]):+.2f})  AP50:95 {a.mean():.4f} ({100*(a.mean()-a0.mean()):+.2f})", flush=True)
