"""Duplicates: real cost or evaluator artefact? Val, frozen baselines, two matching rules.
repo = SubStride_Suite.metrics (same rule as the Ultralytics validator); coco = greedy by score, as pycocotools.
usage: dupes.py <preds.npz> <label>"""
import sys
sys.path.insert(0, ".")
import numpy as np
from SubStride_Suite import metrics
z = dict(np.load(sys.argv[1])); B, S = z["box"][:, 2].astype(np.float64), z["score"][:, 2].astype(np.float64); N = len(B); G = [z["gt"][z["gt_img"] == i].astype(np.float64) for i in range(N)]; T = np.arange(.5, .96, .05)
IG = [metrics.iou(G[i], B[i]) for i in range(N)]; Od = np.argsort(-S, 1, kind="stable")
def coco(keep):
    tp, sc = [], []
    for i in range(N):
        o = Od[i][keep[i, Od[i]]]; m = np.zeros((len(o), 10), bool)
        for t in range(10):
            free = np.ones(len(G[i]), bool)
            for a, j in enumerate(o):
                v = np.where(free, IG[i][:, j], 0); k = v.argmax() if len(v) else 0
                if len(v) and v[k] >= T[t] - 1e-9: free[k] = False; m[a, t] = True
        tp.append(m); sc.append(S[i, o])
    tp, sc = np.concatenate(tp), np.concatenate(sc); o = np.argsort(-sc, kind="stable"); tp = tp[o]; c = tp.cumsum(0); r, p = c / sum(map(len, G)), c / np.arange(1, len(tp) + 1)[:, None]; ap = []
    for t in range(10): q = np.maximum.accumulate(p[::-1, t])[::-1]; k = np.searchsorted(r[:, t], np.linspace(0, 1, 101)); ap.append(np.where(k < len(q), q[np.minimum(k, len(q) - 1)], 0).mean())
    return 100 * np.array(ap)
repo = lambda keep: 100 * metrics.evaluate([dict(box=B[i, keep[i]], score=S[i, keep[i]], gt=G[i]) for i in range(N)])
def nms(th, floor=0.):
    keep = S >= floor
    for i in range(N):
        o = [j for j in Od[i] if keep[i, j]]; I = metrics.iou(B[i], B[i]); kept = []
        for j in o:
            if kept and I[j, kept].max() >= th: keep[i, j] = False
            else: kept.append(j)
    return keep
f = lambda e: f"{e[0]:.2f}/{e[5]:.2f}/{e.mean():.2f}"; full = np.ones_like(S, bool); b = repo(full), coco(full); d = lambda e, r: "/".join(f"{v:+.2f}" for v in (e[0] - r[0], e[5] - r[5], (e - r).mean()))
print(f"===== {sys.argv[2]}  AP50/AP75/AP50:95   repo rule {f(b[0])}   coco rule {f(b[1])}")
for n, k in [("score >= .001", S >= .001), ("score >= .01", S >= .01), ("top 20", np.argsort(Od, 1) < 20)] + [(f"NMS {t}", nms(t)) for t in (.5, .7, .9)]: print(f"   {n:<15} repo {d(repo(k), b[0])}   coco {d(coco(k), b[1])}", flush=True)
st = 0; n75 = 0
for i in range(N):
    for g in range(len(G[i])):
        c = np.nonzero(IG[i][g] >= .5)[0]
        if len(c): j = c[S[i, c].argmax()]; q = c[IG[i][g, c].argmax()]; st += j != q and IG[i][g, j] >= .5; n75 += IG[i][g, j] >= .75 and j != q
print(f"   targets whose highest-score box passes .50 (.75) but a lower-score duplicate has the higher IoU: {st} ({n75})")
