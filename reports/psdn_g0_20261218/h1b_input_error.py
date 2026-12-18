"""PS-DN gate G0-b (H1b), CPU, cached E0 per-layer outputs; no training, no test data.

1. Coverage: size error g = proposal / GT per side of the query that wins at L2, against the native DN positives
   (triangular on [0, 2]) and the log-symmetric U(-ln2, ln2) proposal of C1.
2. Is there recoverable information in the input error? Fit on train, apply to val:
     size   log(GT/L2) ~ predicted-size bin (the known +1.00 control)
     input  log(GT/L2) ~ the same bins + within-bin linear terms in log(enc/L2), log(L0/L2), log(L1/L2)
   The gain of `input` over `size` bounds (for linear corrections) what better correction of wrong-sized inputs buys.
usage: h1b_input_error.py <dir with layers_e0_{train,val}.npz, dets_e0_{train,val}.npz>
"""
import sys
sys.path.insert(0, ".")
import numpy as np
from SubStride_Suite import metrics

S = sys.argv[1]
EDGES = np.array([0, 6, 8, 10, 12, 16, 24, 32, 64, 128, 1e9])


def load(split):
    z, d = np.load(f"{S}/layers_e0_{split}.npz"), np.load(f"{S}/dets_e0_{split}.npz")
    return z["box"].astype(np.float64), z["score"][:, 2].astype(np.float64), z["enc_box"].astype(np.float64), d["gt"].astype(np.float64), d["gt_img"]


def primary(box, score, gt, gti):
    """Highest-scoring L2 detection with IoU >= 0.5 per GT (what calibration is fitted on)."""
    rows = []
    for k in range(len(gt)):
        i = gti[k]
        c = np.nonzero(metrics.iou(gt[k:k + 1], box[i, 2])[0] >= 0.5)[0]
        if len(c):
            rows.append((i, c[np.argmax(score[i, c])], k))
    return np.array(rows)


def feats(box, enc):  # (..., 2 axes, 3 terms)
    l2 = np.log(box[2][..., 2:].clip(1e-6))
    return np.stack([np.log(enc[..., 2:].clip(1e-6)) - l2, np.log(box[0][..., 2:].clip(1e-6)) - l2, np.log(box[1][..., 2:].clip(1e-6)) - l2], -1)


def size(b):
    return np.sqrt(b[..., 2] * b[..., 3]) * 640


D = {s: load(s) for s in ("train", "val")}
P = {s: primary(D[s][0], D[s][1], D[s][3], D[s][4]) for s in D}
g_native = lambda q: 1 - np.abs(1 - q)  # density of the triangular factor
print("1. input size error of the winning query, per side (both axes pooled)")
print(f"{'split':<7}{'GT px':<10}{'n':>6}{'enc p5':>8}{'p50':>7}{'p95':>7}{'L0 p50':>8}{'L1 p50':>8}{'L2 p50':>8}{'enc g>1.5':>11}{'enc g>2':>9}{'enc g<.5':>9}")
for s in D:
    box, sc, enc, gt, gti = D[s]
    i, j, k = P[s].T
    for lo, hi in ((3, 8), (8, 16), (16, 32), (32, 1e9)):
        m = (size(gt[k]) >= lo) & (size(gt[k]) < hi)
        r = [np.exp(np.log(b[m][:, 2:]) - np.log(gt[k][m][:, 2:])).ravel() for b in (enc[i, j], box[i, 0, j], box[i, 1, j], box[i, 2, j])]
        e = r[0]
        print(f"{s:<7}{f'{lo}-{hi:g}':<10}{m.sum():>6}{np.percentile(e, 5):>8.2f}{np.median(e):>7.2f}{np.percentile(e, 95):>7.2f}"
              f"{np.median(r[1]):>8.3f}{np.median(r[2]):>8.3f}{np.median(r[3]):>8.3f}{(e > 1.5).mean():>11.1%}{(e > 2).mean():>9.1%}{(e < .5).mean():>9.1%}")
q = np.random.default_rng(0)
g = np.abs(1 + q.uniform(-1, 1, (10 ** 6, 2)).sum(1) / 2 * 1.0)
print(f"native DN positives: p5 {np.percentile(g, 5):.2f} p50 {np.median(g):.2f} p95 {np.percentile(g, 95):.2f}, g>1.5 {(g > 1.5).mean():.1%}, g>2 {(g > 2).mean():.1%}; "
      f"log-symmetric: p5 {2 ** -.9:.2f} p50 1.00 p95 {2 ** .9:.2f}, g>1.5 {(1 - np.log2(1.5)) / 2:.1%}")

box, sc, enc, gt, gti = D["train"]
i, j, k = P["train"].T
X, y = feats(box.transpose(1, 0, 2, 3)[:, i, j], enc[i, j]), np.log(gt[k][:, 2:]) - np.log(box[i, 2, j][:, 2:])
b = np.digitize(size(box[i, 2, j]), EDGES) - 1
off, lin = np.zeros((len(EDGES) - 1, 2)), np.zeros((len(EDGES) - 1, 2, 4))
for c in range(len(EDGES) - 1):
    m = b == c
    if m.sum() < 30:
        continue
    for a in range(2):
        off[c, a] = np.median(y[m, a])
        A = np.c_[np.ones(m.sum()), X[m, a]]
        w = np.ones(m.sum())
        for _ in range(30):  # ridge-stabilised L1 regression (IRLS)
            W = A * w[:, None]
            t = np.linalg.solve(A.T @ W + 1e-3 * np.diag([0, 1, 1, 1]), W.T @ y[m, a])
            w = 1 / np.maximum(np.abs(y[m, a] - A @ t), 1e-3)
        lin[c, a] = t


def recs(split, mode):
    box, sc, enc, gt, gti = D[split]
    L2 = box[:, 2].copy()
    c = np.digitize(size(L2), EDGES) - 1
    if mode == "size":
        L2[..., 2:] *= np.exp(off[c])
    elif mode == "input":
        F = feats(box.transpose(1, 0, 2, 3), enc)
        d = lin[c][..., 0] + (lin[c][..., 1:] * F).sum(-1)
        L2[..., 2:] *= np.exp(d.clip(-0.5, 0.5))
    return [dict(gt=gt[gti == n], box=L2[n], score=sc[n]) for n in range(len(L2))]


print("\n2. corrections fitted on train (AP50:95 / AP75 / AP50, points)")
for split in ("train", "val"):
    R = {m: recs(split, m) for m in ("native", "size", "input")}
    E = {m: metrics.evaluate(r) for m, r in R.items()}
    T = {m: {x["bin"]: x["ap5095"] for x in metrics.scale_table(r)} for m, r in R.items()}
    for m in R:
        print(f"{split:<6}{m:<8}{100 * E[m].mean():.2f} / {100 * E[m][5]:.2f} / {100 * E[m][0]:.2f}  | delta {100 * (E[m].mean() - E['native'].mean()):+.2f} / {100 * (E[m][5] - E['native'][5]):+.2f} / {100 * (E[m][0] - E['native'][0]):+.2f}  | "
              + " ".join(f"{n} {100 * (v - T['native'][n]):+.2f}" for n, v in T[m].items()))
