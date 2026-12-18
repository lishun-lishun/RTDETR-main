"""Phase averaging re-scored with score-greedy COCO matching and 101-point precision, all 300 boxes kept; image-level bootstrap.
usage: phase_coco.py <ph.npz> <label>"""
import sys
sys.path.insert(0, ".")
import numpy as np
from SubStride_Suite import metrics
z = np.load(sys.argv[1]); N = len(z["b_native_0"]); G = [z["gt"][z["gt_img"] == i].astype(np.float64) for i in range(N)]; T = np.arange(.5, .96, .05)
def average(n, ks=(1, 2, 3)):
    b, s = z[f"b_{n}_0"], z[f"s_{n}_0"]; P = [(z[f"b_{n}_{k}"], z[f"s_{n}_{k}"]) for k in ks]; o = b.astype(np.float64).copy()
    for i in range(N):
        j = np.nonzero(s[i] >= .01)[0]; acc, c = o[i, j].copy(), np.ones(len(j))
        for B, Q in P:
            if len(j): I = metrics.iou(b[i, j].astype(np.float64), B[i].astype(np.float64)); p = (I * Q[i][None]).argmax(1); u = I[np.arange(len(j)), p] >= .5; acc[u] += B[i][p[u]]; c[u] += 1
        o[i, j] = acc / c[:, None]
    return o
def match(B, S):
    out = []
    for i in range(N):
        o = np.argsort(-S[i], kind="stable"); I = metrics.iou(G[i], B[i, o].astype(np.float64)); m = np.zeros((len(o), 10), bool)
        for t in range(10):
            free = np.ones(len(G[i]), bool)
            for a in np.nonzero((I >= T[t] - 1e-9).any(0))[0]:
                v = np.where(free, I[:, a], 0); k = v.argmax()
                if v[k] >= T[t] - 1e-9: free[k] = False; m[a, t] = True
        out.append((m, S[i, o]))
    return out
def ap(M, idx):
    tp, sc, n = np.concatenate([M[i][0] for i in idx]), np.concatenate([M[i][1] for i in idx]), sum(len(G[i]) for i in idx); o = np.argsort(-sc, kind="stable"); c = tp[o].cumsum(0); r, p = c / n, c / np.arange(1, len(o) + 1)[:, None]; a = []
    for t in range(10): q = np.maximum.accumulate(p[::-1, t])[::-1]; k = np.searchsorted(r[:, t], np.linspace(0, 1, 101)); a.append(np.where(k < len(q), q[np.minimum(k, len(q) - 1)], 0).mean())
    a = 100 * np.array(a); return np.array([a[0], a[5], a.mean()])
s0 = z["s_native_0"]; A = dict(native=match(z["b_native_0"], s0), native_avg=match(average("native"), s0), filter=match(z["b_filter_0"], z["s_filter_0"]), filter_avg=match(average("filter"), z["s_filter_0"]), coarse05=match(z["b_coarse0.5_0"], z["s_coarse0.5_0"]), coarse075=match(z["b_coarse0.75_0"], z["s_coarse0.75_0"]))
E = {k: ap(v, range(N)) for k, v in A.items()}; blocks = [np.arange(i, min(i + 50, N)) for i in range(0, N, 50)]; rng = np.random.default_rng(0); D = {k: [] for k in (("native_avg", "native"), ("filter_avg", "filter"), ("coarse05", "native"), ("coarse075", "native"))}
for _ in range(200):
    idx = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))]); e = {k: ap(v, idx) for k, v in A.items()}
    for a, b in D: D[a, b].append(e[a] - e[b])
f = lambda v: "/".join(f"{x:+.2f}" for x in v); print(f"===== {sys.argv[2]} COCO rule, native {E['native'].round(2)}")
for (a, b), v in D.items(): lo, hi = np.percentile(v, (2.5, 97.5), 0); print(f"   {a} - {b:<7} AP50/AP75/AP50:95 {f(E[a] - E[b])}   95% block bootstrap [{f(lo)}] .. [{f(hi)}]")
