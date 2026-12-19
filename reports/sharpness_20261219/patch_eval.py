"""CPU statistics of patch_run.py. (1) AP when only some levels are aligned. (2) Does local sharpness explain the size error?
usage: patch_eval.py <run.npz> <label>"""
import sys
sys.path.insert(0, ".")
import numpy as np, cv2
from pathlib import Path
from scipy.sparse.csgraph import connected_components
from PhaseFDR_Suite import stats
from PhaseFDR_Suite.tools.evaluate import load_val
from SubStride_Suite import metrics
from UAV_Geometry_8Backbones_Suite.runtime import dataset_config
z = np.load(sys.argv[1]); IM, GT = load_val(dataset_config("DUT-Anti-UAV", Path("dataset/DUT-Anti-UAV.yaml"), required=("val",))); N = len(IM)
P = {k[2:]: (z[k].astype(np.float64), z["s_" + k[2:]].astype(np.float64)) for k in z.files if k.startswith("b_")}
def ap(b, s): u = stats.ultra(b, s, GT); return np.array([u["ap50"], u["ap75"], u["ap"]])
b0, s0 = P["none"]; base = ap(b0, s0); f = lambda e: "/".join(f"{v:+.2f}" for v in e - base)
print(f"===== {sys.argv[2]} native {base.round(2)}; AP50/AP75/AP50:95 change when these levels come from the aligned input")
for k in P: print(f"  {'S' + k if k != 'none' else k:<6}{f(ap(*P[k]))}")
g = np.stack([cv2.cvtColor(i, cv2.COLOR_RGB2GRAY) for i in IM]).astype(np.float32)
t = np.stack([cv2.resize(cv2.GaussianBlur(i, (0, 0), 8), (24, 24)).ravel() for i in g]); t = (t - t.mean(1, keepdims=True)) / (t.std(1, keepdims=True) + 1)
n, grp = connected_components(t @ t.T / t.shape[1] > .9); cnt = np.bincount(grp); fold = np.zeros(N, int); load = np.zeros(5)
for q in np.argsort(-cnt): w = load.argmin(); fold[grp == q] = w; load[w] += cnt[q]
def energies(i):
    h = cv2.sepFilter2D(i, -1, np.array([1, 2, 1.]) / 4, np.array([1, 2, 1.]) / 4); e = []
    for m in (i, h): e += [np.gradient(m, axis=1) ** 2, np.gradient(m, axis=0) ** 2]
    return [cv2.integral(v.astype(np.float64)) for v in e]
def code(I, b):
    c, s = b[:, :2] * 640, np.maximum(b[:, 2:] * 640 * 1.6, 6); lo, hi = np.clip(np.floor(c - s / 2), 0, 639).astype(int), np.clip(np.ceil(c + s / 2), 1, 640).astype(int); hi = np.maximum(hi, lo + 1)
    v = np.stack([J[hi[:, 1], hi[:, 0]] - J[lo[:, 1], hi[:, 0]] - J[hi[:, 1], lo[:, 0]] + J[lo[:, 1], lo[:, 0]] for J in I], 1).clip(1e-3); a = np.maximum((hi - lo).prod(1), 1)
    return np.c_[np.log(v[:, 0] / v[:, 2]), np.log(v[:, 1] / v[:, 3]), np.log(v[:, 2:] / a[:, None])]  # sharpness x, y; contrast x, y
ii, jj = np.nonzero(s0 >= .01); B = b0[ii, jj]; F_ = np.zeros((len(ii), 4))
for i in range(N):
    m = ii == i
    if m.any(): F_[m] = code(energies(g[i]), B[m])
lg = np.log(B[:, 2:] * 640); size = np.c_[lg, lg ** 2, lg[:, :1] * lg[:, 1:]]
tgt = np.full((len(ii), 2), np.nan); wt = np.zeros(len(ii))
for i in range(N):
    m = np.nonzero(ii == i)[0]
    if len(m) and len(GT[i]):
        u = metrics.iou(GT[i], B[m]); k = u.argmax(0); ok = u.max(0) >= .5; tgt[m[ok]] = np.log(GT[i][k[ok], 2:] / B[m[ok], 2:]); wt[m[ok]] = s0[i, jj[m[ok]]]
use = wt > 0
print(f"  {n} scene groups; weighted ridge of log(gt/pred) on score>=0.01 boxes, scene-disjoint folds; applied to every such box")
for name, X in (("size only", size), ("sharpness", np.c_[size, F_[:, :2]]), ("sharpness+contrast", np.c_[size, F_]), ("sharpness x size", np.c_[size, F_, F_[:, :2] * lg, F_[:, 2:] * lg])):
    c = np.zeros((len(ii), 2)); r2 = []
    for q in range(5):
        a, v = (fold[ii] != q) & use, fold[ii] == q; mu, sd = X[a].mean(0), X[a].std(0) + 1e-9; A = np.c_[np.ones(a.sum()), (X[a] - mu) / sd]; W = wt[a][:, None]
        for d in (0, 1):
            y = tgt[a, d]; cf = np.zeros(A.shape[1])
            for _ in range(20): h = W[:, 0] / np.maximum(abs(y - A @ cf), .02); cf = np.linalg.solve((A * h[:, None]).T @ A + 1e-1 * np.eye(A.shape[1]), (A * h[:, None]).T @ y)  # L1 fit
            c[v, d] = np.c_[np.ones(v.sum()), (X[v] - mu) / sd] @ cf
    m = use & (np.exp(lg.mean(1)) < 16); mad = lambda e: np.average(abs(e), weights=wt[m])
    nb = b0.copy(); nb[ii, jj, 2:] *= np.exp(c.clip(-.3, .3)); print(f"  {name:<20} |log size error| <16 px {mad(tgt[m].mean(1)):.4f} -> {mad((tgt - c)[m].mean(1)):.4f}   AP {f(ap(nb, s0))}")
