"""CPU statistics of phase_run.py. usage: phase_eval.py <run.npz> <label>"""
import sys
sys.path.insert(0, ".")
import numpy as np, cv2, torch
from scipy.sparse.csgraph import connected_components
from SubStride_Suite import metrics
torch.set_num_threads(4)
z = np.load(sys.argv[1]); lab = sys.argv[2]; gi, gt = z["gt_img"], z["gt"]; P = {k[2:]: (z[k], z["s_" + k[2:]]) for k in z.files if k.startswith("b_")}; N = len(P["native_0"][0]); G = [gt[gi == i].astype(np.float64) for i in range(N)]
ev = lambda b, s: 100 * metrics.evaluate([dict(box=b[i].astype(np.float64), score=s[i].astype(np.float64), gt=G[i]) for i in range(N)])
b0, s0 = P["native_0"]; base = ev(b0, s0); d = lambda e, r=base: f"{e[0] - r[0]:+.2f}/{e[5] - r[5]:+.2f}/{(e - r).mean():+.2f}"
top = lambda b, s, i: b[i, s[i].argmax()].astype(np.float64)
single = [i for i in range(N) if len(G[i]) == 1 and (G[i][0, :2] - G[i][0, 2:] / 2).min() > .07 and (G[i][0, :2] + G[i][0, 2:] / 2).max() < .93 and metrics.iou(G[i], top(b0, s0, i)[None])[0, 0] >= .5]; sz = np.array([metrics.size_px(G[i])[0] for i in single]); tiny = sz < 16
def average(n, ks):
    b, s = P[f"{n}_0"]; o = b.astype(np.float64).copy()
    for i in range(N):
        j = np.nonzero(s[i] >= .01)[0]
        if not len(j): continue
        acc, cnt = o[i, j].copy(), np.ones(len(j))
        for k in ks:
            B, Q = P[f"{n}_{k}"]; I = metrics.iou(b[i, j].astype(np.float64), B[i].astype(np.float64)); c = (I * Q[i][None]).argmax(1); u = I[np.arange(len(j)), c] >= .5; acc[u] += B[i][c[u]]; cnt[u] += 1
        o[i, j] = acc / cnt[:, None]
    return o
print(f"===== {lab}: {base[0]:.2f}/{base[5]:.2f}/{base.mean():.2f}; deltas are AP50/AP75/AP50:95 against native shift 0")
print("variant     shift 0              averaged over shifts 0-3 (vs own shift 0)   jitter <16px: sd(log w, log h, centre px) at shift 1 | 2 | 3")
for n in ("native", "filter", "pool3", "stem3", "both3", "both5", "all3"):
    b, s = P[f"{n}_0"]; e = ev(b, s); a = ev(average(n, (1, 2, 3)), s); J = []
    for k in (1, 2, 3):
        r = []
        for i in np.array(single)[tiny]:
            p, q = top(b, s, i), top(*P[f"{n}_{k}"], i); r.append(np.r_[np.log(q[2:] / p[2:]), (q[:2] - p[:2]) * 640] if metrics.iou(p[None], q[None])[0, 0] > .3 else np.full(4, np.nan))
        sd = 1.4826 * np.nanmedian(abs(np.array(r) - np.nanmedian(r, 0)), 0); J.append(f"{sd[0]:.3f} {sd[1]:.3f} {sd[2:].mean():.2f}")
    print(f"{n:<9}{d(e):>20}   {d(a, e):>20}   total {d(a):>20}   " + " | ".join(J), flush=True)
print("coarse path of the P3 fusion scaled")
def partner(B, S):
    o = b0.astype(np.float64).copy()
    for i in range(N):
        j = np.nonzero(s0[i] >= .01)[0]
        if len(j): I = metrics.iou(b0[i, j].astype(np.float64), B[i].astype(np.float64)); c = (I * S[i][None]).argmax(1); u = I[np.arange(len(j)), c] >= .5; o[i, j[u]] = B[i][c[u]]
    return o
for v in (.25, .5, .75):
    b, s = P[f"coarse{v}_0"]; print(f"   x{v:<5}{d(ev(b, s))}   its boxes with the native scores {d(ev(partner(b, s), s0))}", flush=True)
# readout test, folds by scene
im = [cv2.resize(cv2.imread(str(p), 0), (640, 640)) for p in z["names"]]; t = np.stack([cv2.resize(cv2.GaussianBlur(i, (0, 0), 8), (24, 24)).ravel() for i in im]).astype(np.float32); t = (t - t.mean(1, keepdims=True)) / (t.std(1, keepdims=True) + 1)
n, grp = connected_components(t @ t.T / t.shape[1] > .9); cnt = np.bincount(grp); fold = np.zeros(N, int); load = np.zeros(5)
for g in np.argsort(-cnt): q = load.argmin(); fold[grp == g] = q; load[q] += cnt[g]
O = np.argsort(-s0, 1, kind="stable")[:, :20]; X = z["feat"]; Q = np.take_along_axis(s0, O, 1); U = np.stack([metrics.iou(G[i], b0[i, O[i]].astype(np.float64)).max(0) for i in range(N)]); ii, jj = np.nonzero(Q >= .01); fo = fold[ii]; u = U[ii, jj]; q = Q[ii, jj].clip(1e-4, 1 - 1e-4); l = np.log(q / (1 - q)); D = X[ii, jj]
use = (u >= .5) | (u < .1); y = (u >= .5).astype(float)
def auc(s, y): r = np.argsort(np.argsort(s)) + 1.; p = y == 1; return (r[p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum())
print(f"readout: {n} scene groups, {int(y.sum())} object boxes, {int((u < .1).sum())} background boxes; correction = w*feature added to the decoder logit, converged L-BFGS, huge lam must give 0")
for name, cols in (("X3", slice(0, 256)), ("X3+F4", slice(0, 512))):
    for lam in (.01, .1, 1., 10., 1e5):
        add = np.zeros(len(ii)); gn = 0
        for f in range(5):
            a, c = (fo != f) & use, fo == f; A = torch.tensor(D[a][:, cols], dtype=torch.float64); mu, sd = A.mean(0), A.std(0) + 1e-6; A = (A - mu) / sd; w = torch.zeros(A.shape[1], dtype=torch.float64, requires_grad=True); c0 = torch.zeros(1, dtype=torch.float64, requires_grad=True); ya, la = torch.tensor(y[a]), torch.tensor(l[a], dtype=torch.float64)
            opt = torch.optim.LBFGS([w, c0], max_iter=300, tolerance_grad=1e-7, line_search_fn="strong_wolfe")
            def step(): opt.zero_grad(); v = torch.nn.functional.binary_cross_entropy_with_logits(A @ w + c0 + la, ya) + lam / 2 * (w ** 2).sum(); v.backward(); return v
            opt.step(step); step(); gn = max(gn, w.grad.abs().max().item()); add[c] = ((torch.tensor(D[c][:, cols], dtype=torch.float64) - mu) / sd @ w.detach()).numpy()
        s = s0 * 1e-3; s = s.astype(np.float64); s[ii, O[ii, jj]] = 1 / (1 + np.exp(-(l + add))); print(f"   {name:<6} lam {lam:<8g} {d(ev(b0, s))}   AUROC {auc(l[use], y[use]):.4f} -> {auc((l + add)[use], y[use]):.4f}   max grad {gn:.0e}", flush=True)
