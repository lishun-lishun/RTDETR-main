"""Does X3 at the box centre separate targets from background better than the decoder score, once duplicates are held fixed?
Every comparison is after the same greedy NMS (IoU .5 on the NATIVE score order), so a correction can only re-rank distinct objects.
Folds are by scene. Diagnosis on val, not a proposal. usage: readout.py <ph.npz> <label>"""
import sys
sys.path.insert(0, ".")
import numpy as np, cv2, torch
from scipy.sparse.csgraph import connected_components
from SubStride_Suite import metrics
torch.set_num_threads(4); z = np.load(sys.argv[1]); b0, s0 = z["b_native_0"], z["s_native_0"].astype(np.float64); gi, N = z["gt_img"], len(b0); G = [z["gt"][gi == i].astype(np.float64) for i in range(N)]
O = np.argsort(-s0, 1, kind="stable")[:, :20]; K = np.zeros((N, 20), bool); U = np.zeros((N, 20))
for i in range(N):
    b = b0[i, O[i]].astype(np.float64); I = metrics.iou(b, b); U[i] = metrics.iou(G[i], b).max(0); kept = []
    for j in range(20):
        if all(I[j, k] < .5 for k in kept): kept.append(j)
    K[i, kept] = True
K &= np.take_along_axis(s0, O, 1) >= .01; ii, jj = np.nonzero(K); u, q = U[ii, jj], s0[ii, O[ii, jj]].clip(1e-4, 1 - 1e-4); l = np.log(q / (1 - q)); X = z["feat"][ii, jj].astype(np.float64)
def ev(v):
    r = []
    for i in range(N): m = ii == i; r.append(dict(box=b0[i, O[i, jj[m]]].astype(np.float64), score=v[m], gt=G[i]))
    return 100 * metrics.evaluate(r)
im = [cv2.resize(cv2.imread(str(p), 0), (640, 640)) for p in z["names"]]; t = np.stack([cv2.resize(cv2.GaussianBlur(i, (0, 0), 8), (24, 24)).ravel() for i in im]).astype(np.float32); t = (t - t.mean(1, keepdims=True)) / (t.std(1, keepdims=True) + 1)
n, grp = connected_components(t @ t.T / t.shape[1] > .9); cnt = np.bincount(grp); fold = np.zeros(N, int); load = np.zeros(5)
for g in np.argsort(-cnt): f = load.argmin(); fold[grp == g] = f; load[f] += cnt[g]
fo = fold[ii]; use = (u >= .5) | (u < .1); y = (u >= .5).astype(float)
def auc(s): s, p = s[use], y[use] == 1; r = np.argsort(np.argsort(s)) + 1.; return (r[p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum())
base = ev(l); d = lambda e: "/".join(f"{v:+.2f}" for v in (e[0] - base[0], e[5] - base[5], (e - base).mean()))
print(f"===== {sys.argv[2]} after NMS: {base[0]:.2f}/{base[5]:.2f}/{base.mean():.2f}; {int(y.sum())} targets, {int((u < .1).sum())} background boxes, AUROC of the decoder score {auc(l):.4f}")
for name, c in (("X3", slice(0, 256)), ("X3+F4", slice(0, 512)), ("shuffled X3", slice(0, 256))):
    D = X[:, c] if name[0] == "X" else X[np.random.default_rng(0).permutation(len(X))][:, c]
    for lam in (.01, .1, 1., 10.):
        add = np.zeros(len(ii))
        for f in range(5):
            a, h = (fo != f) & use, fo == f; A = torch.tensor(D[a]); mu, sd = A.mean(0), A.std(0) + 1e-6; A = (A - mu) / sd; w = torch.zeros(A.shape[1], dtype=torch.float64, requires_grad=True); k = torch.zeros(1, dtype=torch.float64, requires_grad=True); ya, la = torch.tensor(y[a]), torch.tensor(l[a])
            o = torch.optim.LBFGS([w, k], max_iter=300, tolerance_grad=1e-7, line_search_fn="strong_wolfe")
            def step(): o.zero_grad(); v = torch.nn.functional.binary_cross_entropy_with_logits(A @ w + k + la, ya) + lam / 2 * (w ** 2).sum(); v.backward(); return v
            o.step(step); add[h] = ((torch.tensor(D[h]) - mu) / sd @ w.detach()).numpy()
        print(f"   {name:<12} lam {lam:<5g} {d(ev(l + add))}   AUROC {auc(l + add):.4f}", flush=True)
