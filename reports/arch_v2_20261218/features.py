"""What do frozen E0 features know? Val only, closed-form probes cross-fitted over blocks of 50 consecutive files.
A. target cell (GT < 32 px) vs hard background (E0 background boxes, score >= .05): ridge classifier AUROC per layer
B. residual of the top box after size calibration: ridge / RBF kernel ridge R2 from box-aligned samples of each map
C. local contrast of the target along the neck
usage: features.py <weights> <e0.npz>"""
import os, sys
sys.path.insert(0, ".")
import numpy as np
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu
bind_gpu("0"); os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import cv2, torch
import torch.nn.functional as F
from SubStride_Suite import metrics
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
z = np.load(sys.argv[2]); ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
model = (ck.get("ema") or ck["model"]).float().eval().cuda()
LAY = {"stem1(s2)": 0, "stem3(s2)": 2, "S2": 4, "S3": 5, "S4": 6, "S5": 7, "AIFI": 9, "Y4": 14, "up->P3": 16, "latP3": 17, "X3": 19, "F4": 22, "F5": 25}
cap = {}
for k, i in LAY.items(): model.model[i].register_forward_hook(lambda m, a, o, k=k: cap.__setitem__(k, o))
box, score = z["box"][:, 2], z["score"][:, 2]; G = [z["gt"][z["gt_img"] == i] for i in range(len(box))]
X = {k: [] for k in LAY}; Y, BL, SC, SZ = [], [], [], []
R = {k: [] for k in ("RGB", "stem3(s2)", "S2", "S3", "X3")}; T, RB, PS = [], [], []; C = {k: [] for k in LAY}; CS = []
u = (torch.arange(12) + .5) / 12 * 2 - 1; gy, gx = torch.meshgrid(u, u, indexing="ij"); g12 = torch.stack([gx, gy], -1).cuda()
with torch.no_grad():
    for s in range(0, len(box), 8):
        ims = [cv2.resize(cv2.imread(str(p))[:, :, ::-1], (640, 640)) for p in z["names"][s:s + 8]]
        x = torch.stack([torch.from_numpy(np.ascontiguousarray(i)).permute(2, 0, 1) for i in ims]).cuda().float() / 255; model(x); cap["RGB"] = x
        for b in range(len(ims)):
            i = s + b; g = G[i].astype(np.float64); I = metrics.iou(g, box[i].astype(np.float64)); mx = I.max(0)
            sz = metrics.size_px(g); P = [(q, 1, 1., v) for q, v in zip(g, sz) if v < 32]
            for k in range(len(g)):
                c = np.nonzero(I[k] >= .5)[0]
                if sz[k] < 32: P[[j for j, v in enumerate(sz) if v < 32].index(k)] = (g[k], 1, score[i, c].max() if len(c) else 0., sz[k])
            hard = [j for j in np.argsort(-score[i]) if mx[j] < .1 and score[i, j] >= .05][:4]; P += [(box[i, j], 0, score[i, j], np.sqrt(box[i, j, 2] * box[i, j, 3]) * 640) for j in hard]
            if P:
                pt = torch.tensor(np.array([p[0][:2] for p in P]), dtype=torch.float32).cuda()[None, :, None] * 2 - 1
                for k in LAY: X[k].append(F.grid_sample(cap[k][b:b + 1], pt, align_corners=False)[0, :, :, 0].T.cpu().numpy())
                Y += [p[1] for p in P]; SC += [p[2] for p in P]; SZ += [p[3] for p in P]; BL += [i // 50] * len(P)
            if len(g) == 1:
                j = score[i].argmax(); p = box[i, j].astype(np.float64)
                if metrics.iou(g, p[None])[0, 0] >= .5 and sz[0] < 32:
                    q = torch.tensor(p, dtype=torch.float32).cuda(); grid = ((q[:2] + g12 * q[2:] * 1.0) * 2 - 1)[None]  # 2x box window
                    for k in R:
                        v = F.grid_sample(cap[k][b:b + 1], grid, align_corners=False)[0]; v = F.adaptive_avg_pool2d(v, 6) if k != "RGB" else v
                        R[k].append(v.flatten().cpu().numpy())
                    T.append(np.r_[np.log(g[0, 2:] / p[2:]), (g[0, :2] - p[:2]) / p[2:]]); RB.append(i // 50); PS.append(np.sqrt(p[2] * p[3]) * 640)
                if sz[0] < 32:
                    for k in LAY:
                        f = cap[k][b]; n = f.shape[1]; c = np.minimum((g[0, :2] * n).astype(int), n - 1); yy, xx = np.mgrid[:n, :n]; d = np.maximum(abs(xx - c[0]), abs(yy - c[1]))
                        pad = int(np.ceil(g[0, 2:].max() * n / 2)); m = torch.tensor((d > pad + 1) & (d <= pad + 5)).cuda(); bg = f[:, m]; mu = bg.mean(1)
                        C[k].append(((f[:, c[1], c[0]] - mu).norm() / (bg - mu[:, None]).norm(dim=0).mean()).item())
                    CS.append(sz[0])
Y, BL, SC, SZ, T, RB, PS, CS = map(np.array, (Y, BL, SC, SZ, T, RB, PS, CS))
def auc(s, y):
    r = s.argsort().argsort() + 1.; p = y == 1; return (r[p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum())
dev = "cuda"
def fit(A, t, B, lam, kern=False):
    A, B, t = (torch.tensor(np.asarray(v), dtype=torch.float64, device=dev) for v in (A, B, t)); mu, sd = A.mean(0), A.std(0) + 1e-6; A, B = (A - mu) / sd, (B - mu) / sd; tm = t.mean(0); n = A.shape[1]
    K = (lambda a, b: torch.exp(-torch.cdist(a, b) ** 2 / (2 * n))) if kern else (lambda a, b: a @ b.T / n)
    return (K(B, A) @ torch.linalg.solve(K(A, A) + lam * torch.eye(len(A), device=dev, dtype=torch.float64), t - tm) + tm).cpu().numpy()
def cv(D, t, bl, lam, kern=False, f=5):
    o = np.zeros(np.shape(t), float); h = bl * 7919 % f
    for q in range(f): o[h == q] = fit(D[h != q], t[h != q], D[h == q], lam, kern)
    return o
print(f"A. targets {int(Y.sum())}, hard background {int((1 - Y).sum())}. AUROC, all <32px / <16px. E0 decoder score: {auc(SC, Y):.3f} / {auc(SC[(Y == 0) | (SZ < 16)], Y[(Y == 0) | (SZ < 16)]):.3f}")
X = {k: np.concatenate(v) for k, v in X.items()}; m = (Y == 0) | (SZ < 16); w = Y - Y.mean(); L = SC.clip(1e-4, 1 - 1e-4); L = np.log(L / (1 - L))[:, None]
def line(n, D):
    best = max((auc(p := cv(D, w[:, None], BL, l)[:, 0], Y), l, auc(p[m], Y[m])) for l in (.01, .1, 1)); print(f"   {n:<24}{best[0]:.3f} / {best[2]:.3f}")
for k in LAY: line(k, X[k])
for n, ks in (("X3+F4", ("X3", "F4")), ("X3+F4+S2", ("X3", "F4", "S2")), ("X3+F4+stem3", ("X3", "F4", "stem3(s2)")), ("X3+F4+AIFI", ("X3", "F4", "AIFI")), ("X3+F4+S2+S3+S4", ("X3", "F4", "S2", "S3", "S4"))): line(n, np.concatenate([X[k] for k in ks], 1))
from numpy import concatenate as cat
t0 = T.copy(); bins = np.digitize(PS, (6, 8, 10, 12, 16, 24)); h = RB * 7919 % 5
for q in range(5):
    for b in range(7):
        a = (h != q) & (bins == b); c = (h == q) & (bins == b)
        if a.sum() > 10: t0[c, :2] -= np.median(T[a, :2], 0)
lim = 3 * 1.4826 * np.median(abs(t0 - np.median(t0, 0)), 0); t0 = t0.clip(-lim, lim)
print(f"\nB. cross-fitted R2 of the calibrated residual, {len(T)} targets <32px (log w, log h, dx/w, dy/h); best of 4 settings, so slightly optimistic")
for k in R:
    D = np.array(R[k]); D = D if k != "RGB" else (D - D.mean(1, keepdims=True)) / (D.std(1, keepdims=True) + .02); best = None
    for kern in (False, True):
        for l in (.3, 3):
            r = 1 - ((cv(D, t0, RB, l, kern) - t0) ** 2).sum(0) / ((t0 - t0.mean(0)) ** 2).sum(0); best = r if best is None or r.mean() > best.mean() else best
    print(f"   {k:<12}" + " ".join(f"{v:+.3f}" for v in best))
print("\nC. median target contrast (distance to the local background mean / background spread)")
for k in LAY: print(f"   {k:<12}" + "  ".join(f"{lo}-{hi}px {np.median(np.array(C[k])[(CS >= lo) & (CS < hi)]):.2f}" for lo, hi in ((0, 8), (8, 16), (16, 32))))
