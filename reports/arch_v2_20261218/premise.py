"""Premise checks on frozen E0, val only.
P1 shift jitter: move the image by s px, move boxes back. s=32 is a multiple of every stride (floor), smaller s also exposes aliasing.
P2 readout: does X3/F4 at the box centre know more than the decoder score? Fitted across held-out SCENE groups, judged by AP.
P3 neck: scale the coarse top-down input of the P3 fusion (layer 16) by a factor.
usage: premise.py <weights> <e0.npz>"""
import os, sys
sys.path.insert(0, ".")
import numpy as np
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu
bind_gpu("0"); os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import cv2, torch
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from scipy.sparse.csgraph import connected_components
from SubStride_Suite import metrics
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
z = np.load(sys.argv[2]); ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False); model = (ck.get("ema") or ck["model"]).float().eval().cuda()
N = len(z["box"]); G = [z["gt"][z["gt_img"] == i].astype(np.float64) for i in range(N)]
with ThreadPoolExecutor(6) as ex: IM = np.stack(list(ex.map(lambda p: cv2.resize(cv2.imread(str(p))[:, :, ::-1], (640, 640)), z["names"])))
ev = lambda b, s, idx=range(N): 100 * metrics.evaluate([dict(box=b[i].astype(np.float64), score=s[i].astype(np.float64), gt=G[i]) for i in idx])
cap = {}
for k, i in (("X3", 19), ("F4", 22), ("AIFI", 9)): model.model[i].register_forward_hook(lambda m, a, o, k=k: cap.__setitem__(k, o))
def run(shift=0, feat=False):
    B, Sc, Ft = [], [], []
    with torch.no_grad():
        for s in range(0, N, 8):
            x = torch.from_numpy(IM[s:s + 8]).cuda().permute(0, 3, 1, 2).float() / 255
            if shift: x = F.pad(x, (shift, 0, shift, 0), mode="replicate")[:, :, :640, :640]
            y = model(x)[0]; b, c = y[..., :4].clone(), y[..., 4:].max(-1).values
            if feat:
                o = c.topk(20, 1).indices; p = b.gather(1, o[..., None].expand(-1, -1, 2)); Ft.append((o.cpu().numpy(), torch.cat([F.grid_sample(cap[k], p[:, :, None] * 2 - 1, align_corners=False)[..., 0].transpose(1, 2) for k in ("X3", "F4")], -1).cpu().numpy()))
            b[..., :2] -= shift / 640; B.append(b.cpu().numpy()); Sc.append(c.cpu().numpy())
    return np.concatenate(B), np.concatenate(Sc), Ft
b0, s0, Ft = run(feat=True); base = ev(b0, s0); d = lambda e, r=base: f"{e[0] - r[0]:+.2f}/{e[5] - r[5]:+.2f}/{(e - r).mean():+.2f}"
print(f"base AP50/75/50:95 {base[0]:.2f}/{base[5]:.2f}/{base.mean():.2f}")
def top(b, s, i): return b[i, s[i].argmax()].astype(np.float64)
inner = [i for i in range(N) if len(G[i]) == 1 and (G[i][0, :2] - G[i][0, 2:] / 2).min() > .07 and (G[i][0, :2] + G[i][0, 2:] / 2).max() < .93 and metrics.iou(G[i], top(b0, s0, i)[None])[0, 0] >= .5]
SH = {0: (b0, s0)}
print(f"\nP1. box jitter of the same target under an image shift, {len(inner)} single-target images: robust sd of log w | log h | centre px, size <16 / >=16; AP after averaging matched boxes of shift 0 and s")
sz = np.array([metrics.size_px(G[i])[0] for i in inner])
def average(sets):
    b = b0.astype(np.float64).copy()
    for i in range(N):
        j = np.nonzero(s0[i] >= .01)[0]; acc = b[i, j].copy(); cnt = np.ones(len(j))
        for B, Q in sets:
            if len(j):
                I = metrics.iou(b0[i, j].astype(np.float64), B[i].astype(np.float64)); c = (I * Q[i][None]).argmax(1); u = I[np.arange(len(j)), c] >= .5; acc[u] += B[i][c[u]]; cnt[u] += 1
        b[i, j] = acc / cnt[:, None]
    return b
for s in (1, 2, 3, 4, 6, 8, 16, 32):
    b, q, _ = run(s); SH[s] = (b, q); r = []
    for i in inner:
        p0, p1 = top(b0, s0, i), top(b, q, i); r.append(np.r_[np.log(p1[2:] / p0[2:]), (p1[:2] - p0[:2]) * 640] if metrics.iou(p0[None], p1[None])[0, 0] > .3 else np.full(4, np.nan))
    r = np.array(r); sd = lambda m, c: 1.4826 * np.nanmedian(abs(r[m, c] - np.nanmedian(r[m, c]))); f = lambda m: f"{sd(m, 0):.4f} | {sd(m, 1):.4f} | {(sd(m, 2) + sd(m, 3)) / 2:.3f}"
    print(f"   shift {s:2d}: {f(sz < 16)}    {f(sz >= 16)}    lost {np.isnan(r[:, 0]).sum():3d}   shifted alone {d(ev(b, q))}   averaged with shift 0 {d(ev(average([(b, q)]), s0))}")
print("   average of shifts 0,1,2,3,4,6:", d(ev(average([SH[k] for k in (1, 2, 3, 4, 6)]), s0)), "  average of 0,8,16,32:", d(ev(average([SH[k] for k in (8, 16, 32)]), s0)))
# scene groups among val images from blurred thumbnails
t = np.stack([cv2.resize(cv2.GaussianBlur(cv2.cvtColor(i, cv2.COLOR_RGB2GRAY), (0, 0), 8), (24, 24)).ravel() for i in IM]).astype(np.float32); t = (t - t.mean(1, keepdims=True)) / (t.std(1, keepdims=True) + 1); C = t @ t.T / t.shape[1]
n, grp = connected_components(C > .9); sizes = np.bincount(grp); print(f"\nP2. {n} scene groups, largest {sizes.max()} images")
fold = np.zeros(N, int); load = np.zeros(5)
for g in np.argsort(-sizes): q = load.argmin(); fold[grp == g] = q; load[q] += sizes[g]
print("   images per fold", load.astype(int))
O = np.concatenate([a for a, _ in Ft]); X = np.concatenate([a for _, a in Ft]); Q = np.take_along_axis(s0, O, 1); keep = Q >= .01
U = np.stack([metrics.iou(G[i], b0[i, O[i]].astype(np.float64)).max(0) if len(G[i]) else np.zeros(20) for i in range(N)]); L = np.log(Q.clip(1e-4, 1 - 1e-4) / (1 - Q.clip(1e-4, 1 - 1e-4)))
def logistic(A, y, off, B, offB, lam):
    A, B, y, off, offB = (torch.tensor(v, dtype=torch.float64, device="cuda") for v in (A, B, y, off, offB)); mu, sd = A.mean(0), A.std(0) + 1e-6; A, B = (A - mu) / sd, (B - mu) / sd
    w = torch.zeros(A.shape[1] + 2, device="cuda", dtype=torch.float64); w[-1] = 1; A, B = (torch.cat([v, torch.ones(len(v), 1, device="cuda", dtype=torch.float64), o[:, None]], 1) for v, o in ((A, off), (B, offB))); R = torch.full((len(w),), lam * len(A), device="cuda", dtype=torch.float64); R[-2:] = 1e-6; w0 = torch.zeros_like(w); w0[-1] = 1
    for _ in range(12): p = (A @ w).sigmoid(); w = w - torch.linalg.solve((A.T * (p * (1 - p)).clamp_min(1e-5)) @ A + torch.diag(R), A.T @ (p - y) + R * (w - w0))
    return (B @ w).sigmoid().cpu().numpy()
ii, jj = np.nonzero(keep); fo = fold[ii]
def auc(s, y): r = s.argsort().argsort() + 1.; p = y == 1; return (r[p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum())
for name, cols in (("X3", slice(0, 256)), ("F4", slice(256, 512)), ("X3+F4", slice(0, 512))):
    for tgt in ("object", "IoU"):
        y = (U[ii, jj] >= .5).astype(float) if tgt == "object" else np.where(U[ii, jj] >= .5, U[ii, jj], 0)
        for lam in (.003, .03, .3):
            p = np.zeros(len(ii))
            for f in range(5): a, c = fo != f, fo == f; p[c] = logistic(X[ii[a], jj[a]][:, cols], y[a], L[ii[a], jj[a]], X[ii[c], jj[c]][:, cols], L[ii[c], jj[c]], lam)
            s = s0.copy() * 1e-3; s[ii, O[ii, jj]] = p; h = (U[ii, jj] >= .5) | (U[ii, jj] < .1); yy = (U[ii, jj] >= .5).astype(int)
            print(f"   {name:<6} target {tgt:<7} lam {lam:<6} AP {d(ev(b0, s))}   AUROC object vs background {auc(Q[ii, jj][h], yy[h]):.4f} -> {auc(p[h], yy[h]):.4f}")
print("\nP3. coarse input of the P3 fusion scaled; median IoU of the best query by GT size (0-8, 8-16, 16-32, 32+)")
fac = [1.]; model.model[16].register_forward_hook(lambda m, a, o: o * fac[0])
for v in (1., .5, .75, .9, 1.1, 1.25):
    fac[0] = v; b, q, _ = run(); r = [(metrics.size_px(g[None])[0], metrics.iou(g[None], b[i].astype(np.float64))[0].max()) for i in range(N) for g in G[i]]; r = np.array(r)
    print(f"   x{v:<5} {d(ev(b, q))}   " + " ".join(f"{np.median(r[(r[:, 0] >= lo) & (r[:, 0] < hi), 1]):.3f}" for lo, hi in ((0, 8), (8, 16), (16, 32), (32, 1e9))))
