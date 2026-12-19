"""Can the size correction that aligned input gives be learned from the NATIVE training images alone?
Ridge of log(gt/pred) for width and height on the top-20 boxes of augmented train images, applied to the val boxes.
usage: learn_eval.py <run.npz> <label>"""
import sys
sys.path.insert(0, ".")
import numpy as np
from PhaseFDR_Suite import stats
from SubStride_Suite import metrics
z = np.load(sys.argv[1]); D = {}
for n in ("val", "native", "onewarp"):
    b, s = z[n + "_box"].astype(np.float64), z[n + "_score"].astype(np.float64); gt = [np.zeros((0, 4))] * len(b); gi = z[n + "_gi"].astype(int)
    for i in np.unique(gi): gt[i] = z[n + "_gt"][gi == i].astype(np.float64)
    ii, jj = np.nonzero(s >= .01); B = b[ii, jj]; T = np.full((len(ii), 2), np.nan); lg = np.log(B[:, 2:].clip(1e-4) * 640)
    for i in range(len(b)):
        m = np.nonzero(ii == i)[0]
        if len(m) and len(gt[i]): u = metrics.iou(gt[i], B[m]); k = u.argmax(0); ok = u.max(0) >= .5; T[m[ok]] = np.log(gt[i][k[ok], 2:] / B[m[ok], 2:])
    D[n] = dict(b=b, s=s, gt=gt, ii=ii, jj=jj, T=T, lg=lg, W=np.where(np.isfinite(T[:, 0]), s[ii, jj], 0), size=np.c_[lg, lg ** 2, lg[:, :1] * lg[:, 1:]], s3=z[n + "_s3"][ii, jj].astype(np.float64), ds3=z[n + "_ds3"][ii, jj].astype(np.float64))
    m = (D[n]["W"] > 0) & (np.exp(lg.mean(1)) < 16); print(f"{n:<8} size bias log(pred/gt) <16 px, score weighted {-np.average(T[m].mean(1), weights=D[n]['W'][m]):+.4f}   |error| {np.average(abs(T[m].mean(1)), weights=D[n]['W'][m]):.4f}   boxes {m.sum()}")
V = D["val"]
def ap(b): u = stats.ultra(b, V["s"], V["gt"]); return np.array([u["ap50"], u["ap75"], u["ap"]])
base = ap(V["b"]); print(f"===== {sys.argv[2]}: val with the top-20 boxes {base.round(2)}; change of AP50/AP75/AP50:95")
sets = dict(size=("size",), s3=("size", "s3"), tangent=("size", "ds3"), both=("size", "s3", "ds3"))
X = lambda d, c: np.concatenate([d[k] for k in c], 1)
for tr in ("native", "onewarp"):
    d = D[tr]; a = d["W"] > 0
    for n, c in sets.items():
        A0 = X(d, c)[a]; mu, sd = A0.mean(0), A0.std(0) + 1e-9; A = (A0 - mu) / sd; W = d["W"][a][:, None]; Y = d["T"][a].clip(-.4, .4); ym = (W * Y).sum(0) / W.sum(); out = []
        for lam in (1e-3, 1e-2, 1e-1, 1.):
            cf = np.linalg.solve((A * W).T @ A / W.sum() + lam * np.eye(A.shape[1]), (A * W).T @ (Y - ym) / W.sum())
            p = ((X(V, c) - mu) / sd).clip(-6, 6) @ cf + ym; b = V["b"].copy(); b[V["ii"], V["jj"], 2:] *= np.exp(p.clip(-.3, .3)); out.append(f"lam {lam:g} " + "/".join(f"{q:+.2f}" for q in ap(b) - base))
        print(f"  fit on {tr:<8}{n:<8}" + "   ".join(out), flush=True)
