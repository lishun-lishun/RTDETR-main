"""Val error breakdown for two independently trained native R18s (CPU). usage: errors.py <e0.npz> <b1.npz> <fp_out.npz>"""
import sys
sys.path.insert(0, ".")
import numpy as np
from SubStride_Suite import metrics
Z = {n: dict(np.load(p)) for n, p in zip(("E0", "B1"), sys.argv[1:3])}
seen = np.load("DSF_Suite/data/val_nn_train.npy") < .05
BINS = ((0, 8), (8, 16), (16, 32), (32, 1e9))
thr = metrics.IOU_THR if hasattr(metrics, "IOU_THR") else np.arange(.5, .96, .05)
ev = lambda R: 100 * metrics.evaluate(R)
def recs(z, box=None, score=None):
    b = z["box"][:, 2] if box is None else box; s = z["score"][:, 2] if score is None else score
    return [dict(box=b[i].astype(np.float64), score=s[i].astype(np.float64), gt=z["G"][i]) for i in range(len(b))]
for z in Z.values():
    z["G"] = [z["gt"][z["gt_img"] == i].astype(np.float64) for i in range(len(z["box"]))]
def prim(z):
    """per GT: index of the highest-scoring detection assigned to it (max IoU GT, IoU>=0.1), -1 if none; IoU table"""
    out = []
    for i, g in enumerate(z["G"]):
        I = metrics.iou(g, z["box"][i, 2].astype(np.float64)); own = I.argmax(0); mx = I.max(0)
        for k in range(len(g)):
            c = np.nonzero((own == k) & (mx >= .1))[0]
            out.append((i, k, c[z["score"][i, 2, c].argmax()] if len(c) else -1, c[I[k, c].argmax()] if len(c) else -1))
    return out
out = {}
for n, z in Z.items():
    base = ev(recs(z)); P = prim(z); z["P"] = P
    s, b = z["score"][:, 2], z["box"][:, 2].astype(np.float64)
    size = np.array([metrics.size_px(z["G"][i][k:k + 1])[0] for i, k, *_ in P])
    iou = np.array([metrics.iou(z["G"][i][k:k + 1], b[i, j:j + 1])[0, 0] if j >= 0 else 0 for i, k, j, _ in P])
    best = np.array([metrics.iou(z["G"][i][k:k + 1], b[i, j:j + 1])[0, 0] if j >= 0 else 0 for i, k, _, j in P])
    ps = np.array([s[i, j] if j >= 0 else 0 for i, k, j, _ in P])
    z.update(size=size, iou=iou, ps=ps, base=base)
    print(f"\n===== {n}: AP50 {base[0]:.2f} AP75 {base[5]:.2f} AP50:95 {base.mean():.2f}")
    # working point: threshold with the best F1 at IoU 0.5
    mxi = [metrics.iou(g, b[i]) for i, g in enumerate(z["G"])]
    M = np.array([I.max(0) for I in mxi]); primary = np.zeros_like(s, bool)
    for (i, k, j, _), u in zip(P, iou):
        if j >= 0 and u >= .5: primary[i, j] = True
    ts = np.linspace(.05, .9, 86); f1 = [2 * (primary & (s >= t)).sum() / ((s >= t).sum() + len(P)) for t in ts]; t = ts[int(np.argmax(f1))]
    fn = ~((iou >= .5) & (ps >= t)); fp = (s >= t) & ~primary
    print(f"best F1 {max(f1):.4f} at score {t:.2f}: FN {fn.sum()} of {len(P)}, FP {fp.sum()} (background {(fp & (M < .1)).sum()}, poorly located {(fp & (M >= .1) & (M < .5)).sum()}, duplicate {(fp & (M >= .5)).sum()})")
    cat = np.where(best < .1, "none", np.where(best < .5, "loc<.5", np.where(ps < t, "lowscore", "top<.5")))
    print("FN cause by GT size (no box at all / boxes but all IoU<.5 / good box, score below threshold / good box outranked by a bad one)")
    for lo, hi in BINS:
        m = fn & (size >= lo) & (size < hi); print(f"  {lo}-{hi:g}: {m.sum():3d}/{((size >= lo) & (size < hi)).sum()}  " + " ".join(f"{c}:{(cat[m] == c).sum()}" for c in ("none", "loc<.5", "lowscore", "top<.5")))
    img = np.array([p[0] for p in P]); print(f"  seen scenes: FN {fn[seen[img]].sum()}/{seen[img].sum()}, background FP {(fp & (M < .1))[seen].sum()} on {seen.sum()} images; new: FN {fn[~seen[img]].sum()}/{(~seen[img]).sum()}, FP {(fp & (M < .1))[~seen].sum()} on {(~seen).sum()}")
    # images whose top detection is background
    top = s.argmax(1); bad = M[np.arange(len(s)), top] < .1; print(f"  images whose highest score is background: {bad.sum()}; their GT size median {np.median([metrics.size_px(g).min() for g, q in zip(z['G'], bad) if q]):.1f}px; FP box size median {np.median(metrics.size_px(b[np.arange(len(s)), top][bad])):.1f}px")
    z["top_bad"] = bad
    ii, jj = np.nonzero((M < .1) & (s >= .15)); out[n + "_fp"] = np.c_[ii, b[ii, jj], s[ii, jj]]; out[n + "_fn"] = np.array([(i, *z["G"][i][k], q, u) for (i, k, *_), q, u, f in zip(P, ps, best, fn) if f])
    # oracles
    def rep(sel, how):
        bb = b.copy()
        for q, (i, k, j, _) in enumerate(P):
            if sel[q] and j >= 0:
                g = z["G"][i][k]
                if how in ("loc", "size"): bb[i, j, 2:] = g[2:]
                if how in ("loc", "centre"): bb[i, j, :2] = g[:2]
        return ev(recs(z, box=bb))
    d = lambda e: f"{e[0] - base[0]:+6.2f} {e[5] - base[5]:+6.2f} {e.mean() - base.mean():+6.2f}"
    print(f"oracle (changes)                       AP50   AP75  AP50:95")
    for lo, hi in BINS:
        m = (size >= lo) & (size < hi); print(f"  perfect location, GT {lo}-{hi:g}".ljust(36) + d(rep(m, "loc")) + f"   | size only {rep(m, 'size')[5] - base[5]:+.2f}, centre only {rep(m, 'centre')[5] - base[5]:+.2f} (AP75)   GT share {m.mean():.1%}, top-1 fails .75: {(iou[m] < .75).sum()} ({(iou[m] < .75).mean():.0%})")
    sb = np.where(M < .1, 0, s); e = ev(recs(z, score=sb)); print("  remove background boxes".ljust(36) + d(e))
    sw, bb = s.copy(), b.copy(); inv = 0
    for i, k, j, q in P:
        if j >= 0 and q != j: sw[i, j], sw[i, q] = s[i, q], s[i, j]
    for (i, k, j, q), u, v in zip(P, iou, best): inv += u < .75 <= v
    print("  best same-target query takes score".ljust(36) + d(ev(recs(z, score=sw))) + f"   | Inv75-type targets {inv}")
    order = s.copy(); ok = [(i, j, u) for (i, k, j, _), u in zip(P, iou) if j >= 0]; v = np.sort([s[i, j] for i, j, _ in ok]); rk = np.argsort(np.argsort([u for *_, u in ok]))
    for (i, j, _), r in zip(ok, rk): order[i, j] = v[r]
    print("  primaries re-ranked by true IoU".ljust(36) + d(ev(recs(z, score=order))))
    r75 = 100 * (iou >= .75).mean(); rb = 100 * (best >= .75).mean(); print(f"  recall at IoU .75: top-1 {r75:.2f}, any query {rb:.2f}; Gap75 = {rb - base[5]:.2f}")
a, c = Z["E0"], Z["B1"]
print(f"\n===== two independent models. images with a background top-1: E0 {a['top_bad'].sum()}, B1 {c['top_bad'].sum()}, both {(a['top_bad'] & c['top_bad']).sum()}")
m0 = (a["iou"] < .75); m1 = (c["iou"] < .75); print(f"targets failing .75: E0 {m0.sum()}, B1 {m1.sum()}, both {(m0 & m1).sum()}; expected if independent {m0.mean() * m1.mean() * len(m0):.0f}")
print("residual variance split on targets both models hit (IoU>=.5): shared = covariance between models (label noise + common error); private = per-model variance\n  GT px      n   log w: shared sd, private sd   log h            centre x px       centre y px      mean size bias")
for lo, hi in BINS:
    R0, R1, sg = [], [], []
    for q in np.nonzero((a["iou"] >= .5) & (c["iou"] >= .5) & (a["size"] >= lo) & (a["size"] < hi))[0]:
        i, k, j, _ = a["P"][q]; j1 = c["P"][q][2]; g = a["G"][i][k]
        f = lambda p: np.r_[np.log(p[2:] / g[2:]), (p[:2] - g[:2]) * 640]
        R0.append(f(a["box"][i, 2, j].astype(float))); R1.append(f(c["box"][i, 2, j1].astype(float)))
    R0, R1 = np.array(R0), np.array(R1); cell = []
    for d_ in range(4):
        x, y = R0[:, d_] - np.median(R0[:, d_]), R1[:, d_] - np.median(R1[:, d_]); l = 3 * 1.4826 * np.median(abs(np.r_[x, y])); x, y = x.clip(-l, l), y.clip(-l, l)
        cv = (x * y).mean(); v = ((x ** 2).mean() + (y ** 2).mean()) / 2; cell.append(f"{np.sqrt(max(cv, 0)):.3f} {np.sqrt(max(v - cv, 0)):.3f}")
    print(f"  {lo}-{hi:g}".ljust(11) + f"{len(R0):4d}   " + "      ".join(cell) + f"     {np.median(R0[:, :2]):+.3f}/{np.median(R1[:, :2]):+.3f}")
def partner(z, B, S):
    """for every detection with score>=.01: best partner (IoU*score) in the other set"""
    b = z["box"][:, 2].astype(np.float64).copy(); agree = np.zeros(b.shape[:2]); avg = b.copy(); ps = np.zeros_like(agree)
    for i in range(len(b)):
        j = np.nonzero(z["score"][i, 2] >= .01)[0]
        if len(j):
            I = metrics.iou(b[i, j], B[i].astype(np.float64)); c_ = (I * S[i][None]).argmax(1); u = I[np.arange(len(j)), c_]
            agree[i, j] = u; ps[i, j] = S[i][c_] * (u >= .5); g = u >= .5; avg[i, j[g]] = (b[i, j[g]] + B[i][c_[g]]) / 2
    return avg, agree, ps
print("\n===== averaging and agreement (inference-only probes, NOT proposals)")
half = np.arange(len(a["box"])) // 50 % 2 == 0
for n, z, o in (("E0", a, c), ("B1", c, a)):
    for nm, B, S_ in (("own flip", z["fbox"], z["fscore"]), ("other model", o["box"][:, 2], o["score"][:, 2])):
        avg, ag, ps = partner(z, B, S_); s = z["score"][:, 2]
        e1, e2 = ev(recs(z, box=avg)), ev(recs(z, score=(s + ps) / 2))
        res = []
        for fit, app in ((half, ~half), (~half, half)):  # pick the exponent on one half, apply it to the other
            sub = lambda m, sc: [r for r, q in zip(recs(z, score=sc), m) if q]
            ks = (0, .25, .5, 1, 2); k = ks[int(np.argmax([ev(sub(fit, s * np.maximum(ag, 1e-3) ** k)).mean() for k in ks]))]
            x, y = ev(sub(app, s)), ev(sub(app, s * np.maximum(ag, 1e-3) ** k)); res.append((y[0] - x[0], y[5] - x[5], (y - x).mean(), k))
        res = np.array(res); d = lambda e: f"{e[0] - z['base'][0]:+.2f}/{e[5] - z['base'][5]:+.2f}/{(e - z['base']).mean():+.2f}"
        print(f"{n} + {nm:<12} mean box {d(e1)}   mean score {d(e2)}   score x box-agreement^k (cross-fitted, k={res[0, 3]:g},{res[1, 3]:g}) {res[:, 0].mean():+.2f}/{res[:, 1].mean():+.2f}/{res[:, 2].mean():+.2f}   [AP50/AP75/AP50:95]")
np.savez(sys.argv[3], names=a["names"], **out)
