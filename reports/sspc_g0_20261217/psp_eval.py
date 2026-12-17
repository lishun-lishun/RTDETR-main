"""G0-1 (step 2/2): can the pixel scale-space probe measure tiny-target width/height, and is it independent evidence
from the encoder proposal? Calibration is fitted on train only and applied to val.

Pre-registered gate (reports/sspc_detr_structural_redesign_zh.md 8.1, item 1), per axis on val, GT dimension 8-24 px:
  slope of log PSP size on log GT size in [0.8, 1.2]; |median bias| <= 0.05 in the 8-16 and 16-24 px bins;
  Pearson correlation between the PSP error and the encoder-proposal error < 0.5.

usage: psp_eval.py <dir with psp_{train,val}.npz> <dir with dets_e0_*.npz and layers_e0_*.npz>
"""
import sys
sys.path.insert(0, ".")
import numpy as np
from SubStride_Suite import metrics

S, O = sys.argv[1], sys.argv[2]
BINS = [3, 8, 16, 24, 32, 64, 1e9]
rob = lambda x: 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan


def peak(r, sig, grid):
    """log sigma* by parabolic interpolation of log R over log2 sigma, on the chosen scale grid."""
    r, ls = np.log(r[:, grid] + 1e-12), np.log2(sig[grid])
    k = r.argmax(1); out = ls[k].astype(np.float64)
    inner = (k > 0) & (k < len(grid) - 1); i = np.nonzero(inner)[0]; kk = k[i]
    a, b, c = r[i, kk - 1], r[i, kk], r[i, kk + 1]
    den = a - 2 * b + c
    off = np.where(np.abs(den) > 1e-9, 0.5 * (a - c) / den, 0.0)
    step = ls[1] - ls[0]
    out[i] = ls[kk] + np.clip(off, -0.5, 0.5) * step
    return out * np.log(2.0), k  # natural log of sigma*, raw argmax index


def load(split):
    z = np.load(f"{S}/psp_{split}.npz"); d = np.load(f"{O}/dets_e0_{split}.npz"); L = np.load(f"{O}/layers_e0_{split}.npz")
    assert len(z["gt"]) == len(d["gt"]) and np.allclose(z["gt"], d["gt"], atol=1e-6), "GT order differs from dets file"
    gt, gti = d["gt"].astype(np.float64), d["gt_img"]
    lb, lsc, leb = L["box"][:, 2].astype(np.float64), L["score"][:, 2], L["enc_box"].astype(np.float64)  # read once
    enc = np.full((len(gt), 2), np.nan); fin = np.full((len(gt), 2), np.nan)
    for k in range(len(gt)):
        i = gti[k]; I = metrics.iou(gt[k:k + 1], lb[i])[0]
        if I.max() < 0.3:
            continue
        j = int(np.argmax(np.where(I >= 0.3, lsc[i], -1)))
        enc[k] = np.log(leb[i, j, 2:4] / gt[k, 2:4]); fin[k] = np.log(lb[i, j, 2:4] / gt[k, 2:4])
    return dict(z=z, gt=gt, enc=enc, fin=fin)


D = {s: load(s) for s in ("train", "val")}
sig = D["train"]["z"]["sig"]
GRIDS = {"octave (design, 5 scales)": np.arange(0, 9, 2), "half-octave (9 scales, sensitivity)": np.arange(9)}
summary = {}
for gname, grid in GRIDS.items():
    print(f"\n=== PSP scale grid: {gname}")
    for ax, key, col in (("x / width", "rx", 2), ("y / height", "ry", 3)):
        ls = {s: peak(D[s]["z"][key], sig, grid)[0] for s in D}
        gw = {s: np.log(D[s]["gt"][:, col] * 640) for s in D}
        fitm = (np.exp(gw["train"]) >= 3) & (np.exp(gw["train"]) < 32)
        c = np.median(gw["train"][fitm] - ls["train"][fitm])  # train-fitted offset, slope fixed at 1
        pred = {s: ls[s] + c for s in D}
        print(f"\n-- axis {ax}: train-fitted log offset c = {c:+.3f} (sigma* = {np.exp(-c):.3f} x size)")
        print("   split bin        n    PSP bias  PSP rstd | enc rstd  L2 rstd | corr(PSP err, enc err) Pearson/Spearman")
        res = {}
        for s in ("train", "val"):
            px = np.exp(gw[s]); e = pred[s] - gw[s]; ee = D[s]["enc"][:, col - 2]; ef = D[s]["fin"][:, col - 2]
            for lo, hi in zip(BINS[:-1], BINS[1:]):
                m = (px >= lo) & (px < hi)
                if m.sum() < 10:
                    continue
                mm = m & np.isfinite(ee)
                ra = lambda x: np.argsort(np.argsort(x))
                pr = np.corrcoef(e[mm], ee[mm])[0, 1] if mm.sum() > 10 else np.nan
                sp = np.corrcoef(ra(e[mm]), ra(ee[mm]))[0, 1] if mm.sum() > 10 else np.nan
                print(f"   {s:<5} [{lo:>3},{hi:>5}) {m.sum():>5}  {np.median(e[m]):+.3f}    {rob(e[m]):.3f}  |  {rob(ee[mm]):.3f}    {rob(ef[mm]):.3f} | {pr:+.2f} / {sp:+.2f}")
                res[(s, lo)] = (np.median(e[m]), pr)
            m = (px >= 8) & (px < 24)
            slope = np.polyfit(gw[s][m], pred[s][m], 1)[0]
            # robust slope: OLS through the medians of 8 equal-count GT-size bins
            q = np.quantile(gw[s][m], np.linspace(0, 1, 9)); xm, ym = [], []
            for a, b in zip(q[:-1], q[1:]):
                mb = m & (gw[s] >= a) & (gw[s] <= b); xm.append(np.median(gw[s][mb])); ym.append(np.median(pred[s][mb]))
            rs = np.polyfit(xm, ym, 1)[0]
            print(f"   {s:<5} slope of log PSP size on log GT size, 8-24 px: OLS {slope:.3f}, binned-median {rs:.3f}")
            res[(s, "slope")] = (slope, rs)
        summary[(gname, ax)] = res

print("\n=== Pre-registered gate (val, design grid)")
ok_all = True
for ax in ("x / width", "y / height"):
    r = summary[("octave (design, 5 scales)", ax)]
    sl = r[("val", "slope")][0]; b1, c1 = r[("val", 8)]; b2, c2 = r[("val", 16)]
    ok = (0.8 <= sl <= 1.2) and abs(b1) <= 0.05 and abs(b2) <= 0.05 and c1 < 0.5 and c2 < 0.5
    ok_all &= ok
    print(f"  {ax}: slope {sl:.3f} | bias 8-16 {b1:+.3f}, 16-24 {b2:+.3f} | corr 8-16 {c1:+.2f}, 16-24 {c2:+.2f} -> {'PASS' if ok else 'FAIL'}")
print(f"  overall: {'PASS' if ok_all else 'FAIL'}")

print("\n=== Supplementary: does PSP add information to the encoder proposal? (train-fitted linear combination, val)")
grid = GRIDS["octave (design, 5 scales)"]
for ax, key, col in (("width", "rx", 2), ("height", "ry", 3)):
    X = {}
    for s in D:
        ls = peak(D[s]["z"][key], sig, grid)[0]; g = np.log(D[s]["gt"][:, col] * 640)
        le = D[s]["enc"][:, col - 2] + g  # log encoder size
        lf = D[s]["fin"][:, col - 2] + g
        X[s] = (g, le, ls, lf)
    g, le, ls, lf = X["train"]; m = np.isfinite(le) & (np.exp(g) < 32) & (np.exp(g) >= 3)
    A1 = np.c_[np.ones(m.sum()), le[m]]; A2 = np.c_[A1, ls[m]]
    w1 = np.linalg.lstsq(A1, g[m], rcond=None)[0]; w2 = np.linalg.lstsq(A2, g[m], rcond=None)[0]
    g, le, ls, lf = X["val"]
    for lo, hi in ((3, 8), (8, 16), (16, 32)):
        m = np.isfinite(le) & (np.exp(g) >= lo) & (np.exp(g) < hi)
        p1 = w1[0] + w1[1] * le[m]; p2 = w2[0] + w2[1] * le[m] + w2[2] * ls[m]
        print(f"  {ax} [{lo},{hi}) n={m.sum()}: enc alone (affine) bias {np.median(p1 - g[m]):+.3f} rstd {rob(p1 - g[m]):.3f} | "
              f"enc+PSP bias {np.median(p2 - g[m]):+.3f} rstd {rob(p2 - g[m]):.3f} | final L2 bias {np.median(lf[m] - g[m]):+.3f} rstd {rob(lf[m] - g[m]):.3f}")
    print(f"  {ax} weights: enc alone {np.round(w1, 3)}, enc+PSP {np.round(w2, 3)}")
