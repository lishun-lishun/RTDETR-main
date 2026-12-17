"""G0-2 (step 2/2): does context-predicted normalisation e = (F - mu(U)) / rho(U) separate targets from hard background
better than the raw fine feature F, on new and on seen val scenes? Everything is fitted on train; val is only scored.

Context predictor (linear stand-in for PCF's 1x1 conv A): ridge U -> F on train random cells, then ridge U -> log|F - mu|,
rescaled per channel so that the normalised residual has unit robust spread on train random cells.
Probe: class-balanced L2 logistic regression, target tokens (GT-centre P3 cell) vs hard background tokens
(final E0 detections, score 0.05-0.4, IoU < 0.1 with every GT). AUROC on val; 95% CI of AUROC differences by image bootstrap.

Pre-registered gate (reports/sspc_detr_structural_redesign_zh.md 8.1, item 2):
  AUROC(e) - AUROC(F) >= +0.02 on new scenes, and >= 0 on seen scenes.

usage: ctx_eval.py <dir with ctx_{train,val}.npz> <dir with val_nn_train.npy>
"""
import sys
import numpy as np, torch

S, O = sys.argv[1], sys.argv[2]
tr, va = np.load(f"{S}/ctx_train.npz"), np.load(f"{S}/ctx_val.npz")
f32 = lambda z, k: z[k].astype(np.float32)
nn_d = np.load(f"{O}/val_nn_train.npy")
rob = lambda x, a=0: 1.4826 * np.median(np.abs(x - np.median(x, a, keepdims=True)), a)


def ridge(X, Y, lam):
    A = np.c_[X, np.ones(len(X), np.float32)].astype(np.float64)
    W = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ Y.astype(np.float64))
    return lambda Z: (np.c_[Z, np.ones(len(Z), np.float32)].astype(np.float64) @ W).astype(np.float32)


# ---- context predictor, fitted on train random cells; held-out check on the other half of the images
Fr, Ur, ir = f32(tr, "rnd_F"), f32(tr, "rnd_U"), tr["rnd_img"]
half = ir % 2 == 0
mu_h = ridge(Ur[half], Fr[half], 1e-3)
r2 = 1 - ((Fr[~half] - mu_h(Ur[~half])) ** 2).sum(0) / ((Fr[~half] - Fr[~half].mean(0)) ** 2).sum(0)
print(f"context mean predictor U(P4) -> F(P3), held-out train images: per-channel R^2 median {np.median(r2):.3f}, "
      f"q10/q90 {np.quantile(r2, .1):.3f}/{np.quantile(r2, .9):.3f}")
mu = ridge(Ur, Fr, 1e-3)
res = Fr - mu(Ur)
ls = ridge(Ur, 0.5 * np.log(res ** 2 + 1e-4), 1e-3)
kc = rob(res / np.exp(ls(Ur)), 0)  # per-channel rescale: unit robust spread on train random cells
print(f"log-scale predictor: corr(pred, log|res|) on fit set {np.corrcoef(ls(Ur).ravel(), 0.5 * np.log(res ** 2 + 1e-4).ravel())[0, 1]:.3f}")


def feats(z, kind):
    F, U, G = f32(z, f"{kind}_F"), f32(z, f"{kind}_U"), f32(z, f"{kind}_G")
    r = F - mu(U); e = np.clip(r / (np.exp(ls(U)) * kc), -6, 6)
    # controls added after the first run (not pre-registered): same width as F+e, but no divisive normalisation
    #   F+U : linear access to the raw context;  F+r : subtractive prediction error only (linear in [F, U])
    return {"F": F, "e": e, "F+e": np.c_[F, e], "F+U": np.c_[F, U], "F+r": np.c_[F, r], "G(global z)": G, "F+G": np.c_[F, G]}


Xtr = {k: (feats(tr, "pos")[k], feats(tr, "neg")[k]) for k in feats(tr, "pos")}
Xva = {k: (feats(va, "pos")[k], feats(va, "neg")[k]) for k in Xtr}
print(f"train tokens: pos {len(tr['pos_img'])}, neg {len(tr['neg_img'])} | val tokens: pos {len(va['pos_img'])}, neg {len(va['neg_img'])}")


def fit_logreg(P, N, lam=1e-3):
    X = np.r_[P, N]; y = np.r_[np.ones(len(P)), np.zeros(len(N))].astype(np.float32)
    m, s = X.mean(0), X.std(0) + 1e-6
    Xt = torch.tensor((X - m) / s); yt = torch.tensor(y)
    w = torch.zeros(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    cw = torch.where(yt > 0, 0.5 / yt.mean(), 0.5 / (1 - yt.mean()))
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (cw * torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt, reduction="none")).mean() + lam * (w ** 2).sum()
        loss.backward(); return loss
    opt.step(closure)
    W, B = w.detach().numpy(), b.item()
    return lambda Z: ((Z - m) / s) @ W + B


def auroc(sp, sn):
    if len(sp) == 0 or len(sn) == 0:
        return np.nan
    r = np.argsort(np.argsort(np.r_[sp, sn])) + 1.0
    return (r[:len(sp)].sum() - len(sp) * (len(sp) + 1) / 2) / (len(sp) * len(sn))


scores = {k: tuple(f(x) for x in Xva[k]) for k, f in ((k, fit_logreg(*Xtr[k])) for k in Xtr)}
pimg, nimg, psz = va["pos_img"], va["neg_img"], va["pos_aux"]
seen_img = nn_d < 0.05
subsets = {
    "all": (np.ones(len(pimg), bool), np.ones(len(nimg), bool)),
    "seen": (seen_img[pimg], seen_img[nimg]),
    "new": (~seen_img[pimg], ~seen_img[nimg]),
    "seen, GT<16px": (seen_img[pimg] & (psz < 16), seen_img[nimg]),
    "seen, GT>=16px": (seen_img[pimg] & (psz >= 16), seen_img[nimg]),
}
print("\nval AUROC (probe fitted on train)")
print("  subset           n_pos n_neg  " + "  ".join(f"{k:>11}" for k in scores))
for name, (mp, mn) in subsets.items():
    print(f"  {name:<16} {mp.sum():>5} {mn.sum():>5}  " + "  ".join(f"{auroc(scores[k][0][mp], scores[k][1][mn]):>11.4f}" for k in scores))

rng = np.random.default_rng(0); B = 1000
print("\nAUROC differences with 95% image-bootstrap CI")
gate = {}
for name in ("all", "seen", "new", "seen, GT<16px"):
    mp, mn = subsets[name]
    imgs = np.unique(np.r_[pimg[mp], nimg[mn]])
    pi = {i: np.nonzero(mp & (pimg == i))[0] for i in imgs}; ni = {i: np.nonzero(mn & (nimg == i))[0] for i in imgs}
    for a, b in (("e", "F"), ("F+e", "F"), ("G(global z)", "F"), ("F+U", "F"), ("F+e", "F+U"), ("F+e", "F+r")):
        d0 = auroc(scores[a][0][mp], scores[a][1][mn]) - auroc(scores[b][0][mp], scores[b][1][mn]); ds = []
        for _ in range(B):
            pick = rng.choice(imgs, len(imgs)); P = np.concatenate([pi[i] for i in pick]); N = np.concatenate([ni[i] for i in pick])
            ds.append(auroc(scores[a][0][P], scores[a][1][N]) - auroc(scores[b][0][P], scores[b][1][N]))
        lo, hi = np.nanquantile(ds, [.025, .975])
        print(f"  {name:<14} {a:>11} - {b}: {d0:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
        gate[(name, a)] = d0

ok_new, ok_seen = gate[("new", "e")] >= 0.02, gate[("seen", "e")] >= 0
print(f"\nPre-registered gate: new-scene delta {gate[('new', 'e')]:+.4f} (>= +0.02: {'PASS' if ok_new else 'FAIL'}), "
      f"seen-scene delta {gate[('seen', 'e')]:+.4f} (>= 0: {'PASS' if ok_seen else 'FAIL'}) -> {'PASS' if ok_new and ok_seen else 'FAIL'}")
