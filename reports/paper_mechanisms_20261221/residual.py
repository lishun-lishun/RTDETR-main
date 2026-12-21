"""Shape of the localisation error (premises of TOLF and UGS), val. Residuals of the top-scoring box with IoU >= .5: dx/w, dy/h, log w, log h.
kurtosis = excess kurtosis (Gauss 0, Laplace 3) raw and after dividing by the spread of the size bin; spread ratio = robust spread of <8 px against >= 64 px; |z|>3 = share of heavy-tail samples
rho = Spearman correlation of |residual| with size, and of the size-normalised |residual| with 1 - score (is there extra predictable uncertainty?)
usage: residual.py <dir>"""
import pickle, sys
sys.path[:0] = ["."]
import numpy as np
from scipy import stats as T
from SubStride_Suite import metrics
d = sys.argv[1]; GT = pickle.load(open(f"{d}/gt.pkl", "rb"))
for lab in ("E0", "B1"):
    z = dict(np.load(f"{d}/{lab}_plain.npz")); R = []
    for i, g in enumerate(GT):
        if not len(g): continue
        I = metrics.iou(np.asarray(g, float), z["b"][i])
        for k in range(len(g)):
            j = np.nonzero(I[k] >= .5)[0]
            if len(j): j = j[z["s"][i, j].argmax()]; b = z["b"][i, j]; t = g[k]; R.append([np.sqrt(t[2] * t[3]) * 640, z["s"][i, j], (b[0] - t[0]) / t[2], (b[1] - t[1]) / t[3], np.log(b[2] / t[2]), np.log(b[3] / t[3])])
    R = np.array(R); s = R[:, 0]; bins = np.digitize(s, [8, 16, 32, 64]); mad = lambda x: 1.4826 * np.median(abs(x - np.median(x))); print(f"{lab}: {len(R)} matched targets")
    for c, n in enumerate(("dx/w", "dy/h", "log w", "log h"), 2):
        x = R[:, c]; q = np.concatenate([[mad(x[bins == b])] for b in range(5)]); y = np.empty_like(x)
        for b in range(5): y[bins == b] = (x[bins == b] - np.median(x[bins == b])) / q[b]
        print(f"  {n:6} kurtosis raw {T.kurtosis(x):6.1f}, by size {T.kurtosis(y):6.1f}, skew {T.skew(y):+.2f}, |z|>3 {100 * (abs(y) > 3).mean():4.1f}% (Gauss 0.3%); spread by size " + " ".join(f"{v:.3f}" for v in q) + f"; rho(|r|, size) {T.spearmanr(abs(x), s)[0]:+.2f}, rho(|z|, 1-score) {T.spearmanr(abs(y), 1 - R[:, 1])[0]:+.2f}")

