"""AP of the saved predictions (differences against the plain run), and query consensus: every box becomes the mean of the boxes of all queries that overlap it.
usage: score.py <dir> edits | consensus | combine"""
import glob, os, pickle, sys
sys.path[:0] = [".", "reports/phase_bank_20261220"]
import numpy as np, score as Z
from SubStride_Suite import metrics
def load(d, n): z = np.load(f"{d}/{n}.npz"); return z["b"], z["s"]
def consensus(p, tau, a, power=1):
    B, S = p[0].copy(), p[1]
    for i in range(len(B)):
        j = np.nonzero(S[i] >= .01)[0]
        if len(j) < 2: continue
        W = metrics.iou(p[0][i, j], p[0][i, j]); W = np.where(W >= tau, W ** power, 0) * S[i, j][None] ** a; B[i, j] = W @ p[0][i, j] / W.sum(1, keepdims=True)
    return B, S
def job(d, lab, n, c): p = load(d, f"{lab}_{n}"); return Z.score(consensus(p, *c) if c else p)
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    d, mode = sys.argv[1:3]; GT = pickle.load(open(f"{d}/gt.pkl", "rb"))
    with ProcessPoolExecutor(8, initializer=Z.init, initargs=(GT,)) as ex:
        for lab in ("E0", "B1"):
            ref = ex.submit(job, d, lab, "plain", None); J = [("plain", ref)]
            if mode == "edits": J += [(n, ex.submit(job, d, lab, n, None)) for n in sorted(os.path.basename(f)[3:-4] for f in glob.glob(f"{d}/{lab}_*.npz")) if n != "plain"]
            else: J += [(f"IoU>={t} score^{a}", ex.submit(job, d, lab, "plain", (t, a))) for t in (.5, .7, .8, .9) for a in (0, 1, 2)]
            for k, (n, f) in enumerate(J): print(lab, Z.line(n, f.result(), ref.result() if k else None), flush=True)
