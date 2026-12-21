"""CPU side of the frozen tests; runs in worker processes, so it must not import torch or touch the GPU."""
import sys
sys.path.insert(0, ".")
import numpy as np
from PhaseFDR_Suite import stats
from SubStride_Suite import metrics
GT = None
def init(gt):
    global GT; GT = gt
def average(a, others, scores):
    """boxes (and with scores=True also the scores) of a averaged with the best-matching box of every other view (IoU >= .5)"""
    o, q = a[0].copy(), a[1].copy()
    for i in range(len(GT)):
        j = np.nonzero(a[1][i] >= .01)[0]
        if not len(j): continue
        acc, cnt, sc = o[i, j].copy(), np.ones(len(j)), q[i, j].copy()
        for B, Q in others:
            I = metrics.iou(a[0][i, j], B[i]); c = (I * Q[i][None]).argmax(1); u = I[np.arange(len(j)), c] >= .5
            acc[u] += B[i][c[u]]; cnt[u] += 1; sc += np.where(u, Q[i][c], 0)
        o[i, j] = acc / cnt[:, None]
        if scores: q[i, j] = sc / (1 + len(others))
    return o, q
def score(p, others=None, scores=False):
    if others: p = average(p, others, scores)
    return stats.ultra(*p, GT), stats.coco(*p, GT), stats.by_size(*p, GT)
def line(n, r, ref=None):
    (v, c, z), q = r, ref
    if q is None: return f"{n:<36} {v['ap50']:6.2f} {v['ap75']:6.2f} {v['ap']:6.2f}  coco {c['ap']:6.2f}   " + " ".join(f"{k} {z[k]:.2f}" for k in z)
    return f"{n:<36} {v['ap50'] - q[0]['ap50']:+6.2f} {v['ap75'] - q[0]['ap75']:+6.2f} {v['ap'] - q[0]['ap']:+6.2f}  coco {c['ap'] - q[1]['ap']:+6.2f}   " + " ".join(f"{k} {z[k] - q[2][k]:+.2f}" for k in z)
