"""CPU side of the frozen tests; runs in worker processes, so it must not import torch or touch the GPU."""
import sys
sys.path.insert(0, ".")
import numpy as np
from PhaseFDR_Suite import stats
from SubStride_Suite import metrics
GT = None
def init(gt):
    global GT; GT = gt
def average(a, others):
    """scores and recall of a; its boxes averaged with the best-matching box of the others (IoU >= .5)"""
    o = a[0].copy()
    for i in range(len(GT)):
        j = np.nonzero(a[1][i] >= .01)[0]
        if not len(j): continue
        acc, cnt = o[i, j].copy(), np.ones(len(j))
        for B, Q in others: I = metrics.iou(a[0][i, j], B[i]); c = (I * Q[i][None]).argmax(1); u = I[np.arange(len(j)), c] >= .5; acc[u] += B[i][c[u]]; cnt[u] += 1
        o[i, j] = acc / cnt[:, None]
    return o, a[1]
def score(p, others=None):
    if others: p = average(p, others)
    return stats.ultra(*p, GT), stats.coco(*p, GT), stats.by_size(*p, GT)
def line(n, r, ref=None):
    (v, c, z), q = r, ref
    if q is None: return f"{n:<36} {v['ap50']:6.2f} {v['ap75']:6.2f} {v['ap']:6.2f}  coco {c['ap']:6.2f}   " + " ".join(f"{k} {z[k]:.2f}" for k in z)
    return f"{n:<36} {v['ap50'] - q[0]['ap50']:+6.2f} {v['ap75'] - q[0]['ap75']:+6.2f} {v['ap'] - q[0]['ap']:+6.2f}  coco {c['ap'] - q[1]['ap']:+6.2f}   " + " ".join(f"{k} {z[k] - q[2][k]:+.2f}" for k in z)
