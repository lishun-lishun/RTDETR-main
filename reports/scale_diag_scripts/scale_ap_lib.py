import numpy as np
TH = np.linspace(0.5, 0.95, 10)
def xyxy(b):
    return np.concatenate([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)


def iou(a, b):
    a, b = xyxy(a), xyxy(b)
    lt = np.maximum(a[:, None, :2], b[None, :, :2]); rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    return inter / ((a[:, 2:] - a[:, :2]).prod(-1)[:, None] + (b[:, 2:] - b[:, :2]).prod(-1)[None] - inter + 1e-12)


def match(i_gd):  # ultralytics match_predictions: IoU-greedy unique pairs, per threshold -> det matched gt index or -1
    G, D = i_gd.shape
    res = -np.ones((D, len(TH)), int)
    for t, th in enumerate(TH):
        gi, di = np.nonzero(i_gd >= th)
        if not len(gi):
            continue
        v = i_gd[gi, di]; o = v.argsort()[::-1]; gi, di = gi[o], di[o]
        _, u = np.unique(di, return_index=True); gi, di = gi[u], di[u]  # now ordered by det index = by score
        _, u = np.unique(gi, return_index=True); res[di[u], t] = gi[u]
    return res


def ap_curve(tp, conf, npos):
    o = np.argsort(-conf, kind="stable"); tp = tp[o]
    aps = []
    for t in range(tp.shape[1]):
        c = np.cumsum(tp[:, t]); f = np.cumsum(1 - tp[:, t])
        rec = c / max(npos, 1); prec = c / np.maximum(c + f, 1e-12)
        mrec = np.concatenate(([0.0], rec, [1.0])); mpre = np.concatenate(([1.0], prec, [0.0]))
        mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
        x = np.linspace(0, 1, 101); aps.append(getattr(np, "trapezoid", getattr(np, "trapz", None))(np.interp(x, mrec, mpre), x))
    return np.array(aps)


def evaluate(recs, gt_in=None, det_in=None, conf_thr=0.001):
    """COCO-style restricted AP: GT outside gt_in are ignored, as are dets matched to them; unmatched dets kept if det_in."""
    tps, confs, npos = [], [], 0
    for r in recs:
        g, b, s = r["gt"], r["box"], r["score"]
        o = np.argsort(-s, kind="stable"); b, s = b[o], s[o]  # validator sorts dets by confidence
        gm = np.ones(len(g), bool) if gt_in is None else gt_in(r, g)
        npos += int(gm.sum())
        if not len(b):
            continue
        m = match(iou(g, b)) if len(g) else -np.ones((len(b), len(TH)), int)
        keep = np.ones((len(b), len(TH)), bool); tp = np.zeros((len(b), len(TH)))
        for t in range(len(TH)):
            mt = m[:, t]; hit = mt >= 0
            tp[hit, t] = gm[mt[hit]]
            keep[hit & ~gm[np.maximum(mt, 0)], t] = False
            if det_in is not None:
                keep[~hit, t] = det_in(r, b[~hit])
        # a det kept at some thresholds but not others: emulate per-threshold by zero weight (approx: drop via conf=-inf)
        for t in range(len(TH)):
            pass
        tps.append(np.where(keep, tp, np.nan)); confs.append(s)
    if not tps:
        return np.zeros(len(TH))
    tp = np.concatenate(tps); conf = np.concatenate(confs)
    aps = []
    for t in range(len(TH)):
        k = ~np.isnan(tp[:, t])
        aps.append(ap_curve(tp[k, t:t + 1], conf[k], npos)[0])
    return np.array(aps)


