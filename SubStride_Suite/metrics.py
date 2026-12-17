"""Per-scale AP with the Ultralytics matching rule, and the post-hoc size-calibration control.

Records are dicts with `box` (D,4) normalized xywh, `score` (D,) and `gt` (G,4) normalized xywh, in the
stretched 640 input frame (IoU is invariant to the anisotropic stretch). On full sets the overall numbers
reproduce the validator (E0 val: 0.9414 / 0.6539 here vs 0.942 / 0.657 from Ultralytics). Images without any
GT (background images) are kept: their detections count as false positives, as in the validator.
"""

import numpy as np

TH = np.linspace(0.5, 0.95, 10)
BINS = ((0, 8), (8, 16), (16, 32), (32, 64), (64, float("inf")))
CAL_EDGES = np.array([0, 6, 8, 10, 12, 14, 16, 20, 24, 32, 48, 64, 128, np.inf])
_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def xyxy(b):
    return np.concatenate([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)


def iou(a, b):
    a, b = xyxy(a), xyxy(b)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    return inter / ((a[:, 2:] - a[:, :2]).prod(-1)[:, None] + (b[:, 2:] - b[:, :2]).prod(-1)[None] - inter + 1e-12)


def match(i_gd):
    """DetectionValidator.match_predictions: per threshold, each GT takes its highest-scoring candidate."""
    res = -np.ones((i_gd.shape[1], len(TH)), int)
    for t, th in enumerate(TH):
        gi, di = np.nonzero(i_gd >= th)
        if not len(gi):
            continue
        o = i_gd[gi, di].argsort()[::-1]
        gi, di = gi[o], di[o]
        _, u = np.unique(di, return_index=True)
        gi, di = gi[u], di[u]  # ordered by detection index, i.e. by score
        _, u = np.unique(gi, return_index=True)
        res[di[u], t] = gi[u]
    return res


def _ap(tp, conf, npos):
    if npos == 0 or len(tp) == 0:  # ap_per_class skips the class: AP 0, not the 0.5 of an empty PR curve
        return 0.0
    o = np.argsort(-conf, kind="stable")
    tp = tp[o]
    c, f = np.cumsum(tp), np.cumsum(1 - tp)
    rec, prec = c / max(npos, 1), c / np.maximum(c + f, 1e-12)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(np.concatenate(([1.0], prec, [0.0])))))
    x = np.linspace(0, 1, 101)
    return float(_trapz(np.interp(x, mrec, mpre), x))


def size_px(b, imgsz=640):
    return np.sqrt(b[:, 2] * b[:, 3]) * imgsz


def evaluate(recs, lo=None, hi=None, imgsz=640):
    """AP at the 10 IoU thresholds. With lo/hi, COCO-style area-range restriction on sqrt(area) in pixels."""
    tps, confs, keeps, npos = [], [], [], 0
    for r in recs:
        g, b, s = r["gt"], r["box"], r["score"]
        o = np.argsort(-s, kind="stable")
        b, s = b[o], s[o]
        gm = np.ones(len(g), bool) if lo is None else (size_px(g, imgsz) >= lo) & (size_px(g, imgsz) < hi)
        npos += int(gm.sum())
        if not len(b):
            continue
        m = match(iou(g, b)) if len(g) else -np.ones((len(b), len(TH)), int)
        tp = np.zeros((len(b), len(TH)))
        keep = np.ones((len(b), len(TH)), bool)
        din = None if lo is None else (size_px(b, imgsz) >= lo) & (size_px(b, imgsz) < hi)
        for t in range(len(TH)):
            mt = m[:, t]
            hit = mt >= 0
            tp[hit, t] = gm[mt[hit]]
            # matched to a GT outside the bin -> ignored (COCO area range); background images have no GT and
            # nothing matches, so every detection there stays a false positive (or follows its own size below)
            in_bin = np.zeros(len(mt), bool)
            in_bin[hit] = gm[mt[hit]]
            keep[hit & ~in_bin, t] = False
            if din is not None:
                keep[~hit, t] = din[~hit]
        tps.append(tp), confs.append(s), keeps.append(keep)
    if not tps:
        return np.zeros(len(TH))
    tp, conf, keep = np.concatenate(tps), np.concatenate(confs), np.concatenate(keeps)
    return np.array([_ap(tp[keep[:, t], t], conf[keep[:, t]], npos) for t in range(len(TH))])


def scale_table(recs, imgsz=640):
    rows = []
    for lo, hi in BINS:
        n = sum(int(((size_px(r["gt"], imgsz) >= lo) & (size_px(r["gt"], imgsz) < hi)).sum()) for r in recs if len(r["gt"]))
        a = evaluate(recs, lo, hi, imgsz)
        rows.append(dict(bin=f"[{lo},{hi if hi < float('inf') else 'inf'})", n_gt=n, ap50=a[0], ap75=a[5], ap5095=a.mean(),
                         ap80=a[6], ap90=a[8]))
    a = evaluate(recs)
    rows.append(dict(bin="all", n_gt=sum(len(r["gt"]) for r in recs), ap50=a[0], ap75=a[5], ap5095=a.mean(),
                     ap80=a[6], ap90=a[8]))
    return rows


def size_bias(recs, imgsz=640):
    """Median predicted/GT area of the validator-matched box (IoU>=0.5) per GT size bin."""
    out = {f"[{lo},{hi if hi < float('inf') else 'inf'})": [] for lo, hi in BINS}
    for r in recs:
        g = r["gt"]
        if not len(g):
            continue
        o = np.argsort(-r["score"], kind="stable")
        b = r["box"][o]
        I = iou(g, b)
        for k in range(len(g)):
            hit = np.nonzero(I[k] >= 0.5)[0]
            if len(hit):
                s = size_px(g[k:k + 1], imgsz)[0]
                key = next(f"[{lo},{hi if hi < float('inf') else 'inf'})" for lo, hi in BINS if lo <= s < hi)
                out[key].append(b[hit[0], 2] * b[hit[0], 3] / (g[k, 2] * g[k, 3]))
    return {k: (float(np.median(v)) if v else None, len(v)) for k, v in out.items()}


def fit_calibration(recs, imgsz=640, min_count=15):
    """Median log(GT/pred) of w and h per predicted-size bin, from validator-matched boxes."""
    pairs = []
    for r in recs:
        g = r["gt"]
        if not len(g):
            continue
        o = np.argsort(-r["score"], kind="stable")
        b = r["box"][o]
        I = iou(g, b)
        for k in range(len(g)):
            hit = np.nonzero(I[k] >= 0.5)[0]
            if len(hit):
                p = b[hit[0]]
                pairs.append((np.sqrt(p[2] * p[3]) * imgsz, np.log(g[k, 2] / p[2]), np.log(g[k, 3] / p[3])))
    P = np.array(pairs).reshape(-1, 3)
    j = np.digitize(P[:, 0], CAL_EDGES) - 1
    cw, ch = np.zeros(len(CAL_EDGES) - 1), np.zeros(len(CAL_EDGES) - 1)
    for i in range(len(CAL_EDGES) - 1):
        m = j == i
        if m.sum() >= min_count:
            cw[i], ch[i] = np.median(P[m, 1]), np.median(P[m, 2])
    return dict(edges=CAL_EDGES.tolist(), log_w=cw.tolist(), log_h=ch.tolist())


def apply_calibration(recs, cal, imgsz=640):
    edges, cw, ch = np.array(cal["edges"]), np.array(cal["log_w"]), np.array(cal["log_h"])
    out = []
    for r in recs:
        b = r["box"].copy()
        j = np.clip(np.digitize(size_px(b, imgsz), edges) - 1, 0, len(cw) - 1)
        b[:, 2] *= np.exp(cw[j])
        b[:, 3] *= np.exp(ch[j])
        out.append(dict(r, box=b))
    return out


def markdown(rows):
    lines = ["| GT sqrt(area) px | n GT | AP50 | AP75 | AP@0.8 | AP@0.9 | AP50:95 |", "|---|---:|---:|---:|---:|---:|---:|"]
    lines += [f"| {r['bin']} | {r['n_gt']} | {r['ap50']:.4f} | {r['ap75']:.4f} | {r['ap80']:.4f} | {r['ap90']:.4f} | "
              f"{r['ap5095']:.4f} |" for r in rows]
    return "\n".join(lines)
