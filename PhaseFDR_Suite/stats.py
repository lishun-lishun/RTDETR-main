"""Accuracy under two matching rules and the mechanism metrics of docs/arch_exploration_v2.md, section 5 (numpy only).

ultra  the repository protocol (Ultralytics matching, PR curve closed linearly to (1, 0))
coco   score-greedy matching per threshold and 101-point precision, as pycocotools with maxDets = 300
The first one rewards dropping low-score boxes, so every evaluation must contain exactly 300 boxes per image.
"""

import numpy as np
from scipy.stats import spearmanr

from SubStride_Suite import metrics

QUERIES = 300
TH = np.linspace(0.5, 0.95, 10)


def check_boxes(box, score):
    if box.ndim != 3 or box.shape[1:] != (QUERIES, 4) or score.shape != box.shape[:2]:
        raise ValueError(f"Expected {QUERIES} boxes per image, got {box.shape} / {score.shape}")
    if not (np.isfinite(box).all() and np.isfinite(score).all()):
        raise ValueError("Non-finite predictions")


def ultra(box, score, gt):
    e = metrics.evaluate([dict(box=b, score=s, gt=g) for b, s, g in zip(box, score, gt)])
    return dict(ap50=100 * float(e[0]), ap75=100 * float(e[5]), ap=100 * float(e.mean()))


def coco(box, score, gt):
    tps, scores = [], []
    for b, s, g in zip(box, score, gt):
        o = np.argsort(-s, kind="stable")
        iou = metrics.iou(g, b[o]) if len(g) else np.zeros((0, len(o)))
        m = np.zeros((len(o), len(TH)), bool)
        for t, th in enumerate(TH):
            free = np.ones(len(g), bool)
            for a in np.nonzero((iou >= th - 1e-10).any(0))[0]:
                v = np.where(free, iou[:, a], -1)
                k = len(v) - 1 - v[::-1].argmax()  # pycocotools keeps the last of equal IoUs
                if v[k] >= th - 1e-10:
                    free[k] = False
                    m[a, t] = True
        tps.append(m)
        scores.append(s[o])
    tp, s = np.concatenate(tps), np.concatenate(scores)
    o = np.argsort(-s, kind="stable")
    c = tp[o].cumsum(0)
    n = sum(len(g) for g in gt)
    rec, prec = c / n, c / np.arange(1, len(o) + 1)[:, None]
    ap = []
    for t in range(len(TH)):
        p = np.maximum.accumulate(prec[::-1, t])[::-1]
        k = np.searchsorted(rec[:, t], np.linspace(0, 1, 101), side="left")
        ap.append(np.where(k < len(p), p[np.minimum(k, len(p) - 1)], 0).mean())
    return dict(ap50=100 * float(ap[0]), ap75=100 * float(ap[5]), ap=100 * float(np.mean(ap)))


def primary(box, score, gt):
    """One row per target: image, target, highest-score box assigned to it (IoU >= 0.1, nearest target), best IoU."""
    rows = []
    for i, g in enumerate(gt):
        if not len(g):
            continue
        iou = metrics.iou(g, box[i])
        own, top = iou.argmax(0), iou.max(0)
        for k in range(len(g)):
            c = np.nonzero((own == k) & (top >= 0.1))[0]
            j = c[score[i, c].argmax()] if len(c) else -1
            rows.append((i, k, j, iou[k, j] if j >= 0 else 0.0, iou[k].max()))
    return rows


def localization(box, score, gt, ap75, width=None):
    """Size error of targets < 16 px, Gap75 / Inv75 and, with FDR, whether the distribution width ranks the errors."""
    rows = primary(box, score, gt)
    iou, best = np.array([r[3] for r in rows]), np.array([r[4] for r in rows])
    out = dict(gap75=100 * float((best >= 0.75).mean()) - ap75, inv75=int(((iou < 0.75) & (best >= 0.75) & (iou > 0)).sum()))
    ok = [(i, k, j, u) for i, k, j, u, _ in rows if j >= 0 and u >= 0.5]
    if sum(np.sqrt(gt[i][k][2] * gt[i][k][3]) * 640 < 16 for i, k, _, _ in ok) < 10:
        return out  # too few detected targets for size statistics, e.g. a smoke checkpoint
    G, B = np.array([gt[i][k] for i, k, _, _ in ok]), np.array([box[i, j] for i, _, j, _ in ok])
    size = np.sqrt(G[:, 2] * G[:, 3]) * 640
    err, small = np.log(B[:, 2:] / G[:, 2:]), size < 16
    out["size_err"] = float(np.abs(err[small]).mean())
    out["size_bias_3_8"] = float(np.median(err[size < 8])) if (size < 8).any() else None
    if width is not None:
        w = np.array([width[i, j] for i, _, j, _ in ok])  # mean edge sd relative to the reference box
        out["spearman_width_iou_error"] = float(spearmanr(w, 1 - np.array([u for *_, u in ok])).statistic)
        out["spearman_small"] = float(spearmanr(w[small], 1 - np.array([u for *_, u in ok])[small]).statistic)
    return out


def background(box, score, gt, seen):
    """Background boxes above the score of the best F1 (IoU 0.5), in scenes seen in training and in new ones."""
    n = sum(len(g) for g in gt)
    far = np.array([metrics.iou(g, b).max(0) < 0.1 if len(g) else np.ones(len(b), bool) for g, b in zip(gt, box)])
    hit = np.zeros_like(far)
    for i, _, j, u, _ in primary(box, score, gt):
        if j >= 0 and u >= 0.5:
            hit[i, j] = True
    ts = np.linspace(0.05, 0.9, 86)
    f1 = [2 * (hit & (score >= t)).sum() / ((score >= t).sum() + n) for t in ts]
    t = ts[int(np.argmax(f1))]
    fp = (far & (score >= t)).sum(1)
    return dict(f1=float(max(f1)), threshold=float(t), bg_seen=int(fp[seen].sum()), bg_new=int(fp[~seen].sum()))


def jitter(shifted, gt, shifts):
    """Robust sd of the change of the same target (< 16 px) when the image moves by s px; {s: (log w, log h, centre px)}."""
    b0, s0 = shifted[0]
    keep = []
    for i, g in enumerate(gt):
        if len(g) == 1 and metrics.size_px(g)[0] < 16 and (g[0, :2] - g[0, 2:] / 2).min() > 0.07 and (
                g[0, :2] + g[0, 2:] / 2).max() < 0.93 and metrics.iou(g, b0[i, s0[i].argmax()][None])[0, 0] >= 0.5:
            keep.append(i)
    out = {}
    for s in shifts:
        b, q = shifted[s]
        d = []
        for i in keep:
            p, r = b0[i, s0[i].argmax()], b[i, q[i].argmax()]
            if metrics.iou(p[None], r[None])[0, 0] > 0.3:
                d.append(np.r_[np.log(r[2:] / p[2:]), (r[:2] - p[:2]) * 640])
        d = np.array(d).reshape(-1, 4)
        if len(d) < 10:
            return {}
        sd = 1.4826 * np.median(np.abs(d - np.median(d, 0)), 0)
        out[s] = (float(sd[0]), float(sd[1]), float(sd[2:].mean()))
    return out


def phase_average(shifted, shifts=(1, 2, 3)):
    """Boxes of shift 0 averaged with their counterparts under the other shifts. Diagnosis only; all 300 boxes stay."""
    b0, s0 = shifted[0]
    out = b0.copy()
    for i in range(len(b0)):
        j = np.nonzero(s0[i] >= 0.01)[0]
        if not len(j):
            continue
        acc, n = out[i, j].copy(), np.ones(len(j))
        for s in shifts:
            b, q = shifted[s]
            iou = metrics.iou(b0[i, j], b[i])
            c = (iou * q[i][None]).argmax(1)
            u = iou[np.arange(len(j)), c] >= 0.5
            acc[u] += b[i][c[u]]
            n[u] += 1
        out[i, j] = acc / n[:, None]
    return out


def by_size(box, score, gt):
    """AP50:95 of the images whose largest target falls in each range (px at 640)."""
    size = np.array([metrics.size_px(g).max() if len(g) else -1 for g in gt])
    out = {}
    for name, lo, hi in (("<16", 0, 16), ("16-64", 16, 64), (">=64", 64, np.inf)):
        k = np.nonzero((size >= lo) & (size < hi))[0]
        out[name] = ultra(box[k], score[k], [gt[i] for i in k])["ap"] if len(k) else None
    return out


def deltas(control, candidate, rule="ultra"):
    return {k: [b[rule][k] - a[rule][k] for a, b in zip(control, candidate)] for k in ("ap50", "ap75", "ap")}


def jitter_ratio(control, candidate):
    if any(not r["jitter"] for r in [*control, *candidate]):
        raise ValueError("Too few detected targets for the mechanism metrics; no verdict")
    sd = lambda r: np.mean([{int(s): v for s, v in r["jitter"].items()}[q][0] for q in (1, 2, 3)])  # JSON keys are strings
    return [float(sd(b) / sd(a)) for a, b in zip(control, candidate)]


def judge_factorial(new, prior):
    """Registered 2x2 rules (README, written before training). new: {arm: [seed 2, seed 3]} for B, P, FL, PFL;
    prior: {arm: [seed 0, seed 1]} for B and P from round 1. All thresholds are those of RULES["main"].

    FDR+LQE  four same-batch pairs, FL - B and PFL - P. Mean over the four pairs; each seed's mean must be > 0.
    PSD      P - B over seeds 0-3. Both new seeds must be > 0. Jitter: mean reduction over the four seeds >= 40%.
    """
    lim, out = RULES["main"], {}
    ok = lambda m: all(m[k] >= lim[k] for k in lim)
    mean = lambda d: {k: float(np.mean(v)) for k, v in d.items()}

    ctrl, cand = new["B"] + new["P"], new["FL"] + new["PFL"]  # s2, s3 without PSD, then s2, s3 with PSD
    if any("size_err" not in r["loc"] for r in ctrl + cand):
        raise ValueError("Too few detected targets for the mechanism metrics; no verdict")
    d = {m: deltas(ctrl, cand, m) for m in ("ultra", "coco")}
    per_seed = [float(np.mean(d["ultra"]["ap"][i::2])) for i in (0, 1)]
    err = [b["loc"]["size_err"] - a["loc"]["size_err"] for a, b in zip(ctrl, cand)]
    f = dict(pairs=["FL-B s2", "FL-B s3", "PFL-P s2", "PFL-P s3"], delta=d, mean=mean(d["ultra"]), per_seed=per_seed,
             accuracy=bool(ok(mean(d["ultra"])) and min(per_seed) > 0), coco_agrees=bool(np.mean(d["coco"]["ap"]) > 0),
             mechanism=dict(size_error_lower=all(float(np.mean(err[i::2])) < 0 for i in (0, 1)),
                            width_ranks_errors=all(r["loc"].get("spearman_width_iou_error", 0) >= 0.3 for r in cand)))
    f["verdict"] = _verdict(f)
    out["FDR+LQE"] = f

    ctrl, cand = prior["B"] + new["B"], prior["P"] + new["P"]
    d, ratio = {m: deltas(ctrl, cand, m) for m in ("ultra", "coco")}, jitter_ratio(ctrl, cand)
    p = dict(pairs=["P-B s0", "P-B s1", "P-B s2", "P-B s3"], delta=d, mean=mean(d["ultra"]), jitter_ratio=ratio,
             accuracy=bool(ok(mean(d["ultra"])) and min(d["ultra"]["ap"][2:]) > 0), coco_agrees=bool(np.mean(d["coco"]["ap"]) > 0),
             mechanism=dict(jitter_reduced_40=bool(np.mean(ratio) <= 0.6)))
    p["verdict"] = _verdict(p)
    out["PSD"] = p

    stacked = deltas(new["FL"], new["PFL"])
    out["PSD on top of FDR+LQE"] = dict(pairs=["PFL-FL s2", "PFL-FL s3"], delta=dict(ultra=stacked), mean=mean(stacked))
    alone = deltas(new["B"], new["P"])
    out["interaction"] = {k: float(np.mean(stacked[k]) - np.mean(alone[k])) for k in stacked}
    use_f = f["accuracy"] and f["coco_agrees"]
    use_p = p["accuracy"] and p["coco_agrees"] and (not use_f or np.mean(stacked["ap"]) > 0)
    out["keep"] = {(0, 0): "B", (0, 1): "P", (1, 0): "FL", (1, 1): "PFL"}[int(use_f), int(use_p)]
    return out


NO_LOSS = dict(ap=-0.3, ap75=-0.8, ap50=-0.3)  # TDN saves compute: the mean over the four pairs may not fall below this
LARGE = -1.0  # AP50:95 of targets >= 64 px, the known risk (they are more frequent in test)


def judge_tdn(control, candidate, pairs):
    """Registered non-inferiority rule (README, written before training) on same-seed, same-batch pairs.
    control / candidate: result dicts of the native neck and of TDN, in the order of `pairs`."""
    d = {m: deltas(control, candidate, m) for m in ("ultra", "coco")}
    big = [b["by_size"][">=64"] - a["by_size"][">=64"] for a, b in zip(control, candidate)]
    ap = np.array(d["ultra"]["ap"])
    out = dict(pairs=pairs, delta=d, mean={k: float(np.mean(v)) for k, v in d["ultra"].items()}, large=big,
               large_mean=float(np.mean(big)), ap_standard_error=float(ap.std(ddof=1) / np.sqrt(len(ap))))
    out["no_loss"] = bool(all(out["mean"][k] >= v for k, v in NO_LOSS.items()) and np.mean(d["coco"]["ap"]) >= NO_LOSS["ap"])
    out["verdict"] = "FAIL" if not out["no_loss"] else "PASS" if out["large_mean"] >= LARGE else "PASS EXCEPT LARGE TARGETS"
    return out


def _verdict(r):
    ok = r["accuracy"] and r["coco_agrees"]
    return "PASS" if ok and all(r["mechanism"].values()) else "ACCURACY ONLY (mechanism not shown)" if ok else "FAIL"


RULES = {  # registered thresholds on the two-seed means of candidate - control, AP in the repository protocol
    "main": dict(ap=0.5, ap75=0.8, ap50=-0.1),
    "lqe": dict(ap=0.2, ap75=None, ap50=None),
}


def judge(control, candidate, rule, psd=False, fdr=False):
    """control / candidate: per-seed result dicts in the same seed order. Returns the registered verdict."""
    d = {m: {k: [b[m][k] - a[m][k] for a, b in zip(control, candidate)] for k in ("ap50", "ap75", "ap")} for m in ("ultra", "coco")}
    out = dict(delta=d)
    if rule == "report":
        return dict(out, verdict="REPORT ONLY")
    mean, lim = {k: float(np.mean(v)) for k, v in d["ultra"].items()}, RULES[rule]
    out["accuracy"] = all(lim[k] is None or mean[k] >= lim[k] for k in lim) and min(d["ultra"]["ap"]) > 0
    out["coco_agrees"] = float(np.mean(d["coco"]["ap"])) > 0
    for r in [*control, *candidate]:
        if (psd and not r["jitter"]) or (fdr and "size_err" not in r["loc"]):
            raise ValueError("Too few detected targets for the mechanism metrics; no verdict")
    mech = {}
    if psd:
        ratio = [np.mean([b["jitter"][s][0] for s in (1, 2, 3)]) / np.mean([a["jitter"][s][0] for s in (1, 2, 3)])
                 for a, b in zip(control, candidate)]
        mech["jitter_reduced_40"] = bool(max(ratio) <= 0.6)
        out["jitter_ratio"] = [float(r) for r in ratio]
        out["stop_phase_direction"] = bool(max(ratio) <= 0.6 and mean["ap"] < 0.2)
    if fdr:
        mech["size_error_lower"] = all(b["loc"]["size_err"] < a["loc"]["size_err"] for a, b in zip(control, candidate))
        mech["width_ranks_errors"] = all(b["loc"]["spearman_width_iou_error"] >= 0.3 for b in candidate)
        if rule == "lqe":
            mech = {"gap75_lower": all(b["loc"]["gap75"] < a["loc"]["gap75"] for a, b in zip(control, candidate)),
                    "width_ranks_errors": mech["width_ranks_errors"]}
    out["mechanism"] = mech
    ok = out["accuracy"] and out["coco_agrees"]
    out["verdict"] = "PASS" if ok and all(mech.values()) else "ACCURACY ONLY (mechanism not shown)" if ok else "FAIL"
    return out
