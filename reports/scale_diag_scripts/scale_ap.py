"""Per-scale AP and oracle headroom for an RT-DETR checkpoint on DUT val (stretched 640 like the validator)."""
import sys, json
from pathlib import Path
import numpy as np, torch, cv2

W = sys.argv[1]; SPLIT = sys.argv[2] if len(sys.argv) > 2 else "val"; CACHE = Path(sys.argv[3])
ROOT = Path(r"E:/code/RT-DETR/DUT-Anti-UAV/DUT-Anti-UAV")
TH = np.linspace(0.5, 0.95, 10)


def infer():
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    ck = torch.load(W, map_location="cpu", weights_only=False)
    m = (ck.get("ema") or ck["model"]).float().eval().cuda()
    ims = sorted((ROOT / "images" / SPLIT).iterdir())
    out = []
    for s in range(0, len(ims), 16):
        batch, meta = [], []
        for p in ims[s:s + 16]:
            im = cv2.imread(str(p))[:, :, ::-1]; H, Wd = im.shape[:2]
            batch.append(torch.from_numpy(np.ascontiguousarray(cv2.resize(im, (640, 640)))).permute(2, 0, 1).float() / 255)
            lp = ROOT / "labels" / SPLIT / (p.stem + ".txt")
            g = np.loadtxt(lp, ndmin=2)[:, 1:5] if lp.stat().st_size else np.zeros((0, 4))
            meta.append((p.name, Wd, H, g))
        with torch.no_grad():
            y = m(torch.stack(batch).cuda())[0]  # bs,300,4+nc  xywh normalized
        for (n, Wd, H, g), yi in zip(meta, y.cpu().numpy()):
            out.append(dict(name=n, W=Wd, H=H, gt=g, box=yi[:, :4], score=yi[:, 4:].max(-1)))
    return out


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


def size(g):
    return np.sqrt(g[:, 2] * g[:, 3]) * 640


if CACHE.is_file():
    recs = np.load(CACHE, allow_pickle=True)["recs"].tolist()
else:
    recs = infer(); np.savez(CACHE, recs=np.array(recs, dtype=object))

full = evaluate(recs)
print(f"overall AP50 {full[0]:.4f} AP75 {full[5]:.4f} AP50:95 {full.mean():.4f}  (n_img {len(recs)}, n_gt {sum(len(r['gt']) for r in recs)})")
BINS = [(0, 8), (8, 16), (16, 32), (32, 64), (64, 1e9)]
print("\n| sqrt(area)@640 | n GT | share | AP50 | AP75 | AP50:95 |")
for lo, hi in BINS:
    gin = lambda r, g, lo=lo, hi=hi: (size(g) >= lo) & (size(g) < hi)
    din = lambda r, b, lo=lo, hi=hi: (size(b) >= lo) & (size(b) < hi)
    n = sum(int(gin(r, r["gt"]).sum()) for r in recs if len(r["gt"]))
    a = evaluate(recs, gin, din)
    print(f"| [{lo},{hi if hi < 1e9 else 'inf'}) | {n} | {100 * n / sum(len(r['gt']) for r in recs):.1f}% | {a[0]:.4f} | {a[5]:.4f} | {a.mean():.4f} |")
print("\n| source res | n GT | AP50 | AP50:95 |")
for name, f in [("1920x1080", lambda r: r["W"] == 1920), ("1280x720", lambda r: r["W"] == 1280), ("other", lambda r: r["W"] not in (1920, 1280))]:
    sub = [r for r in recs if f(r)]
    a = evaluate(sub); print(f"| {name} | {sum(len(r['gt']) for r in sub)} | {a[0]:.4f} | {a.mean():.4f} |")

# ---- oracles on the overall metric
def with_oracle(kind, lo, hi):
    out = []
    for r in recs:
        g, b, s = r["gt"], r["box"].copy(), r["score"].copy()
        if len(g):
            sel = (size(g) >= lo) & (size(g) < hi)
            I = iou(g, b)
            if kind == "loc":  # snap every det with IoU>=0.5 to its best GT in the bin onto that GT
                for k in np.nonzero(sel)[0]:
                    d = I[k] >= 0.5; b[d] = g[k]
            elif kind == "perfect":  # bin GTs detected perfectly at score 1; nearby duplicates removed
                drop = (I[sel] >= 0.1).any(0) if sel.any() else np.zeros(len(b), bool)
                b, s = b[~drop], s[~drop]
                b = np.concatenate([b, g[sel]]); s = np.concatenate([s, np.ones(sel.sum())])
            elif kind == "rank":  # bin GTs: best-IoU det gets score 1 (fixes ranking / missed-by-score, not boxes)
                for k in np.nonzero(sel)[0]:
                    j = I[k].argmax()
                    if I[k, j] >= 0.5: s[j] = 1.0
        out.append(dict(r, box=b, score=s))
    return out

print("\nOracle gains on overall metric (pts): fixing only the GTs of one size bin")
print("| bin | share | loc-only ΔAP50 | loc-only ΔAP50:95 | rank-only ΔAP50 | rank-only ΔAP50:95 | perfect ΔAP50 | perfect ΔAP50:95 |")
for lo, hi in BINS:
    n = sum(int(((size(r['gt']) >= lo) & (size(r['gt']) < hi)).sum()) for r in recs if len(r['gt']))
    row = []
    for kind in ("loc", "rank", "perfect"):
        global_recs = recs
        a = evaluate(with_oracle(kind, lo, hi)); row += [100 * (a[0] - full[0]), 100 * (a.mean() - full.mean())]
    print(f"| [{lo},{hi if hi < 1e9 else 'inf'}) | {100 * n / sum(len(r['gt']) for r in recs):.1f}% | " + " | ".join(f"{x:+.2f}" for x in row) + " |")
# background FP oracle: remove dets with IoU<0.1 to every GT
fp = []
for r in recs:
    g, b, s = r["gt"], r["box"], r["score"]
    keep = (iou(g, b).max(0) >= 0.1) if len(g) else np.zeros(len(b), bool)
    fp.append(dict(r, box=b[keep], score=s[keep]))
a = evaluate(fp)
print(f"\nremove all far-background dets (IoU<0.1 to every GT): ΔAP50 {100 * (a[0] - full[0]):+.2f}  ΔAP50:95 {100 * (a.mean() - full.mean()):+.2f}")
# per-bin mean IoU of best det and AP at each threshold
print("\n| bin | AP@0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 0.95 | median best IoU |")
for lo, hi in BINS:
    gin = lambda r, g, lo=lo, hi=hi: (size(g) >= lo) & (size(g) < hi)
    din = lambda r, b, lo=lo, hi=hi: (size(b) >= lo) & (size(b) < hi)
    a = evaluate(recs, gin, din)
    bi = [iou(r['gt'][gin(r, r['gt'])], r['box']).max(1) for r in recs if len(r['gt']) and gin(r, r['gt']).any()]
    bi = np.concatenate(bi)
    print(f"| [{lo},{hi if hi < 1e9 else 'inf'}) | " + " | ".join(f"{a[t]:.3f}" for t in (0, 2, 4, 6, 8, 9)) + f" | {np.median(bi):.3f} |")
