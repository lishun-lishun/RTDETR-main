"""Train/eval resampling mismatch. Training images always pass one extra bilinear warp (RandomPerspective); eval ones do not.

Variants of the same 640 image at unchanged scale (frozen weights):
  native    eval preprocessing as is
  int       warpAffine by an integer shift (3, 2): control, moves the image without interpolating
  frac      warpAffine by a random sub-pixel shift per image, seeded; predictions are shifted back
  taps      separable [1/12, 10/12, 1/12]: zero shift, variance 1/6 = E[f(1-f)] of bilinear interpolation at a
            uniform sub-pixel phase f. Fixed by theory, not tuned.
Reports AP and the median log(pred/GT) per predicted size; --cal also applies the train-fitted size calibration
(fitted on train under the same variant) to see how much systematic size bias is left.
usage: resample_shift.py <weights> <out.json> [--cal]
"""
import json
import os
import sys
sys.path.insert(0, ".")
import numpy as np
from pathlib import Path
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config
bind_gpu("0"); os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import cv2
import torch
from SubStride_Suite import metrics
from SubStride_Suite.tools.diagnose import load_split
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False

weights, out, cal = sys.argv[1], sys.argv[2], "--cal" in sys.argv
data = dataset_config("DUT-Anti-UAV", Path("dataset/DUT-Anti-UAV.yaml"), required=("train", "val"))
ck = torch.load(weights, map_location="cpu", weights_only=False)
model = (ck.get("ema") or ck["model"]).float().eval().cuda()
TAPS = np.array([1, 10, 1]) / 12
VARIANTS = ("native", "int", "frac", "taps")


def warp(im, dx, dy):
    return cv2.warpAffine(im, np.array([[1, 0, dx], [0, 1, dy]], float), dsize=(640, 640), borderValue=(114, 114, 114))


def collect(split):
    ims, labels = load_split(data[split], 0)
    rng = np.random.default_rng(0)
    R = {v: [] for v in VARIANTS}
    with torch.no_grad():
        for s in range(0, len(ims), 4):
            xs, sh, gts = [], [], []
            for p in ims[s:s + 4]:
                im = cv2.resize(cv2.imread(str(p)), (640, 640))
                f = rng.uniform(0, 1, 2)
                for v, d in (("native", (0, 0)), ("int", (3, 2)), ("frac", f), ("taps", (0, 0))):
                    w = im if v == "native" else cv2.sepFilter2D(im, -1, TAPS, TAPS) if v == "taps" else warp(im, *d)
                    xs.append(torch.from_numpy(np.ascontiguousarray(w[:, :, ::-1])).permute(2, 0, 1)); sh.append(d)
                gts.append(np.loadtxt(labels / (p.stem + ".txt"), ndmin=2)[:, 1:5])
            y = model(torch.stack(xs).cuda().float() / 255)[0].float().cpu().numpy().astype(np.float64)
            for k in range(len(xs)):
                b = y[k, :, :4].copy()
                b[:, :2] -= np.array(sh[k]) / 640
                R[VARIANTS[k % 4]].append(dict(gt=gts[k // 4], box=b, score=y[k, :, 4]))
    return R


def bias(recs):
    o = {}
    P = []
    for r in recs:
        for g in r["gt"]:
            c = np.nonzero(metrics.iou(g[None], r["box"])[0] >= 0.5)[0]
            if len(c):
                b = r["box"][c[np.argmax(r["score"][c])]]
                P.append((np.sqrt(b[2] * b[3]) * 640, 0.5 * np.log(b[2:] / g[2:]).sum()))
    P = np.array(P)
    for lo, hi in ((3, 8), (8, 12), (12, 16), (16, 32), (32, 1e9)):
        m = (P[:, 0] >= lo) & (P[:, 0] < hi)
        o[f"{lo}-{hi:g}"] = float(np.median(P[m, 1]))
    return o


val = collect("val")
train = collect("train") if cal else None
rep, base = {}, None
for v in VARIANTS:
    e = metrics.evaluate(val[v]); base = e if base is None else base
    rep[v] = dict(ap5095=100 * e.mean(), ap75=100 * e[5], ap50=100 * e[0], bias=bias(val[v]),
                  bins={r["bin"]: 100 * r["ap5095"] for r in metrics.scale_table(val[v])})
    line = f"val {v:<7} AP50:95 {100 * e.mean():.2f} ({100 * (e.mean() - base.mean()):+.2f})  AP75 {100 * e[5]:.2f} ({100 * (e[5] - base[5]):+.2f})  AP50 {100 * e[0]:.2f} ({100 * (e[0] - base[0]):+.2f})"
    if cal:
        c = metrics.evaluate(metrics.apply_calibration(val[v], metrics.fit_calibration(train[v])))
        rep[v].update(cal_ap5095=100 * c.mean(), cal_ap75=100 * c[5])
        line += f"  | + train-fitted size calibration {100 * c.mean():.2f} ({100 * (c.mean() - e.mean()):+.2f} on top)"
    print(line)
    print("     bins " + "  ".join(f"{k} {x - rep['native']['bins'][k]:+.2f}" for k, x in rep[v]["bins"].items()) + "  | bias " + " ".join(f"{k}:{x:+.3f}" for k, x in rep[v]["bias"].items()))
    if cal:
        print("     train bias " + " ".join(f"{k}:{x:+.3f}" for k, x in bias(train[v]).items()))
Path(out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
