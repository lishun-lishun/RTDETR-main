"""Val evaluation of W0-W3 with and without the evaluation-side filter, and the registered decision.

  native   evaluation preprocessing as is (resize to 640)
  filter   the same plus the fixed separable filter [1, 10, 1] / 12 (reports/psdn_g0_20261218). Diagnosis and bar of
           the rule only: the filter is never adopted (amended 2026-12-18, before any result)
bias = median log(pred/GT) per side of the top detection with IoU >= 0.5, for predicted sizes of 3-8 and 8-16 px.
Only the val split is read. Missing runs are skipped; the decision needs all four.
usage: evaluate.py [--project runs/OneWarp] [--weights best_e150] [--device 0] [--out val.json]
       evaluate.py --file some.pt            evaluate one checkpoint
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from OneWarp_Suite.specs import EXPERIMENTS, PAIRS, run_name  # noqa: E402
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config  # noqa: E402

TAPS = np.array([1, 10, 1]) / 12


def bias(recs, metrics):
    rows = []
    for r in recs:
        for g in r["gt"]:
            c = np.nonzero(metrics.iou(g[None], r["box"])[0] >= 0.5)[0]
            if len(c):
                b = r["box"][c[np.argmax(r["score"][c])]]
                rows.append((np.sqrt(b[2] * b[3]) * 640, 0.5 * np.log(b[2:] / g[2:]).sum()))
    p = np.array(rows).reshape(-1, 2)
    out = {}
    for lo, hi in ((3, 8), (8, 16)):
        v = p[(p[:, 0] >= lo) & (p[:, 0] < hi), 1]
        out[f"{lo}-{hi}"] = float(np.median(v)) if len(v) else None
    return out


def evaluate(weights, data, batch):
    import cv2
    import torch

    from SubStride_Suite import metrics
    from SubStride_Suite.tools.diagnose import load_split

    ck = torch.load(weights, map_location="cpu", weights_only=False)
    model = (ck.get("ema") or ck["model"]).float().eval().cuda()
    ims, labels = load_split(data["val"], 0)
    recs = dict(native=[], filter=[])
    with torch.no_grad():
        for s in range(0, len(ims), batch):
            im = [cv2.resize(cv2.imread(str(p)), (640, 640)) for p in ims[s:s + batch]]
            gts = []
            for p in ims[s:s + batch]:
                lp = labels / (p.stem + ".txt")
                gts.append(np.loadtxt(lp, ndmin=2)[:, 1:5] if lp.is_file() and lp.stat().st_size else np.zeros((0, 4)))
            for k, xs in (("native", im), ("filter", [cv2.sepFilter2D(i, -1, TAPS, TAPS) for i in im])):
                x = torch.stack([torch.from_numpy(np.ascontiguousarray(i[:, :, ::-1])).permute(2, 0, 1) for i in xs])
                y = model(x.cuda().float() / 255)[0].float().cpu().numpy().astype(np.float64)
                recs[k] += [dict(gt=g, box=z[:, :4], score=z[:, 4]) for g, z in zip(gts, y)]
    out = {}
    for k, r in recs.items():
        e = metrics.evaluate(r)
        out[k] = dict(ap5095=100 * float(e.mean()), ap75=100 * float(e[5]), ap50=100 * float(e[0]), bias=bias(r, metrics),
                      bins={t["bin"]: 100 * float(t["ap5095"]) for t in metrics.scale_table(r)})
    return out


def decide(res):
    """Registered rule: adopt training alignment if its 2-seed mean beats the same-seed baseline + filter,
    otherwise fall back to native training with native evaluation."""
    key = lambda w, m: res[w][m]["ap5095"]
    out = dict(vs_filtered=[key(b, "native") - key(a, "filter") for a, b in PAIRS],
               vs_native=[key(b, "native") - key(a, "native") for a, b in PAIRS],
               filter_gain_baseline=[key(a, "filter") - key(a, "native") for a, _ in PAIRS],
               filter_gain_aligned=[key(b, "filter") - key(b, "native") for _, b in PAIRS])
    out["adopt"] = "B: training alignment" if np.mean(out["vs_filtered"]) > 0 else "A: native training and native evaluation"
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", type=Path, default=ROOT / "runs/OneWarp")
    p.add_argument("--data", type=Path, default=ROOT / "dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--weights", default="best_e150")
    p.add_argument("--file", type=Path)
    p.add_argument("--device", default="0")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    bind_gpu(a.device)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import torch

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    data = dataset_config(a.data.stem, a.data, required=("val",))
    jobs = {a.file.stem: a.file} if a.file else {n: a.project / run_name(n) / "weights" / f"{a.weights}.pt" for n in EXPERIMENTS}
    res = {}
    print(f"{'run':<24}{'input':<8}{'AP50:95':>8}{'AP75':>8}{'AP50':>8}{'bias 3-8':>10}{'8-16':>8}")
    for name, w in jobs.items():
        if not w.is_file():
            print(f"{name:<24}missing {w}")
            continue
        res[name] = evaluate(w, data, a.batch)
        for k, r in res[name].items():
            b = ["-" if v is None else f"{v:+.3f}" for v in r["bias"].values()]
            print(f"{name:<24}{k:<8}{r['ap5095']:>8.2f}{r['ap75']:>8.2f}{r['ap50']:>8.2f}{b[0]:>10}{b[1]:>8}", flush=True)
    if all(n in res for n in EXPERIMENTS):
        d = decide(res)
        for k, v in d.items():
            print(f"{k:<22}" + (v if isinstance(v, str) else f"{v[0]:+.2f} {v[1]:+.2f}  mean {np.mean(v):+.2f}"))
        res["decision"] = d
    elif not a.file:
        print("Decision needs all four runs.")
    if a.out:
        a.out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
