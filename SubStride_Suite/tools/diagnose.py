"""Mechanism diagnostics of an S0-S7 (or any native R18) checkpoint on one split, stretched 640 input, FP32.

For every GT matched on the final output (validator rule, IoU >= 0.5) it follows the matched query through
the encoder proposal and the three decoder layers and reports, per GT-size bin:
  - area ratio (pred/GT), centre error (in box units) and IoU after every stage: does refinement keep
    improving tiny boxes after layer 0?
  - where the last layer samples: median point spread around the box centre in strides of each level
    (native P3/P4/P5 and, when present, the stride-4 fine level), and the attention mass per level
  - actual point coverage per level (SubStride_Suite/coverage.py): radius, extent, nearest-neighbour gap,
    distinct and effective grid cells, and the learnable offset magnitude with the footprint divided out.
    The C-floor bounds only the footprint scale; these show whether training shrank the offsets instead.
    Images without GT are kept (their detections are false positives in the AP and oracle numbers).
  - fine-level gate and the norm of the fine output relative to the native cross-attention output
  - Spearman correlation between score and IoU, and size-only / centre-only oracles on the matched boxes
  python SubStride_Suite/tools/diagnose.py --weights <run>/weights/best_e150.pt --split val --out <run>/_diag_val.json
Use val for model analysis; test only once the model choice is fixed.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

BINS = ((0, 8), (8, 16), (16, 32), (32, 64), (64, float("inf")))


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--data", type=Path, default=ROOT / "dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--split", choices=("val", "test", "train"), default="val")
    p.add_argument("--device", default="0")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="Use only the first N images (0 = all)")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


def bin_name(lo, hi):
    return f"[{lo},{hi if hi < float('inf') else 'inf'})"


def load_split(images_dir, limit):
    ims = sorted(p for p in Path(images_dir).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
    if limit:
        ims = ims[:limit]
    labels = Path(str(images_dir).replace("/images", "/labels").replace("\\images", "\\labels"))
    return ims, labels


def main():
    a = arguments()
    from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config

    bind_gpu(a.device)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import cv2
    import torch

    from SubStride_Suite import coverage, metrics
    from SubStride_Suite.core import trace_mode

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = dataset_config(a.data.stem, a.data, required=(a.split,))
    ck = torch.load(a.weights, map_location="cpu", weights_only=False)
    model = (ck.get("ema") or ck["model"]).float().eval().cuda()
    head = trace_mode(model, 640)
    cfg, n_native = head.ssg_cfg, head.decoder.layers[-1].cross_attn.n_points
    ims, labels = load_split(data[a.split], a.limit)
    recs, per_gt = [], []
    with torch.no_grad():
        for s in range(0, len(ims), a.batch):
            xs, gts = [], []
            for p in ims[s:s + a.batch]:
                im = cv2.imread(str(p))[:, :, ::-1]
                xs.append(torch.from_numpy(np.ascontiguousarray(cv2.resize(im, (640, 640)))).permute(2, 0, 1))
                lp = labels / (p.stem + ".txt")
                gts.append(np.loadtxt(lp, ndmin=2)[:, 1:5] if lp.is_file() and lp.stat().st_size else np.zeros((0, 4)))
            x = torch.stack(xs).cuda().float() / 255
            head.ssg_trace = []
            y = model(x)[0]
            tr = head.ssg_trace
            head.ssg_trace = None
            boxes = [t["box"].cpu().numpy() for t in tr if isinstance(t["layer"], int)]  # encoder, L0, L1, L2
            if not np.allclose(boxes[-1], y[..., :4].cpu().numpy(), atol=1e-5):
                raise RuntimeError("Trace differs from the model output")
            samp = [t for t in tr if t["layer"] == "sampling"][0]
            fine = [t for t in tr if t["layer"] == "fine"]
            fine = fine[0] if fine else None
            shapes = [(int(h), int(w)) for h, w in [(640 // st, 640 // st) for st in (8, 16, 32)]]
            loc, aw = samp["loc"].cpu().numpy(), samp["aw"].cpu().numpy()  # bs,nq,nh,nl,np,2 / bs,nq,nh,nl,np
            yb, ys = y[..., :4].cpu().numpy(), y[..., 4:].max(-1).values.cpu().numpy()
            for i, g in enumerate(gts):
                recs.append(dict(gt=g, box=yb[i], score=ys[i]))
                if not len(g):
                    continue
                I = metrics.iou(g, yb[i])
                order = np.argsort(-ys[i], kind="stable")
                for k in range(len(g)):
                    cand = order[I[k, order] >= 0.5]
                    if not len(cand):
                        continue
                    q = int(cand[0])
                    gk = g[k]
                    traj = []
                    for b in boxes:
                        bq = b[i, q]
                        traj.append((float(bq[2] * bq[3] / (gk[2] * gk[3])),
                                     float(np.hypot((bq[0] - gk[0]) / gk[2], (bq[1] - gk[1]) / gk[3])),
                                     float(metrics.iou(gk[None], bq[None])[0, 0])))
                    centre = boxes[-2][i, q, :2]  # reference of the last layer = the box it samples around
                    ref_wh = boxes[-2][i, q, 2:]
                    off = np.abs(loc[i, q] - centre[None, None, None]) * 640  # nh, nl, np, 2 in px
                    spread = [float(np.median(off[:, lv] / (640 / shapes[lv][1]))) for lv in range(3)]
                    mass = (aw[i, q].sum((0, 2)) / aw.shape[2]).tolist()
                    cov = [coverage.point_coverage(
                        loc[i, q][:, lv].reshape(-1, 2), centre, aw[i, q][:, lv].reshape(-1), shapes[lv],
                        coverage.floored_scale(ref_wh, shapes[lv], cfg["floor"], cfg["kappa"]), n_native)
                        for lv in range(3)]
                    r = dict(gsz=float(np.sqrt(gk[2] * gk[3]) * 640), img=len(recs) - 1, q=q, traj=traj,
                             spread=spread, mass=mass, cov=cov, score=float(ys[i, q]), gt=gk.tolist())
                    if fine is not None:
                        fl = fine["loc"][i, q].cpu().numpy()  # nh, np, 2
                        fh, fw = fine["shape"]
                        r["fine_spread"] = float(np.median(np.abs(fl - centre[None, None]) * 640 / (640 / fw)))
                        r["gate"] = float(fine["gate"][i, q].mean())
                        r["fine_ratio"] = float(fine["ratio"][i, q])
                        r["fine_cov"] = coverage.point_coverage(
                            fl.reshape(-1, 2), centre, fine["aw"][i, q].cpu().numpy().reshape(-1), (fh, fw),
                            coverage.floored_scale(ref_wh, (fh, fw), cfg["floor"], cfg["kappa"]), cfg["fine_points"])
                    per_gt.append(r)
            if s % (a.batch * 50) == 0:
                print(f"{a.split} {s}/{len(ims)}", flush=True)

    out = dict(weights=str(a.weights), split=a.split, images=len(ims), ssg=head.ssg_cfg, bins={})
    for lo, hi in BINS:
        R = [r for r in per_gt if lo <= r["gsz"] < hi]
        if len(R) < 2:
            continue
        nL = len(R[0]["traj"])
        row = dict(n_matched=len(R),
                   area_ratio=[float(np.median([r["traj"][L][0] for r in R])) for L in range(nL)],
                   centre_err=[float(np.median([r["traj"][L][1] for r in R])) for L in range(nL)],
                   iou=[float(np.median([r["traj"][L][2] for r in R])) for L in range(nL)],
                   iou_mean=[float(np.mean([r["traj"][L][2] for r in R])) for L in range(nL)],
                   spread_in_stride=[float(np.median([r["spread"][lv] for r in R])) for lv in range(3)],
                   attn_mass=[float(np.mean([r["mass"][lv] for r in R])) for lv in range(3)],
                   score_iou_spearman=float(np.corrcoef(np.argsort(np.argsort([r["score"] for r in R])),
                                                        np.argsort(np.argsort([r["traj"][-1][2] for r in R])))[0, 1]))
        if "gate" in R[0]:
            row.update(fine_spread_in_stride=float(np.median([r["fine_spread"] for r in R])),
                       fine_gate=float(np.mean([r["gate"] for r in R])),
                       fine_ratio=float(np.median([r["fine_ratio"] for r in R])))
        levels = [("P3", [r["cov"][0] for r in R]), ("P4", [r["cov"][1] for r in R]), ("P5", [r["cov"][2] for r in R])]
        if "fine_cov" in R[0]:
            levels.append(("fine", [r["fine_cov"] for r in R]))
        row["coverage"] = {name: dict({k: float(np.median([c[k] for c in cs])) for k in coverage.KEYS},
                                      frac_eff_cells_below_2=float(np.mean([c["eff_cells"] < 2 for c in cs])))
                           for name, cs in levels}
        out["bins"][bin_name(lo, hi)] = row

    base = metrics.evaluate(recs)
    out["overall"] = dict(AP50=float(base[0]), AP75=float(base[5]), AP90=float(base[8]), AP50_95=float(base.mean()))
    by_img = {}
    for r in per_gt:
        by_img.setdefault(r["img"], []).append(r)
    out["oracle"] = {}
    for lo, hi in ((0, 16), (16, float("inf"))):
        for kind in ("centre", "size"):
            fixed = []
            for j, rr in enumerate(recs):
                b = rr["box"].copy()
                for r in by_img.get(j, []):
                    if lo <= r["gsz"] < hi:
                        g = np.array(r["gt"])
                        if kind == "centre":
                            b[r["q"], :2] = g[:2]
                        else:
                            b[r["q"], 2:] = g[2:]
                fixed.append(dict(gt=rr["gt"], box=b, score=rr["score"]))
            o = metrics.evaluate(fixed)
            out["oracle"][f"{kind}{bin_name(lo, hi)}"] = dict(dAP50_95=float(100 * (o.mean() - base.mean())),
                                                              dAP75=float(100 * (o[5] - base[5])))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
