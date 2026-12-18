"""DSF mechanism probes on val (frozen weights, no training, never test labels).

P-D1  share of GTs < 32 px whose best centre token is outranked by a far-background token in the dense encoder
      score map (all 8400 tokens), per size bin and for seen / new scenes. Same definitions as
      reports/sspc_g0_20261217/dense_enc_probe.py; hard negatives (HN) are the run's own final detections with
      score 0.05-0.4 and IoU < 0.1 with every GT. Works for native and DSF weights.
P-D4  (DSF weights only) foreground map p = sigmoid(m) on the 80x80 P3 grid:
        auroc_hn   pooled AUROC of the GT-centre cell against the cells under the run's own HN centres
                   (far from every GT);
        auroc_far  per-image AUROC of the GT-centre cell against all far cells, averaged.
      For U0 (aux) runs the branch is forced on for the probe only.
AP    AP50 / AP75 / AP50:95 of the final detections for all, seen and new scenes (rule 2: new-scene AP50:95).
P-D2  AP50 gain when every detection with IoU < 0.1 to all GTs is removed (TIDE bkg, as in tide_by_scene.py).
      These APs use SubStride_Suite.metrics on 640 stretched images: compare them between probe runs only.

python DSF_Suite/tools/probe.py runs/DSF/D3_U0_PRPS_seed0_e200/weights/best_e150.pt --seen DSF_Suite/data/val_nn_train.npy
`--seen` is the per-val-image nearest-train thumbnail distance
(seen = distance < 0.05); without it only the "all" rows are reported.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BINS = ((0, 1e9), (3, 8), (8, 16), (16, 32), (32, 1e9))


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("weights", type=Path)
    p.add_argument("--data", type=Path, default=ROOT / "dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--seen", type=Path, help="val_nn_train.npy (nearest-train distance per val image)")
    p.add_argument("--out", type=Path, help="JSON output (default: next to the weights)")
    p.add_argument("--device", default="0")
    p.add_argument("--limit", type=int, default=0, help="First N val images (smoke checks only)")
    p.add_argument("--batch", type=int, default=16)
    return p.parse_args()


def iou_xywh(a, b):
    a1, a2 = a[:, None, :2] - a[:, None, 2:] / 2, a[:, None, :2] + a[:, None, 2:] / 2
    b1, b2 = b[None, :, :2] - b[None, :, 2:] / 2, b[None, :, :2] + b[None, :, 2:] / 2
    inter = np.clip(np.minimum(a2, b2) - np.maximum(a1, b1), 0, None).prod(-1)
    return inter / (a[:, None, 2:].prod(-1) + b[None, :, 2:].prod(-1) - inter + 1e-12)


def auroc(pos, neg):
    """Mann-Whitney AUROC with ties counted half."""
    pos, neg = np.asarray(pos, np.float64), np.asarray(neg, np.float64)
    if not len(pos) or not len(neg):
        return None
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):  # average ranks over ties
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def read_labels(label_dir, img):
    f = label_dir / f"{img.stem}.txt"
    if not f.exists():
        return np.zeros((0, 4))
    rows = [list(map(float, s.split()))[1:5] for s in f.read_text().splitlines() if s.strip()]
    return np.array(rows, np.float64).reshape(-1, 4)


def main():
    a = arguments()
    from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config

    bind_gpu(a.device)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import cv2
    import torch

    from SubStride_Suite.tools.diagnose import load_split
    from SubStride_Suite import metrics
    from DSF_Suite import core

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    data = dataset_config(a.data.stem, a.data, required=("val",))
    ims, label_dir = load_split(data["val"], a.limit)
    ck = torch.load(a.weights, map_location="cpu", weights_only=False)
    model = (ck.get("ema") or ck["model"]).float().eval().cuda()
    head, site = model.model[-1], model.model[core.SITE]
    is_dsf = isinstance(site, core.DSFRepC3)
    grab = {}
    head.enc_score_head.register_forward_hook(lambda m, i, o: grab.__setitem__("s", o.detach()))
    if is_dsf:
        site.dsf_force = True  # U0 skips the branch at inference; force it for the probe only
        site.dsf_head.register_forward_hook(lambda m, i, o: grab.__setitem__("m", o.detach()))
    seen = None
    if a.seen is not None:
        seen = np.load(a.seen) < 0.05
        if len(seen) < len(ims):
            raise ValueError(f"--seen has {len(seen)} entries for {len(ims)} images")

    cen, stride = [], []
    for s in (8, 16, 32):
        n = 640 // s
        yy, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        cen.append(np.stack([(xx.ravel() + 0.5) / n, (yy.ravel() + 0.5) / n], 1))
        stride.append(np.full(n * n, s))
    cen, stride = np.concatenate(cen), np.concatenate(stride)
    p3 = slice(0, 6400)
    rows, hn_pos, hn_neg, recs = [], {}, {}, []
    with torch.no_grad():
        for s0 in range(0, len(ims), a.batch):
            xs = [torch.from_numpy(np.ascontiguousarray(cv2.resize(cv2.imread(str(p))[:, :, ::-1], (640, 640)))).permute(2, 0, 1)
                  for p in ims[s0:s0 + a.batch]]
            y = model(torch.stack(xs).cuda().float() / 255)[0].float().cpu().numpy()  # bs, 300, 4 + nc
            S = grab["s"][..., 0].float().sigmoid().cpu().numpy()
            M = grab["m"][:, 0].float().sigmoid().flatten(1).cpu().numpy() if is_dsf else None  # bs, 6400
            for b in range(len(xs)):
                i = s0 + b
                g = read_labels(label_dir, ims[i])
                sc, boxes, scores = S[b], y[b, :, :4].astype(np.float64), y[b, :, 4:].max(-1)
                recs.append(dict(gt=g, box=boxes, score=scores.astype(np.float64)))
                keep = (scores >= 0.05) & (scores <= 0.4)
                if len(g):
                    keep &= iou_xywh(g, boxes).max(0) < 0.1
                hn = boxes[keep][:, :2]
                far = np.ones(len(sc), bool)
                for gt in g:
                    far &= ~((np.abs(cen[:, 0] - gt[0]) < 1.5 * gt[2] + 0.5 * stride / 640)
                             & (np.abs(cen[:, 1] - gt[1]) < 1.5 * gt[3] + 0.5 * stride / 640))
                group = "seen" if seen is not None and seen[i] else "new" if seen is not None else None
                if M is not None and len(hn):  # P-D4 negatives: P3 cells under HN centres, far from every GT
                    cells = (np.clip((hn[:, 1] * 80).astype(int), 0, 79) * 80 + np.clip((hn[:, 0] * 80).astype(int), 0, 79))
                    cells = cells[far[p3][cells]]
                    for key in ("all", group):
                        if key:
                            hn_neg.setdefault(key, []).extend(M[b][cells].tolist())
                for gt in g:
                    inside = (np.abs(cen[:, 0] - gt[0]) <= 0.5 * stride / 640) & (np.abs(cen[:, 1] - gt[1]) <= 0.5 * stride / 640)
                    best = sc[inside].max()
                    out_far = far & (sc > best)
                    near_hn = 0.0 if out_far.any() else None  # as in dense_enc_probe.py: no HN in the image counts 0
                    if out_far.any() and len(hn):
                        dd = np.abs(cen[out_far][:, None, :] - hn[None]).max(-1) * 640
                        near_hn = float((dd.min(1) <= stride[out_far]).mean())
                    row = dict(size=float(np.sqrt(gt[2] * gt[3]) * 640), group=group, best=float(best),
                               rank=int((sc > best).sum()), far_above=int(out_far.sum()), near_hn=near_hn)
                    if M is not None:
                        c = min(int(gt[1] * 80), 79) * 80 + min(int(gt[0] * 80), 79)
                        row["fg"] = float(M[b][c])
                        row["auroc_far"] = auroc([M[b][c]], M[b][far[p3]])
                        for key in ("all", group):
                            if key:
                                hn_pos.setdefault((key, row["size"] < 32), []).append(M[b][c])
                    rows.append(row)
            if s0 % (50 * a.batch) == 0:
                print(f"{s0}/{len(ims)}", flush=True)

    rep = dict(weights=str(a.weights), dsf=bool(is_dsf), images=len(ims), subsets={})
    groups = [("all", lambda r: True)]
    if seen is not None:
        groups += [("seen", lambda r: r["group"] == "seen"), ("new", lambda r: r["group"] == "new")]
    for name, pick in groups:
        for lo, hi in BINS:
            sub = [r for r in rows if pick(r) and lo <= r["size"] < hi]
            if not sub:
                continue
            fa = np.array([r["far_above"] for r in sub])
            nh = [r["near_hn"] for r in sub if r["near_hn"] is not None]
            entry = dict(n=len(sub), gt_rank0=float(np.mean([r["rank"] == 0 for r in sub])),
                         gt_score_median=float(np.median([r["best"] for r in sub])),
                         far_above_any=float((fa > 0).mean()), far_above_mean=float(fa.mean()),
                         far_above_near_final_hn=float(np.mean(nh)) if nh else None)
            if is_dsf:
                af = [r["auroc_far"] for r in sub if r["auroc_far"] is not None]
                entry.update(fg_median=float(np.median([r["fg"] for r in sub])), auroc_far=float(np.mean(af)) if af else None)
            rep["subsets"][f"{name} {lo}-{hi:g}px"] = entry
    if is_dsf:
        rep["p_d4_auroc_hn"] = {f"{k} {'<32' if small else '>=32'}px": auroc(v, hn_neg.get(k, []))
                                for (k, small), v in sorted(hn_pos.items())}
        rep["p_d4_hn_cells"] = {k: len(v) for k, v in hn_neg.items()}
    rep["ap"] = {}
    for name, mask in ([("all", np.ones(len(recs), bool))]
                       + ([("seen", seen[:len(recs)]), ("new", ~seen[:len(recs)])] if seen is not None else [])):
        sub = [r for r, m in zip(recs, mask) if m]
        if not sub:
            continue
        nobkg = []
        for r in sub:
            k = metrics.iou(r["gt"], r["box"]).max(0) >= 0.1 if len(r["gt"]) else np.zeros(len(r["box"]), bool)
            nobkg.append(dict(gt=r["gt"], box=r["box"][k], score=r["score"][k]))
        e, f = metrics.evaluate(sub), metrics.evaluate(nobkg)
        rep["ap"][name] = dict(images=len(sub), ap50=float(e[0]), ap75=float(e[5]), ap5095=float(e.mean()),
                               bkg_dap50=float(100 * (f[0] - e[0])), bkg_dap5095=float(100 * (f.mean() - e.mean())))
    small = [r for r in rows if r["size"] < 32]
    rep["p_d1_far_above_any_lt32"] = float(np.mean([r["far_above"] > 0 for r in small])) if small else None
    out = a.out or a.weights.with_name(a.weights.stem + "_dsf_probe.json")
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"{'subset':<20}{'n':>6}{'rank0':>8}{'med score':>10}{'far>GT any':>11}{'far>GT mean':>12}{'near HN':>9}"
          + (f"{'fg med':>8}{'AUC far':>9}" if is_dsf else ""))
    for k, v in rep["subsets"].items():
        nh = v["far_above_near_final_hn"]
        line = (f"{k:<20}{v['n']:>6}{v['gt_rank0']:>8.3f}{v['gt_score_median']:>10.3f}{v['far_above_any']:>11.3f}"
                f"{v['far_above_mean']:>12.2f}{(nh if nh is not None else float('nan')):>9.3f}")
        if is_dsf:
            line += f"{v['fg_median']:>8.3f}{(v['auroc_far'] if v['auroc_far'] is not None else float('nan')):>9.3f}"
        print(line)
    for k, v in rep["ap"].items():
        print(f"AP {k:<5} images {v['images']:>5}  AP50 {v['ap50']:.4f}  AP75 {v['ap75']:.4f}  AP50:95 {v['ap5095']:.4f}  "
              f"P-D2 bkg dAP50 {v['bkg_dap50']:+.2f}")
    print(f"P-D1 far>GT any (<32 px): {rep['p_d1_far_above_any_lt32']}")
    if is_dsf:
        print(f"P-D4 AUROC GT cell vs own hard-negative cells: {rep['p_d4_auroc_hn']}  cells={rep['p_d4_hn_cells']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
