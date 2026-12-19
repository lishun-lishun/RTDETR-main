"""Val evaluation of a PhaseFDR round: both AP rules on exactly 300 boxes, mechanism metrics and the registered verdict.

Only the val split is read; preprocessing is the native evaluation resize, in FP32, without any filter.
The shifted passes are a diagnosis of phase dependence. Their results never enter the reported AP.
usage: evaluate.py --round 1 --aug native                        round verdict on best_e150.pt
       evaluate.py --round 1 --aug native --weights best         200-epoch check (same direction expected)
       evaluate.py --round 2x2 --aug onewarp                     factorial verdict, uses round1_onewarp.json for PSD
       evaluate.py --round tdn_FL --aug onewarp                  no-loss verdict of the top-down neck (tdn_P, tdn_PFL, tdn_B)
       evaluate.py --file a.pt b.pt                              any checkpoints, e.g. W0-W3
       evaluate.py --file a.pt --no-mechanism                    AP only
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from PhaseFDR_Suite import stats  # noqa: E402
from PhaseFDR_Suite.specs import ARMS, FACTORIAL, FACTORIAL_ARMS, FACTORIAL_SEEDS, ROUNDS, SEEDS, TDN_ROUNDS, members, run_name  # noqa: E402
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config  # noqa: E402

SHIFTS = (1, 2, 3, 8)  # 8 is a multiple of the P3 stride: the floor, close to zero


def load_val(data):
    import cv2

    from SubStride_Suite.tools.diagnose import load_split

    ims, labels = load_split(data["val"], 0)
    gt = []
    for p in ims:
        lp = labels / (p.stem + ".txt")
        gt.append(np.loadtxt(lp, ndmin=2)[:, 1:5] if lp.is_file() and lp.stat().st_size else np.zeros((0, 4)))
    read = lambda p: cv2.resize(cv2.imread(str(p)), (640, 640))[:, :, ::-1]
    with ThreadPoolExecutor(4) as ex:
        return np.stack(list(ex.map(read, ims))), gt


def predict(model, images, batch, shift=0):
    import torch
    import torch.nn.functional as F

    dec = getattr(model.model[-1], "decoder", None)
    fdr = hasattr(dec, "fdr_heads")
    box, score, width = [], [], []
    if fdr:
        dec.fdr_keep = True
    with torch.no_grad():
        for s in range(0, len(images), batch):
            x = torch.from_numpy(images[s:s + batch]).cuda().permute(0, 3, 1, 2).float() / 255
            if shift:
                x = F.pad(x, (shift, 0, shift, 0), mode="replicate")[:, :, :x.shape[2], :x.shape[3]]
            y = model(x)[0].double()
            y[..., :2] -= shift / 640
            box.append(y[..., :4].cpu().numpy())
            score.append(y[..., 4:].amax(-1).cpu().numpy())
            if fdr and not shift:
                p, w = dec.fdr_state["logits"][-1].float().softmax(-1), dec.bins(x.device)
                m = (p * w).sum(-1)
                width.append((((p * w ** 2).sum(-1) - m ** 2).clamp_min(0).sqrt().mean(-1) / dec.fdr_scale).cpu().numpy())
    if fdr:
        dec.fdr_state = None
    box, score = np.concatenate(box), np.concatenate(score)
    stats.check_boxes(box, score)
    return box, score, np.concatenate(width) if width else None


def evaluate(weights, images, gt, batch, mechanism=True):
    import torch

    ck = torch.load(weights, map_location="cpu", weights_only=False)
    model = (ck.get("ema") or ck["model"]).float().eval().cuda()
    box, score, width = predict(model, images, batch)
    out = dict(weights=str(weights), boxes_per_image=box.shape[1], images=len(box), phase_cfg=getattr(model, "phase_cfg", None),
               ultra=stats.ultra(box, score, gt), coco=stats.coco(box, score, gt),
               by_size=stats.by_size(box, score, gt))
    if not mechanism:
        return out
    seen = np.load(ROOT / "DSF_Suite/data/val_nn_train.npy") < 0.05
    out["loc"] = stats.localization(box, score, gt, out["ultra"]["ap75"], width)
    if len(seen) == len(box):
        out["background"] = stats.background(box, score, gt, seen)
    shifted = {0: (box, score), **{s: predict(model, images, batch, s)[:2] for s in SHIFTS}}
    out["jitter"] = stats.jitter(shifted, gt, SHIFTS)
    avg = stats.phase_average(shifted)
    out["phase_gain"] = stats.coco(avg, score, gt)["ap"] - out["coco"]["ap"]
    return out


def show(name, r):
    a = " ".join(f"{m:<6}{r[m]['ap50']:6.2f} {r[m]['ap75']:6.2f} {r[m]['ap']:6.2f}" for m in ("ultra", "coco"))
    print(f"{name:<38}{r['boxes_per_image']} boxes  {a}", flush=True)
    print("    AP50:95 by size " + "  ".join(f"{k} px " + ("-" if v is None else f"{v:.2f}") for k, v in r["by_size"].items()))
    if "loc" in r:
        l, j = r["loc"], r["jitter"]
        print("    jitter <16 px, sd log w / log h / centre px: " + ("too few targets" if not j else "  ".join(
            f"{s}px {v[0]:.3f}/{v[1]:.3f}/{v[2]:.2f}" for s, v in j.items())) + f"   gain left by phase averaging {r['phase_gain']:+.2f}")
        s = "    size error <16 px: too few targets" if "size_err" not in l else (
            f"    size error <16 px {l['size_err']:.4f}   bias 3-8 px " + ("-" if l["size_bias_3_8"] is None else f"{l['size_bias_3_8']:+.3f}"))
        s += f"   Gap75 {l['gap75']:.2f}   Inv75 {l['inv75']}"
        if "spearman_width_iou_error" in l:
            s += f"   Spearman(width, 1-IoU) {l['spearman_width_iou_error']:.2f} (<16 px {l['spearman_small']:.2f})"
        if "background" in r:
            b = r["background"]
            s += f"   background boxes at best F1: seen {b['bg_seen']}, new {b['bg_new']}"
        print(s, flush=True)


def verdicts(round_, res, aug):
    out = {}
    for control, cand, rule in ROUNDS[round_]:
        pair = [[res.get(run_name(f"{arm}_s{s}", aug)) for s in SEEDS] for arm in (control, cand)]
        if any(r is None for p in pair for r in p):
            print(f"{cand} vs {control}: needs both seeds of both arms")
            continue
        c0, c1 = ARMS[control] or {}, ARMS[cand]
        psd = bool(c1.get("psd")) and not c0.get("psd")
        v = out[f"{cand} - {control}"] = stats.judge(*pair, rule, psd=psd, fdr=bool(c1.get("fdr")))
        print(f"\n{cand} - {control}   (seed 0, seed 1, mean)")
        for m, d in v["delta"].items():
            print(f"  {m:<6}" + "   ".join(f"{n} {x[0]:+.2f} {x[1]:+.2f} {np.mean(x):+.2f}" for n, x in zip(("AP50", "AP75", "AP50:95"), d.values())))
        print("  " + "  ".join(f"{k}={x}" for k, x in v.items() if k not in ("delta", "verdict")) + f"\n  => {v['verdict']}")
    return out


def factorial(res, aug, weights):
    """2x2 verdict. Round 1 was judged on best_e150.pt with one-warp training; nothing else may be pooled with it."""
    get = lambda arm: [res.get(run_name(f"{arm}_s{s}", aug)) for s in FACTORIAL_SEEDS]
    new = dict(zip(("B", "P", "FL", "PFL"), map(get, FACTORIAL_ARMS)))
    if any(r is None for v in new.values() for r in v):
        print("The 2x2 verdict needs all eight runs")
        return {}
    if aug != "onewarp" or weights != "best_e150":
        print("The registered 2x2 verdict uses --aug onewarp and best_e150.pt; printed values are descriptive only")
        return {}
    prior = json.loads((ROOT / "PhaseFDR_Suite/round1_onewarp.json").read_text(encoding="utf-8"))
    v = stats.judge_factorial(new, {k: [prior[f"{a}_s{s}"] for s in SEEDS] for k, a in (("B", "B_Baseline"), ("P", "P_PSD"))})
    for name in ("FDR+LQE", "PSD", "PSD on top of FDR+LQE"):
        r = v[name]
        print(f"\n{name}   pairs: {', '.join(r['pairs'])}, then the mean")
        for m, d in r["delta"].items():
            for n, k in (("AP50", "ap50"), ("AP75", "ap75"), ("AP50:95", "ap")):
                print(f"  {m:<6}{n:<8}" + " ".join(f"{x:+.2f}" for x in d[k]) + f"   mean {np.mean(d[k]):+.2f}")
        if "verdict" in r:
            print("  " + "  ".join(f"{k}={r[k]}" for k in ("per_seed", "jitter_ratio", "accuracy", "coco_agrees", "mechanism") if k in r)
                  + f"\n  => {r['verdict']}")
    print("\ninteraction (PFL-FL) - (P-B): " + "  ".join(f"{k} {x:+.2f}" for k, x in v["interaction"].items()) + f"\nkeep: {v['keep']}")
    return v


def top_down(round_, res, aug, weights):
    groups, seeds = TDN_ROUNDS[round_]
    runs = [(res.get(run_name(f"{a}_s{s}", aug)), res.get(run_name(f"{b}_s{s}", aug)), f"{b.split('_')[0]}-{a.split('_')[0]} s{s}")
            for a, b in groups for s in seeds]
    if any(r is None for x in runs for r in x[:2]):
        print("The TDN verdict needs all eight runs")
        return {}
    if aug != "onewarp" or weights != "best_e150":
        print("The registered TDN verdict uses --aug onewarp and best_e150.pt; printed values are descriptive only")
        return {}
    v = stats.judge_tdn(*map(list, zip(*runs)))
    print(f"\nTDN   pairs: {', '.join(v['pairs'])}, then the mean")
    for m, d in v["delta"].items():
        for n, k in (("AP50", "ap50"), ("AP75", "ap75"), ("AP50:95", "ap")):
            print(f"  {m:<6}{n:<8}" + " ".join(f"{x:+.2f}" for x in d[k]) + f"   mean {np.mean(d[k]):+.2f}")
    print("  AP50:95 >= 64 px " + " ".join(f"{x:+.2f}" for x in v["large"]) + f"   mean {v['large_mean']:+.2f}"
          f"\n  standard error of the AP50:95 mean {v['ap_standard_error']:.2f}\n  => {v['verdict']}")
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--round", choices=[*ROUNDS, FACTORIAL, *TDN_ROUNDS])
    p.add_argument("--aug", choices=("native", "onewarp"))
    p.add_argument("--project", type=Path, help="Default runs/PhaseFDR/round<N>")
    p.add_argument("--weights", default="best_e150")
    p.add_argument("--file", type=Path, nargs="+")
    p.add_argument("--data", type=Path, default=ROOT / "dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--device", default="0")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="First N val images, for a quick check only")
    p.add_argument("--no-mechanism", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if bool(a.file) == bool(a.round) or (a.round and not a.aug) or (a.round and a.no_mechanism):
        p.error("Give either --file, or --round with --aug (the verdict needs the mechanism metrics)")
    if a.file:
        jobs = {f"{f.parent.parent.name}/{f.stem}": f for f in a.file}
    else:
        project = a.project or ROOT / f"runs/PhaseFDR/round{a.round}"
        jobs = {run_name(n, a.aug): project / run_name(n, a.aug) / "weights" / f"{a.weights}.pt" for n in members(a.round)}
    bind_gpu(a.device)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import torch

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    images, gt = load_val(dataset_config(a.data.stem, a.data, required=("val",)))
    if a.limit:
        images, gt = images[:a.limit], gt[:a.limit]
    res = {}
    print(f"val, {len(images)} images. Columns: AP50 AP75 AP50:95 under the Ultralytics rule, then under the COCO rule")
    for name, w in jobs.items():
        if not w.is_file():
            print(f"{name:<38}missing {w}")
            continue
        res[name] = evaluate(w, images, gt, a.batch, not a.no_mechanism)
        show(name, res[name])
    if a.round:
        res["verdict"] = (factorial(res, a.aug, a.weights) if a.round == FACTORIAL else
                          top_down(a.round, res, a.aug, a.weights) if a.round in TDN_ROUNDS else verdicts(a.round, res, a.aug))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
