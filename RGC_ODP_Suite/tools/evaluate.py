"""Val-only evaluation of RGC_ODP_Suite runs: Ultralytics & COCO AP on 300 boxes, M3/M4/projS5 effective rank,
<8 px contrast preservation, localization & background FP diagnostics, and registered 2x2 factorial verdicts.

Usage:
  python RGC_ODP_Suite/tools/evaluate.py --round 2x2 --aug onewarp --out rgc_odp_2x2_val.json
  python RGC_ODP_Suite/tools/evaluate.py --round 2x2 --aug onewarp --weights best
  python RGC_ODP_Suite/tools/evaluate.py --file a.pt b.pt
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from PhaseFDR_Suite.tools.evaluate import SHIFTS, load_val, predict  # noqa: E402
from RGC_ODP_Suite import stats  # noqa: E402
from RGC_ODP_Suite.core import gate_summary  # noqa: E402
from RGC_ODP_Suite.specs import (  # noqa: E402
    ARMS,
    FACTORIAL,
    FACTORIAL_ARMS,
    FACTORIAL_S23,
    ROUNDS,
    SEEDS_01,
    SEEDS_23,
    members,
    run_name,
)
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config  # noqa: E402


def evaluate_one(weights: Path, images, gt, batch: int, mechanism: bool = True) -> dict:
    import torch

    ck = torch.load(weights, map_location="cpu", weights_only=False)
    model = (ck.get("ema") or ck["model"]).float().eval().cuda()
    box, score, _ = predict(model, images, batch)
    out = dict(
        weights=str(weights),
        boxes_per_image=int(box.shape[1]),
        images=int(len(box)),
        rgc_odp_cfg=getattr(model, "rgc_odp_cfg", None),
        gates=gate_summary(model),
        ultra=stats.ultra(box, score, gt),
        coco=stats.coco(box, score, gt),
    )
    if not mechanism:
        return out
    seen_path = ROOT / "DSF_Suite/data/val_nn_train.npy"
    seen = (np.load(seen_path) < 0.05) if seen_path.is_file() else None
    out["loc"] = stats.localization(box, score, gt, out["ultra"]["ap75"])
    if seen is not None and len(seen) == len(box):
        out["background"] = stats.background(box, score, gt, seen)
    out["repr"] = stats.representation_probe(model, images, gt, batch=batch)
    shifted = {0: (box, score), **{s: predict(model, images, batch, s)[:2] for s in SHIFTS}}
    out["jitter"] = stats.jitter(shifted, gt, SHIFTS)
    avg = stats.phase_average(shifted)
    out["phase_gain"] = stats.coco(avg, score, gt)["ap"] - out["coco"]["ap"]
    return out


def show(name: str, r: dict):
    a = " ".join(f"{m:<6}{r[m]['ap50']:6.2f} {r[m]['ap75']:6.2f} {r[m]['ap']:6.2f}" for m in ("ultra", "coco"))
    print(f"{name:<38}{r['boxes_per_image']} boxes  {a}", flush=True)
    if "repr" in r:
        rp = r["repr"]
        s_rep = (
            f"    eff_rank: projS5={rp['projS5']['eff_rank']:.1f}  M3={rp['M3']['eff_rank']:.2f} ({rp['M3']['dims_99']}d)  "
            f"M4={rp['M4']['eff_rank']:.2f} ({rp['M4']['dims_99']}d)  max|cos|={rp['max_ortho_cos']:.1e}"
        )
        if "contrast_lt8_ratio" in rp:
            s_rep += f"  <8px X3/latP3={rp['contrast_lt8_X3']:.2f}/{rp['contrast_lt8_latP3']:.2f} ({rp['contrast_lt8_ratio']:.3f}x)"
        print(s_rep, flush=True)
    if "loc" in r:
        l = r["loc"]
        s_loc = "    size error <16 px: too few targets" if "size_err" not in l else (
            f"    size error <16 px {l['size_err']:.4f}   bias 3-8 px "
            + ("-" if l["size_bias_3_8"] is None else f"{l['size_bias_3_8']:+.3f}")
        )
        s_loc += f"   Gap75 {l['gap75']:.2f}   Inv75 {l['inv75']}"
        if "background" in r:
            b = r["background"]
            s_loc += f"   background boxes at best F1: seen {b['bg_seen']}, new {b['bg_new']}"
        print(s_loc, flush=True)
    if r.get("gates"):
        print("    gates: " + "  ".join(f"{k}={v:+.4f}" for k, v in r["gates"].items()), flush=True)


def run_verdicts(round_: str, res: dict, aug: str) -> dict:
    if round_ in (FACTORIAL, FACTORIAL_S23):
        seeds = SEEDS_01 if round_ == FACTORIAL else SEEDS_23
        arms_short = {}
        for short, full in zip(("B", "R", "O", "RO"), FACTORIAL_ARMS):
            vals = [res.get(run_name(f"{full}_s{s}", aug)) for s in seeds]
            if any(v is None for v in vals):
                print("2x2 factorial verdict needs all eight runs of the batch")
                return {}
            arms_short[short] = vals
        v = stats.judge_factorial_2x2(arms_short)
        for key in ("RGC_main (R - B)", "ODP_main (O - B)", "Full_co_design (RO - B)", "RGC_on_ODP (RO - O)", "ODP_on_RGC (RO - R)"):
            item = v[key]
            print(f"\n{key}")
            for m, d in item["delta"].items():
                print(f"  {m:<6}" + "   ".join(f"{n} {x[0]:+.2f} {x[1]:+.2f} mean {np.mean(x):+.2f}" for n, x in zip(("AP50", "AP75", "AP50:95"), d.values())))
            print(f"  accuracy={item['accuracy']}  coco_agrees={item['coco_agrees']}  mechanism={item['mechanism']}\n  => {item['verdict']}")
        print("\ninteraction (RO - O) - (R - B): " + "  ".join(f"{k} {x:+.2f}" for k, x in v["interaction"].items()) + f"\nkeep: {v['keep']}")
        return v

    out = {}
    for control, cand, _ in ROUNDS[round_]:
        pair = [[res.get(run_name(f"{arm}_s{s}", aug)) for s in SEEDS_01] for arm in (control, cand)]
        if any(r is None for p in pair for r in p):
            print(f"{cand} vs {control}: needs both seeds of both arms")
            continue
        c1 = ARMS[cand] or {}
        v = out[f"{cand} - {control}"] = stats.judge_pair(pair[0], pair[1], has_rgc=bool(c1.get("rgc")), has_odp=bool(c1.get("odp")))
        print(f"\n{cand} - {control}   (seed 0, seed 1, mean)")
        for m, d in v["delta"].items():
            print(f"  {m:<6}" + "   ".join(f"{n} {x[0]:+.2f} {x[1]:+.2f} {np.mean(x):+.2f}" for n, x in zip(("AP50", "AP75", "AP50:95"), d.values())))
        print(f"  accuracy={v['accuracy']}  coco_agrees={v['coco_agrees']}  mechanism={v['mechanism']}\n  => {v['verdict']}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--round", choices=[*ROUNDS, FACTORIAL, FACTORIAL_S23])
    p.add_argument("--aug", choices=("native", "onewarp"))
    p.add_argument("--project", type=Path, help="Default runs/RGC_ODP/round_<round>")
    p.add_argument("--weights", default="best_e150")
    p.add_argument("--file", type=Path, nargs="+")
    p.add_argument("--data", type=Path, default=ROOT / "dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--device", default="0")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="First N val images, for quick smoke check only")
    p.add_argument("--no-mechanism", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()

    if bool(a.file) == bool(a.round) or (a.round and not a.aug) or (a.round and a.no_mechanism):
        p.error("Give either --file, or --round with --aug (verdict requires mechanism metrics)")
    if a.file:
        jobs = {f"{f.parent.parent.name}/{f.stem}": f for f in a.file}
    else:
        project = a.project or ROOT / f"runs/RGC_ODP/round_{a.round}"
        jobs = {run_name(n, a.aug): project / run_name(n, a.aug) / "weights" / f"{a.weights}.pt" for n in members(a.round)}

    bind_gpu(a.device)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import torch

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    images, gt = load_val(dataset_config(a.data.stem, a.data, required=("val",)))
    if a.limit:
        images, gt = images[:a.limit], gt[:a.limit]

    res = {}
    print(f"val, {len(images)} images. Columns: AP50 AP75 AP50:95 under Ultralytics rule, then COCO rule")
    for name, w in jobs.items():
        if not w.is_file():
            print(f"{name:<38}missing {w}")
            continue
        res[name] = evaluate_one(w, images, gt, a.batch, not a.no_mechanism)
        show(name, res[name])
    if a.round:
        res["verdict"] = run_verdicts(a.round, res, a.aug)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
