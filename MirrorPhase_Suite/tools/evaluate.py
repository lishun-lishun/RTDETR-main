"""Val evaluation of a MirrorPhase round with the metrics of PhaseFDR_Suite (both AP rules on 300 boxes, jitter, AP by size).
usage: evaluate.py --round main --out main.json              registered verdict on best_e150.pt
       evaluate.py --round main --weights best               200-epoch check, descriptive only
       evaluate.py --file a.pt b.pt [--no-mechanism]         any checkpoints
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from MirrorPhase_Suite.judge import judge  # noqa: E402
from MirrorPhase_Suite.specs import ROUNDS, SEEDS, members, run_name  # noqa: E402
from PhaseFDR_Suite.tools.evaluate import evaluate, load_val, show  # noqa: E402
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config  # noqa: E402


def verdicts(round_, res, aug, weights):
    out = {}
    for control, cand, rule in ROUNDS[round_][1]:
        pair = [[res.get(run_name(f"{a}_s{s}", aug)) for s in SEEDS] for a in (control, cand)]
        name = f"{cand} - {control}"
        if any(r is None for p in pair for r in p):
            print(f"{name}: needs both seeds of both arms")
            continue
        v = out[name] = judge(*pair, rule)
        if weights != "best_e150":
            v["verdict"] = "DESCRIPTIVE ONLY (registered: best_e150)"
        print(f"\n{name}   rule '{rule}'   (seeds {', '.join(map(str, SEEDS))}, then the mean)")
        for m, d in v["delta"].items():
            print(f"  {m:<6}" + "   ".join(f"{n} {' '.join(f'{x:+.2f}' for x in d[k])} mean {np.mean(d[k]):+.2f}"
                                          for n, k in (("AP50", "ap50"), ("AP75", "ap75"), ("AP50:95", "ap"))))
        print(f"  >= 64 px {v['large_mean']:+.2f}   jitter ratio " + " ".join(f"{x:.2f}" for x in v["jitter_ratio"]) + f"\n  => {v['verdict']}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--round", choices=list(ROUNDS))
    p.add_argument("--aug", choices=("native", "onewarp"), default="native")
    p.add_argument("--project", type=Path, help="Default runs/MirrorPhase/round_<name>")
    p.add_argument("--weights", default="best_e150")
    p.add_argument("--file", type=Path, nargs="+")
    p.add_argument("--data", type=Path, default=ROOT / "dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--device", default="0")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="First N val images, for a quick check only")
    p.add_argument("--no-mechanism", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if bool(a.file) == bool(a.round) or (a.round and (a.no_mechanism or a.limit)):
        p.error("Give either --file or --round; a verdict needs all images and the mechanism metrics")
    if a.file:
        jobs = {f"{f.parent.parent.name}/{f.stem}": f for f in a.file}
    else:
        project = a.project or ROOT / f"runs/MirrorPhase/round_{a.round}"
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
        res["verdict"] = verdicts(a.round, res, a.aug, a.weights)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
