"""Full 16-metric evaluation & Yates 2x2x2 factorial synergy analyzer for SGP_DETR_Suite."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from ._env import bootstrap_env

bootstrap_env()

from .runtime import DATASETS, bind_gpu, configure_cuda_determinism, dataset_config, write_data_yaml
from .specs import DEFAULT_PROJECT, EXPERIMENTS, R18_KEY, select
from .speed_gate import count_flops, state_dict_mb, timing_pair


def extract_metrics(box) -> dict:
    p, r = float(box.mp), float(box.mr)
    f1 = 2.0 * p * r / (p + r) if (p + r) > 0.0 else 0.0
    if getattr(box, "all_ap", None) is not None and len(box.all_ap):
        ap = box.all_ap.mean(axis=0).tolist()
    else:
        ap = [0.0] * 10
    if len(ap) != 10:
        ap = (ap + [0.0] * 10)[:10]
    out = {
        "P": round(p, 6),
        "R": round(r, 6),
        "F1": round(f1, 6),
        "mAP50": round(float(box.map50), 6),
        "mAP75": round(float(box.map75), 6),
        "mAP50_95": round(float(box.map), 6),
    }
    for i, a in enumerate(ap):
        out[f"AP{50 + 5 * i}"] = round(float(a), 6)
    return out


def compute_yates_effects(rows: list[dict]) -> dict | None:
    cells = {}
    for r in rows:
        spec = EXPERIMENTS.get(r["name"])
        if spec and spec.group == "main8":
            cells[tuple(spec.factors)] = r
    if len(cells) != 8:
        return None
    labels = {
        (1, 0, 0): "Main_B_HRPC",
        (0, 1, 0): "Main_N_DPAD",
        (0, 0, 1): "Main_D_BSD_UDBR",
        (1, 1, 0): "Int_BxN",
        (1, 0, 1): "Int_BxD",
        (0, 1, 1): "Int_NxD",
        (1, 1, 1): "Int_BxNxD",
    }
    effects = {}
    for metric in ("mAP50", "mAP75", "mAP50_95", "AP80", "AP85"):
        eff = {}
        for mask, label in labels.items():
            s = 0.0
            for code, row in cells.items():
                sign = 1
                for on, bit in zip(mask, code):
                    if on:
                        sign *= 1 if bit else -1
                s += sign * float(row[metric])
            eff[label] = round(100.0 * s / 4.0, 4)
        effects[metric] = eff
    return effects


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", default="main8")
    p.add_argument("--track", choices=("imagenet", "scratch"), default="imagenet")
    p.add_argument("--dataset", choices=DATASETS, default="DUT-Anti-UAV")
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--project", type=Path, default=None)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--confirm-frozen-test", action="store_true")
    p.add_argument("--weights", type=Path, default=None, help="Evaluate one explicit checkpoint path")
    p.add_argument("--name", default="", help="Name override when --weights is given")
    p.add_argument("--device", default="0")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--skip-timing", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    if args.split == "test" and not (args.confirm_frozen_test or args.smoke):
        raise SystemExit("Evaluating --split test requires --confirm-frozen-test after Val model selection.")

    bind_gpu(args.device)
    configure_cuda_determinism(allow_tf32=False)

    import torch
    from ultralytics import RTDETR

    base_proj = Path(args.project) if args.project else (DEFAULT_PROJECT / args.track / args.dataset)
    parent = (base_proj / "_smoke").resolve() if args.smoke else base_proj.resolve()

    if args.weights is not None:
        targets = [(args.name or args.weights.parent.parent.name, args.weights.resolve())]
        out_dir = args.weights.resolve().parent.parent / "_eval" / args.split
        data_yaml = str(args.data.resolve()) if args.data else str(args.weights.resolve().parent.parent / "_data" / "data.yaml")
    else:
        names = select(args.only)
        targets = [(n, parent / n / "weights" / "best.pt") for n in names]
        out_dir = parent / "_eval_summary" / args.split
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.smoke:
            data_yaml = str(parent / names[0] / "_data" / "data.yaml")
        else:
            data_yaml = str(write_data_yaml(dataset_config(args.dataset, args.data, ("train", "val", args.split)), out_dir))

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    ref_model = None

    for name, pt in targets:
        if not pt.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {pt}")
        det = RTDETR(str(pt))
        metrics = det.val(
            data=data_yaml,
            split=args.split,
            device="",
            imgsz=640,
            batch=args.batch,
            workers=0 if args.smoke else args.workers,
            half=False,
            max_det=300,
            plots=False,
            verbose=False,
            project=str(out_dir),
            name=name,
            exist_ok=True,
            save_json=False,
        )
        model = det.model.cpu().float().eval().fuse(verbose=False)
        if name == R18_KEY or ref_model is None:
            ref_model = model
        with torch.no_grad():
            gf, counter = count_flops(model, torch.zeros(1, 3, 640, 640))
        row = {
            "name": name,
            "split": args.split,
            "track": args.track,
            "weights": str(pt),
            "deploy_params_m": round(sum(m.numel() for m in model.parameters()) / 1e6, 4),
            "gflops": round(gf, 3),
            "counter": counter,
            "ckpt_mb": round(pt.stat().st_size / 1e6, 2),
            "deploy_fp32_mb": round(state_dict_mb(model, torch.float32), 2),
            "deploy_fp16_mb": round(state_dict_mb(model, torch.float16), 2),
            **extract_metrics(metrics.box),
        }
        if not args.skip_timing:
            t_stats = timing_pair(ref_model, model, warmup=10, iters=20, rounds=3)
            for mode, vals in t_stats.items():
                for k, v in vals.items():
                    row[f"{mode}_{k}"] = v
        rows.append(row)
        print(
            f"[EVAL] {name} ({args.split}) mAP50={row['mAP50']:.4f} mAP75={row['mAP75']:.4f} "
            f"mAP50:95={row['mAP50_95']:.4f} Params={row['deploy_params_m']:.2f}M GFLOPs={row['gflops']:.2f}G",
            flush=True,
        )
        del det, metrics
        if model is not ref_model:
            del model

    yates = compute_yates_effects(rows)
    if yates is not None:
        with (out_dir / "yates_effects.tsv").open("w", encoding="utf-8", newline="") as f:
            cols = ["metric", *list(next(iter(yates.values())).keys())]
            w = csv.writer(f, delimiter="\t")
            w.writerow(cols)
            for m_name, vals in yates.items():
                w.writerow([m_name, *[vals[c] for c in cols[1:]]])

    summary = {"dataset": args.dataset, "split": args.split, "track": args.track, "yates": yates, "results": rows}
    (out_dir / "eval_16metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "eval_16metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[SAVED] {out_dir / 'eval_16metrics.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
