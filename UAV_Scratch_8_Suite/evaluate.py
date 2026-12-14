"""Evaluate only completed scratch jobs, with paired timing when the selection includes R18."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_Geometry_8Backbones_Suite.runtime import DATASETS, bind_gpu, cuda_fp32, dataset_config, write_data
from UAV_Geometry_8Backbones_Suite.eval_10exps import convergence, extract_metrics, save_tables
from UAV_Geometry_8Backbones_Suite.speed_gate import count_flops, timing_args, timing_options, timing_pair
from UAV_Geometry_8Backbones_Suite.train_single_exp import run_parent
from UAV_Scratch_8_Suite import specs
from UAV_Scratch_8_Suite.specs import R18
from UAV_Scratch_8_Suite.train_single_exp import verify_results


def verify_runs(parent, names, smoke):
    audit = {}
    for name in names:
        run = parent / name
        locked = verify_results(run, smoke)
        info = json.loads((run / "recipe_check.json").read_text(encoding="utf-8"))
        if (info["source"] != "random" or info["start_epoch"] != 0 or info["smoke"] != smoke
                or info["experiment"] != name or not info["completed"] or info["recipe"] != locked
                or info["tf32"] or info["amp"] or info["accumulation"] != 1):
            raise ValueError(f"Invalid training audit in {run}")
        if audit and (info["initial_head_sha256"] != audit[names[0]]["initial_head_sha256"]
                      or info["dataset"] != audit[names[0]]["dataset"]):
            raise ValueError(f"Unmatched initialization or training dataset for {name}")
        audit[name] = info
        print(f"[VERIFIED] {name} epochs={locked['epochs']} head={info['initial_head_sha256'][:12]}", flush=True)
    return audit


def main(suite=specs, *, val_validator=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--only", default="all")
    p.add_argument("--project", type=Path, default=suite.PROJECT)
    p.add_argument("--dataset", choices=DATASETS, default=DATASETS[0])
    p.add_argument("--data", type=Path)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--audit-only", action="store_true", help="Check metadata, args, epochs and weights without a GPU")
    timing_options(p)
    args = p.parse_args()
    names = suite.select(args.only)
    if R18 in names or R18 in suite.select("all"):
        names = list(dict.fromkeys([R18, *names]))
    parent = run_parent(args.project, args.dataset, args.smoke)
    audit = verify_runs(parent, names, args.smoke)
    if args.audit_only:
        return
    split = "val" if args.smoke else args.split
    out = parent / "_eval_summary" / split
    out.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        data = parent / names[0] / "_data/data.yaml"
    else:
        data = write_data(dataset_config(args.dataset, args.data, ("train", "val", split)), out)
    if yaml.safe_load(data.read_text(encoding="utf-8"))["nc"] != 1:
        raise ValueError("Expected a single-class evaluation dataset")
    bind_gpu(args.device)
    import torch
    from ultralytics import RTDETR
    from UAV_Scratch_8_Suite.model import validate_graph

    cuda_fp32()
    meta = dict(dataset=args.dataset, split=split, smoke=args.smoke, data=str(data),
                initial_head_sha256=audit[names[0]]["initial_head_sha256"],
                gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                input_size=640, batch=8, timing_warmup_iters_rounds=timing_args(args))
    rows = []
    ref = None
    for name in names:
        run = parent / name
        pt = run / "weights/best.pt"
        detector = RTDETR(str(pt))
        validate_graph(detector.model, name, suite)
        metrics = detector.val(validator=val_validator if split == "val" else None,
                               data=str(data), split=split, device="", imgsz=640, batch=8, workers=4,
                               half=False, plots=False, max_det=300, verbose=False, save_json=False,
                               project=str(out), name=name, exist_ok=True)
        model = detector.model.cpu().float().eval().fuse(verbose=False)
        if name == R18:
            ref = model
        with torch.no_grad():
            gf, counter = count_flops(model, torch.rand(1, 3, 640, 640))
        row = dict(name=name, weights=str(pt), size_mib=pt.stat().st_size / 1048576,
                   params_m=sum(p.numel() for p in model.parameters()) / 1e6, gflops=gf, counter=counter,
                   val_inference_ms=float(metrics.speed["inference"]), **convergence(run), **extract_metrics(metrics.box))
        for mode, stats in timing_pair(ref if ref is not None else model, model, *timing_args(args)).items():
            if ref is None:
                stats = {k: v for k, v in stats.items() if k not in ("r18_ms", "ratio")}
            row.update({f"{mode}_{k}": v for k, v in stats.items()})
        rows.append(row)
        print(f"[EVAL] {name} mAP50:95={row['mAP50_95']:.4f}", flush=True)
        del detector, metrics, model
    save_tables(out, rows, meta)
    print(f"[SAVED] {out}")


if __name__ == "__main__":
    main()
