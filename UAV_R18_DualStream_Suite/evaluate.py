"""Evaluate completed dual-stream 2x2x2 factorial runs.

Select candidate models strictly on --split val; evaluate --split test only after model selection.

For every run:
  - verifies locked recipe, full epoch sequence, shared initial Neck/Decoder SHA-256 hash and audit;
  - loads weights/best.pt, validates graph, executes model.fuse() (physically deleting P2AuxHead);
  - outputs standard 11-column summary, per-threshold AP50..AP95, convergence summary and paired
    CUDA-event latencies (FP16 b16, FP16 b1, FP32 b1) vs F000_Baseline_R18;
  - computes exact 2x2x2 Yates factorial main effects, two-way and three-way interactions, and
    simple conditional effects (Dual|Aux=0, Dual|Aux=1, Aux|Dual=0) in percentage points.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_Geometry_8Backbones_Suite.eval_10exps import convergence, extract_metrics
from UAV_Geometry_8Backbones_Suite.runtime import DATASETS, bind_gpu, cuda_fp32, dataset_config, write_data
from UAV_Geometry_8Backbones_Suite.speed_gate import count_flops, timing_args, timing_options, timing_pair
from UAV_Geometry_8Backbones_Suite.train_single_exp import run_parent
from UAV_R18_DualStream_Suite import specs
from UAV_R18_DualStream_Suite.train_single_exp import DEFAULT_EPOCHS, verify_results

R18 = specs.R18
METRICS = ("mAP50_95", "AP75", "AP85", "mAP50")


def verify_runs(parent: Path, names: list[str], smoke: bool, epochs: int = DEFAULT_EPOCHS) -> dict:
    audit = {}
    for name in names:
        run = parent / name
        locked = verify_results(run, smoke, epochs=epochs)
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


def save_clean_tables(out: Path, rows: list[dict], meta: dict):
    by_name = {row["name"]: row for row in rows}
    if R18 in by_name:
        for row in rows:
            for key in ("P", "R", "F1", "mAP50", "mAP75", "mAP50_95"):
                row[f"delta_R18_{key}_pp"] = 100.0 * (row[key] - by_name[R18][key])
    (out / "summary.json").write_text(
        json.dumps(dict(meta, results=rows), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    with (out / "summary_detailed.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    header = [
        "Model", "Params (M)", "GFLOPs", "P", "R", "F1",
        "mAP50", "mAP75", "mAP50:95", "FP16 b16 (ms / FPS)", "FP32 b1 (ms / FPS)",
    ]
    table = [header]
    for r in rows:
        table.append([
            r["name"],
            f"{r['params_m']:.2f}",
            f"{r['gflops']:.2f}",
            *(f"{r[k]:.4f}" for k in ("P", "R", "F1", "mAP50", "mAP75", "mAP50_95")),
            *(f"{r[k + '_ms']:.2f} / {r[k + '_fps']:.1f}" if r.get(k + "_ms") is not None else "N/A"
              for k in ("fp16_b16", "fp32_b1")),
        ])
    with (out / "summary_11cols.tsv").open("w", encoding="utf-8", newline="") as f:
        csv.writer(f, delimiter="\t").writerows(table)
    title = "SMOKE ONLY (2 validation images)" if meta["smoke"] else meta["dataset"]
    lines = [
        f"# {title}",
        "",
        f"Split: {meta['split']} | GPU: {meta['gpu']} | 640x640 | FP32 validation",
        "",
    ]
    for cells in (table[0], ["---"] * len(header), *table[1:]):
        lines.append("| " + " | ".join(cells) + " |")
    (out / "summary_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def factorial_effects(rows: list[dict]):
    """Yates main effects, interactions, and simple conditional effects on the 2^3 design (in pp)."""
    cells = {}
    for r in rows:
        f = specs.FACTORS.get(r["name"])
        if f is not None:
            cells[tuple(int(b) for b in f)] = r
    if len(cells) != 8:
        return None
    out = {}
    labels = {
        (1, 0, 0): "Main_Phase",
        (0, 1, 0): "Main_Dual",
        (0, 0, 1): "Main_Aux",
        (1, 1, 0): "Int_Phase_x_Dual",
        (1, 0, 1): "Int_Phase_x_Aux",
        (0, 1, 1): "Int_Dual_x_Aux",
        (1, 1, 1): "Int_Phase_x_Dual_x_Aux",
    }
    for metric in METRICS:
        eff = {}
        for mask, label in labels.items():
            s = 0.0
            for code, r in cells.items():
                sign = 1
                for on, c in zip(mask, code):
                    if on:
                        sign *= 1 if c else -1
                s += sign * r[metric]
            eff[label] = 100.0 * s / 4.0
        eff["Simple_Dual_at_Aux0 (F010-F000)"] = 100.0 * (cells[(0, 1, 0)][metric] - cells[(0, 0, 0)][metric])
        eff["Simple_Dual_at_Aux1 (F011-F001)"] = 100.0 * (cells[(0, 1, 1)][metric] - cells[(0, 0, 1)][metric])
        eff["Simple_PhaseDual_at_Aux0 (F110-F000)"] = 100.0 * (cells[(1, 1, 0)][metric] - cells[(0, 0, 0)][metric])
        eff["Simple_Aux_at_Dual0 (F001-F000)"] = 100.0 * (cells[(0, 0, 1)][metric] - cells[(0, 0, 0)][metric])
        eff["Simple_Aux_at_Dual1 (F011-F010)"] = 100.0 * (cells[(0, 1, 1)][metric] - cells[(0, 1, 0)][metric])
        out[metric] = eff
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", default="all")
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    p.add_argument("--project", type=Path, default=specs.PROJECT)
    p.add_argument("--dataset", choices=DATASETS, default=DATASETS[0])
    p.add_argument("--data", type=Path)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--audit-only", action="store_true")
    timing_options(p)
    args = p.parse_args()

    names = list(dict.fromkeys([R18, *specs.select(args.only)]))
    parent = run_parent(args.project, args.dataset, args.smoke)
    audit = verify_runs(parent, names, args.smoke, epochs=args.epochs)
    if args.audit_only:
        return
    split = "val" if args.smoke else args.split
    out = parent / "_eval_summary" / split
    out.mkdir(parents=True, exist_ok=True)
    data = (
        parent / names[0] / "_data/data.yaml"
        if args.smoke
        else write_data(dataset_config(args.dataset, args.data, ("train", "val", split)), out)
    )
    if yaml.safe_load(Path(data).read_text(encoding="utf-8"))["nc"] != 1:
        raise ValueError("Expected a single-class evaluation dataset")

    bind_gpu(args.device)
    import torch
    from ultralytics import RTDETR
    from UAV_R18_DualStream_Suite.model import backbone_of, validate_graph

    cuda_fp32()
    meta = dict(
        dataset=args.dataset,
        split=split,
        smoke=args.smoke,
        data=str(data),
        initial_head_sha256=audit[names[0]]["initial_head_sha256"],
        gpu=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        input_size=640,
        batch=8,
        timing_warmup_iters_rounds=timing_args(args),
    )
    rows, ref = [], None
    for name in names:
        run = parent / name
        pt = run / "weights/best.pt"
        det = RTDETR(str(pt))
        validate_graph(det.model, name, specs)
        body = backbone_of(det.model)
        if body is None or body.variant != specs.EXPERIMENTS[name]:
            raise RuntimeError(f"{pt} does not carry variant {specs.EXPERIMENTS[name]}")
        metrics = det.val(
            data=str(data), split=split, device="", imgsz=640, batch=8, workers=4,
            half=False, plots=False, max_det=300, verbose=False, save_json=False,
            project=str(out), name=name, exist_ok=True,
        )
        model = det.model.cpu().float().eval().fuse(verbose=False)
        body = backbone_of(model)
        if body is not None and body.aux_head is not None:
            raise RuntimeError(f"{name}: aux head not removed by fuse()")
        if name == R18:
            ref = model
        with torch.no_grad():
            gf, counter = count_flops(model, torch.rand(1, 3, 640, 640))
        row = dict(
            name=name,
            factors=specs.EXPERIMENTS[name],
            weights=str(pt),
            size_mib=pt.stat().st_size / (2 ** 20),
            params_m=sum(t.numel() for t in model.parameters()) / 1e6,
            gflops=gf,
            counter=counter,
            val_inference_ms=float(metrics.speed["inference"]),
            **convergence(run),
            **extract_metrics(metrics.box),
        )
        for mode, stats in timing_pair(ref, model, *timing_args(args)).items():
            row.update({f"{mode}_{k}": v for k, v in stats.items()})
        rows.append(row)
        print(f"[EVAL] {name} mAP50:95={row['mAP50_95']:.4f} AP75={row['AP75']:.4f} AP85={row['AP85']:.4f}",
              flush=True)
        del det, metrics, model

    save_clean_tables(out, rows, meta)
    effects = factorial_effects(rows)
    if effects:
        (out / "factorial_effects.json").write_text(json.dumps(effects, indent=2), encoding="utf-8")
        lines = [
            "",
            f"## 2x2x2 Factorial Effects ({split}, percentage points, single seed)",
            "",
            "| Effect | " + " | ".join(METRICS) + " |",
            "|---" * (len(METRICS) + 1) + "|",
        ]
        for label in effects[METRICS[0]]:
            lines.append(f"| {label} | " + " | ".join(f"{effects[m][label]:+.2f}" for m in METRICS) + " |")
        with (out / "summary_report.md").open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print("\n".join(lines))
    print(f"[SAVED] {out}")


if __name__ == "__main__":
    main()
