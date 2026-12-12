"""Evaluate this batch's best.pt files on a single device, with paired R18 timings."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_Geometry_8Backbones_Suite.runtime import DATASETS, bind_gpu, cuda_fp32, dataset_config, write_data
from UAV_Geometry_8Backbones_Suite.specs import DEFAULT_PROJECT, R18, HRNET, select
from UAV_Geometry_8Backbones_Suite.speed_gate import count_flops, timing_args, timing_options, timing_pair
from UAV_Geometry_8Backbones_Suite.train_single_exp import run_parent, verify_results


def convergence(run):
    with (run / "results.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, skipinitialspace=True))
    m50, m95 = "metrics/mAP50(B)", "metrics/mAP50-95(B)"
    best = max(rows, key=lambda row: float(row[m95]))
    return dict(epochs=len(rows), best_epoch=int(best["epoch"]), val_best_mAP50=float(best[m50]),
                val_best_mAP50_95=float(best[m95]), val_last_mAP50_95=float(rows[-1][m95]))


def extract_metrics(box):
    p, r = float(box.mp), float(box.mr)
    ap = box.all_ap.mean(axis=0).tolist() if len(box.all_ap) else [0.0] * 10
    if len(ap) != 10:
        raise RuntimeError("Evaluation requires AP at all ten IoU thresholds")
    return dict(P=p, R=r, F1=2 * p * r / (p + r) if p + r else 0.0,
                mAP50=float(box.map50), mAP75=float(box.map75), mAP50_95=float(box.map),
                **{f"AP{50+5*i}": float(a) for i, a in enumerate(ap)})


def save_tables(out, rows, meta):
    by_name = {row["name"]: row for row in rows}
    for row in rows:
        for ref, prefix in ((R18, "R18"), (HRNET, "HRNet")):
            if ref in by_name:
                for key in ("P", "R", "F1", "mAP50", "mAP75", "mAP50_95"):
                    row[f"delta_{prefix}_{key}_pp"] = 100 * (row[key] - by_name[ref][key])
    (out / "summary.json").write_text(json.dumps(dict(meta, results=rows), indent=2, allow_nan=False),
                                      encoding="utf-8")
    with (out / "summary_detailed.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    header = ["Model", "Params (M)", "GFLOPs", "P", "R", "F1", "mAP50", "mAP75", "mAP50:95",
              "FP16 b16 (ms / FPS)", "FP32 b1 (ms / FPS)"]
    table = [header]
    for r in rows:
        table.append([r["name"], f"{r['params_m']:.2f}", f"{r['gflops']:.2f}",
                      *(f"{r[k]:.4f}" for k in ("P", "R", "F1", "mAP50", "mAP75", "mAP50_95")),
                      *(f"{r[k+'_ms']:.2f} / {r[k+'_fps']:.1f}" if r[k+'_ms'] is not None else "INVALID"
                        for k in ("fp16_b16", "fp32_b1"))])
    with (out / "summary_11cols.tsv").open("w", encoding="utf-8", newline="") as f:
        csv.writer(f, delimiter="\t").writerows(table)
    lines = ["# " + ("SMOKE ONLY — 2 validation images" if meta["smoke"] else meta["dataset"]),
             "", f"{meta['split']} · {meta['gpu']} · 640 × 640 · FP32 validation", ""]
    for cells in (table[0], ["---"] * len(header), *table[1:]):
        lines.append("| " + " | ".join(cells) + " |")
    (out / "summary_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--dataset", choices=DATASETS, default=DATASETS[0])
    p.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    p.add_argument("--only", default="all")
    p.add_argument("--data")
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--smoke", action="store_true", help="Check smoke checkpoints using the tiny validation split")
    timing_options(p)
    args = p.parse_args()
    names = list(dict.fromkeys((R18, *select(args.only))))
    parent = run_parent(args.project, args.dataset, args.smoke)
    for name in names:
        verify_results(parent / name, args.smoke)
    split = "val" if args.smoke else args.split
    out = parent / "_eval_summary" / split
    out.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        data = parent / R18 / "_data/data.yaml"
    else:
        data = write_data(dataset_config(args.dataset, args.data, ("train", "val", split)), out)
    bind_gpu(args.device)
    import torch
    from ultralytics import RTDETR

    cuda_fp32()
    meta = dict(dataset=args.dataset, split=split, smoke=args.smoke, data=str(data),
                gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                input_size=640, batch=8, timing_warmup_iters_rounds=timing_args(args))
    ref, rows = None, []
    for name in names:
        run = parent / name
        pt = run / "weights/best.pt"
        det = RTDETR(str(pt))
        metrics = det.val(data=str(data), split=split, device="", imgsz=640, batch=8, workers=4,
                          half=False, max_det=300, plots=False, verbose=False, project=str(out),
                          name=name, exist_ok=True, save_json=False)
        model = det.model.cpu().float().eval().fuse(verbose=False)
        if name == R18:
            ref = model
        with torch.no_grad():
            gf, counter = count_flops(model, torch.randn(1, 3, 640, 640))
        row = dict(name=name, weights=str(pt), size_mib=pt.stat().st_size / (1024 ** 2),
                   params_m=sum(m.numel() for m in model.parameters()) / 1e6,
                   gflops=gf, counter=counter, **convergence(run), **extract_metrics(metrics.box))
        for mode, stats in timing_pair(ref, model, *timing_args(args), tolerate_nonfinite=True).items():
            if "error" in stats:
                print(f"[INVALID] {name} {stats['error']}", flush=True)
            row.update({f"{mode}_{key}": v for key, v in stats.items()})
        rows.append(row)
        print(f"[EVAL] {name} mAP50:95={row['mAP50_95']:.4f}", flush=True)
        del model, det, metrics
    save_tables(out, rows, meta)
    print(f"[SAVED] {out}")
    if any(k.endswith("_error") for row in rows for k in row):
        sys.exit("One or more timing modes failed. See summary_detailed.csv for details.")


if __name__ == "__main__":
    main()
