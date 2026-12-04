#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-GPU Serial Evaluator for `RTDETR_Exp31_32_Ablation` (`runs/repro_exp31_32_8exp/<DATASET>/`):
  - Evaluates all 8 models sequentially on a single GPU (`split="test"` by default) for jitter-free latency & AP comparison.
  - Automatically expands dataset YAML paths to absolute paths to prevent Ultralytics path errors.
  - Outputs:
      1. Table 1: Standard 11 columns (`模型 | Params (M) | GFLOPs | P | R | F1 | mAP50 | mAP75 | mAP50:95 | FP16 b16 (ms / FPS) | FP32 b1 (ms / FPS)`)
      2. Table 2: Delta gains relative to `01_Baseline_R18`
      3. Table 3: Extended metrics & IoU `0.50 -> 0.95` 10-bin AP breakdown
  - Saves `summary_11cols.tsv`, `summary_detailed.csv`, and `summary_report.md` under `runs/repro_exp31_32_8exp/<DATASET>/_summary/`.
"""

from __future__ import annotations

import sys

if sys.version_info < (3, 8):
    sys.exit(f"[ERROR] eval_8exp.py requires Python 3.8+ (detected: {sys.version}).")

import argparse
import copy
import csv
import os
import time
from pathlib import Path
from typing import Dict, List

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
if (REPO_ROOT / "ultralytics").is_dir():
    sys.path.insert(0, str(REPO_ROOT))
if (REPO_ROOT / ".pypkg").is_dir():
    sys.path.insert(0, str(REPO_ROOT / ".pypkg"))
for fallback_env in [
    r"E:\envs\my_env\Lib\site-packages",
    r"E:\envs\isaaclab\Lib\site-packages",
    r"E:\envs\RareCLIP\Lib\site-packages",
]:
    if os.path.isdir(fallback_env):
        sys.path.append(fallback_env)

from RTDETR_Exp31_32_Ablation.train_8exp import DATASETS, EXP_SPECS, compute_gflops, resolve_abs_dataset_yaml

IOU_BINS = ("AP50", "AP55", "AP60", "AP65", "AP70", "AP75", "AP80", "AP85", "AP90", "AP95")


def bench_latency(model, device, batch: int, half: bool, imgsz: int = 640, warmup: int = 20, iters: int = 50):
    import torch

    m = copy.deepcopy(model).eval().to(device)
    use_half = bool(half and device.type == "cuda")
    if use_half:
        m = m.half()
    dtype = torch.float16 if use_half else torch.float32
    x = torch.randn(batch, 3, imgsz, imgsz, device=device, dtype=dtype)
    with torch.no_grad():
        for _ in range(warmup):
            _ = m(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = m(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ms_per_img = (time.perf_counter() - t0) / (iters * batch) * 1000.0
    fps = 1000.0 / max(ms_per_img, 1e-9)
    return ms_per_img, fps


def eval_checkpoint(
    exp_key: str,
    ckpt_path: Path,
    data_yaml: Path,
    eval_cache_dir: Path,
    device_str: str,
    split: str = "test",
    imgsz: int = 640,
    val_batch: int = 16,
    warmup: int = 20,
    iters: int = 50,
) -> Dict[str, object]:
    import torch
    from ultralytics import RTDETR

    has_cuda = torch.cuda.is_available() and device_str.lower() != "cpu"
    device = torch.device("cuda:0" if has_cuda else "cpu")
    val_dev = "0" if has_cuda else "cpu"

    det = RTDETR(str(ckpt_path))
    res = det.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        batch=val_batch,
        device=val_dev,
        project=str(eval_cache_dir),
        name=exp_key,
        exist_ok=True,
        verbose=False,
    )

    p_val = float(res.box.mp)
    r_val = float(res.box.mr)
    f1_val = (2.0 * p_val * r_val / (p_val + r_val)) if (p_val + r_val) > 0 else 0.0
    map50 = float(res.box.map50)
    map75 = float(res.box.map75)
    map50_95 = float(res.box.map)

    if len(res.box.all_ap):
        ap_bins = [float(res.box.all_ap[:, k].mean()) for k in range(10)]
    else:
        ap_bins = [0.0] * 10

    net = RTDETR(str(ckpt_path)).model
    net.fuse(verbose=False)
    params_m = sum(p.numel() for p in net.parameters()) / 1e6
    gflops = compute_gflops(net, imgsz=imgsz)
    size_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)

    fp16_b16_ms, fp16_b16_fps = bench_latency(net, device, batch=16, half=True, imgsz=imgsz, warmup=warmup, iters=iters)
    fp16_b1_ms, fp16_b1_fps = bench_latency(net, device, batch=1, half=True, imgsz=imgsz, warmup=warmup, iters=iters)
    fp32_b1_ms, fp32_b1_fps = bench_latency(net, device, batch=1, half=False, imgsz=imgsz, warmup=warmup, iters=iters)

    row: Dict[str, object] = {
        "Model": exp_key,
        "Params_M": params_m,
        "GFLOPs": gflops,
        "Size_MB": size_mb,
        "P": p_val,
        "R": r_val,
        "F1": f1_val,
        "mAP50": map50,
        "mAP75": map75,
        "mAP50_95": map50_95,
        "FP16_b16_ms": fp16_b16_ms,
        "FP16_b16_FPS": fp16_b16_fps,
        "FP16_b1_ms": fp16_b1_ms,
        "FP16_b1_FPS": fp16_b1_fps,
        "FP32_b1_ms": fp32_b1_ms,
        "FP32_b1_FPS": fp32_b1_fps,
    }
    for col, val in zip(IOU_BINS, ap_bins):
        row[col] = val

    print(
        f"[EVAL DONE] {exp_key:<32} | mAP50={map50:.4f} | mAP75={map75:.4f} | mAP50:95={map50_95:.4f} "
        f"| FP16_b16={fp16_b16_ms:.2f}ms | FP32_b1={fp32_b1_ms:.2f}ms",
        flush=True,
    )
    return row


def format_report(rows: List[Dict[str, object]], dataset: str, split: str) -> str:
    lines: List[str] = []

    # Table 1: Standard 11 columns
    lines.append(f"### 1. 标准 11 列评测结果（{dataset} {split}）")
    lines.append(
        "| 模型 | Params (M) | GFLOPs | P | R | F1 | mAP50 | mAP75 | mAP50:95 | FP16 b16 (ms / FPS) | FP32 b1 (ms / FPS) |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        lines.append(
            f"| {r['Model']} | {r['Params_M']:.2f} | {r['GFLOPs']:.2f} | {r['P']:.4f} | {r['R']:.4f} | "
            f"{r['F1']:.4f} | {r['mAP50']:.4f} | {r['mAP75']:.4f} | {r['mAP50_95']:.4f} | "
            f"{r['FP16_b16_ms']:.2f} / {r['FP16_b16_FPS']:.1f} | {r['FP32_b1_ms']:.2f} / {r['FP32_b1_FPS']:.1f} |"
        )
    lines.append("")

    # Table 2: Delta relative to 01_Baseline_R18 (or first available row)
    base = next((r for r in rows if str(r["Model"]).startswith("01_Baseline_R18")), rows[0])
    lines.append(f"### 2. 相对 {base['Model']} 的增益对比")
    lines.append(
        "| 模型 | ΔParams (M) | ΔGFLOPs | ΔP | ΔR | ΔF1 | ΔmAP50 | ΔmAP75 | ΔmAP50:95 | ΔFP16 FPS | ΔFP32 FPS |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        if r is base:
            lines.append(
                f"| {r['Model']} | {r['Params_M']:.2f} | {r['GFLOPs']:.2f} | {r['P']:.4f} | {r['R']:.4f} | "
                f"{r['F1']:.4f} | {r['mAP50']:.4f} | {r['mAP75']:.4f} | {r['mAP50_95']:.4f} | "
                f"{r['FP16_b16_FPS']:.1f} | {r['FP32_b1_FPS']:.1f} |"
            )
        else:
            dp = float(r["Params_M"]) - float(base["Params_M"])
            dg = float(r["GFLOPs"]) - float(base["GFLOPs"])
            d_p = (float(r["P"]) - float(base["P"])) * 100.0
            d_r = (float(r["R"]) - float(base["R"])) * 100.0
            d_f1 = (float(r["F1"]) - float(base["F1"])) * 100.0
            d_50 = (float(r["mAP50"]) - float(base["mAP50"])) * 100.0
            d_75 = (float(r["mAP75"]) - float(base["mAP75"])) * 100.0
            d_map = (float(r["mAP50_95"]) - float(base["mAP50_95"])) * 100.0
            d_fp16 = ((float(r["FP16_b16_FPS"]) / max(float(base["FP16_b16_FPS"]), 1e-6)) - 1.0) * 100.0
            d_fp32 = ((float(r["FP32_b1_FPS"]) / max(float(base["FP32_b1_FPS"]), 1e-6)) - 1.0) * 100.0
            lines.append(
                f"| {r['Model']} | {dp:+.2f} | {dg:+.2f} | {d_p:+.2f}% | {d_r:+.2f}% | {d_f1:+.2f}% | "
                f"{d_50:+.2f}% | {d_75:+.2f}% | {d_map:+.2f}% | {d_fp16:+.1f}% | {d_fp32:+.1f}% |"
            )
    lines.append("")

    # Table 3: Extended metrics & 10-bin IoU AP breakdown
    lines.append("### 3. 扩展指标与 IoU 0.50 -> 0.95 逐档 AP 细分")
    lines.append(
        "| 模型 | Size(MB) | FP16 b1 (ms/FPS) | AP50 | AP55 | AP60 | AP65 | AP70 | AP75 | AP80 | AP85 | AP90 | AP95 |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        ap_str = " | ".join(f"{float(r[col]):.4f}" for col in IOU_BINS)
        lines.append(
            f"| {r['Model']} | {r['Size_MB']:.1f} | {r['FP16_b1_ms']:.2f}/{r['FP16_b1_FPS']:.1f} | {ap_str} |"
        )
    return "\n".join(lines)


def save_outputs(rows: List[Dict[str, object]], summary_dir: Path, report_md: str) -> None:
    summary_dir.mkdir(parents=True, exist_ok=True)
    tsv_path = summary_dir / "summary_11cols.tsv"
    csv_path = summary_dir / "summary_detailed.csv"
    md_path = summary_dir / "summary_report.md"

    # 1. summary_11cols.tsv
    tsv_headers = [
        "模型",
        "Params (M)",
        "GFLOPs",
        "P",
        "R",
        "F1",
        "mAP50",
        "mAP75",
        "mAP50:95",
        "FP16 b16 (ms / FPS)",
        "FP32 b1 (ms / FPS)",
    ]
    with open(tsv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(tsv_headers)
        for r in rows:
            writer.writerow(
                [
                    r["Model"],
                    f"{r['Params_M']:.2f}",
                    f"{r['GFLOPs']:.2f}",
                    f"{r['P']:.4f}",
                    f"{r['R']:.4f}",
                    f"{r['F1']:.4f}",
                    f"{r['mAP50']:.4f}",
                    f"{r['mAP75']:.4f}",
                    f"{r['mAP50_95']:.4f}",
                    f"{r['FP16_b16_ms']:.2f} / {r['FP16_b16_FPS']:.1f}",
                    f"{r['FP32_b1_ms']:.2f} / {r['FP32_b1_FPS']:.1f}",
                ]
            )

    # 2. summary_detailed.csv
    detail_cols = [
        "Model",
        "Params_M",
        "GFLOPs",
        "Size_MB",
        "P",
        "R",
        "F1",
        "mAP50",
        "mAP75",
        "mAP50_95",
        "FP16_b16_ms",
        "FP16_b16_FPS",
        "FP16_b1_ms",
        "FP16_b1_FPS",
        "FP32_b1_ms",
        "FP32_b1_FPS",
        *IOU_BINS,
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(detail_cols)
        for r in rows:
            writer.writerow(
                [
                    r["Model"],
                    f"{r['Params_M']:.4f}",
                    f"{r['GFLOPs']:.3f}",
                    f"{r['Size_MB']:.2f}",
                    f"{r['P']:.6f}",
                    f"{r['R']:.6f}",
                    f"{r['F1']:.6f}",
                    f"{r['mAP50']:.6f}",
                    f"{r['mAP75']:.6f}",
                    f"{r['mAP50_95']:.6f}",
                    f"{r['FP16_b16_ms']:.3f}",
                    f"{r['FP16_b16_FPS']:.2f}",
                    f"{r['FP16_b1_ms']:.3f}",
                    f"{r['FP16_b1_FPS']:.2f}",
                    f"{r['FP32_b1_ms']:.3f}",
                    f"{r['FP32_b1_FPS']:.2f}",
                    *[f"{float(r[col]):.6f}" for col in IOU_BINS],
                ]
            )

    md_path.write_text(report_md + "\n", encoding="utf-8")
    print(f"\n[SAVED] `{tsv_path}`", flush=True)
    print(f"[SAVED] `{csv_path}`", flush=True)
    print(f"[SAVED] `{md_path}`", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-GPU Serial Evaluator for Exp31/Exp32 8-Experiment Ablation Suite")
    parser.add_argument("--dataset", type=str, default="DUT-Anti-UAV", choices=DATASETS)
    parser.add_argument("--data", type=str, default="", help="Optional custom dataset YAML override")
    parser.add_argument("--out-root", type=str, default="runs/repro_exp31_32_8exp")
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--device", type=str, default="0", help="Single GPU ID for serial jitter-free evaluation")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16, help="Validation batch size for mAP evaluation")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models", type=str, default="", help="Optional comma-separated subset of models")
    parser.add_argument("--bench-warmup", type=int, default=20)
    parser.add_argument("--bench-iters", type=int, default=50)
    args = parser.parse_args()

    if args.device.lower() != "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device).split(",")[0].strip()

    out_root = Path(args.out_root)
    if not out_root.is_absolute():
        out_root = (REPO_ROOT / out_root).resolve()

    data_yaml = resolve_abs_dataset_yaml(args.dataset, args.data, out_root=out_root)
    ds_dir = out_root / args.dataset
    eval_cache_dir = ds_dir / "_eval_cache"
    summary_dir = ds_dir / "_summary"

    selected = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models
        else list(EXP_SPECS.keys())
    )

    rows: List[Dict[str, object]] = []
    for exp_key in selected:
        run_name = exp_key if int(args.seed) == 0 else f"{exp_key}_seed{args.seed}"
        ckpt_path = ds_dir / run_name / "weights" / "best.pt"
        if not ckpt_path.is_file():
            print(f"[WARN] Missing `{ckpt_path}`, skipping {exp_key}.", flush=True)
            continue
        rows.append(
            eval_checkpoint(
                exp_key=run_name,
                ckpt_path=ckpt_path,
                data_yaml=data_yaml,
                eval_cache_dir=eval_cache_dir,
                device_str=args.device,
                split=args.split,
                imgsz=args.imgsz,
                val_batch=args.batch,
                warmup=args.bench_warmup,
                iters=args.bench_iters,
            )
        )

    if not rows:
        sys.exit(f"[ERROR] No `weights/best.pt` checkpoints found under `{ds_dir}`.")

    report_md = format_report(rows, args.dataset, args.split)
    print("\n" + report_md, flush=True)
    save_outputs(rows, summary_dir, report_md)
    print("\n--- TSV（标准 11 列，可直接复制到 Excel） ---", flush=True)
    print((summary_dir / "summary_11cols.tsv").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
