#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-GPU Unified Serial Evaluator for `RTDETR_Imp3_DRCQR`:
  Default input root: `Final_Lishun_muchuan_model/<Dataset>/`
  Reuses `eval_checkpoint` from `RTDETR_Exp31_32_Ablation/eval_8exp.py` so `net.fuse()`,
  `Params (M)`, `GFLOPs`, `mAP`, `AP50..AP95`, `FP16 b16`, and `FP32 b1` protocols are 100% identical
  to the 21-model benchmark tables.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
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
for _fb in (
    r"E:\envs\my_env\Lib\site-packages",
    r"E:\envs\isaaclab\Lib\site-packages",
    r"E:\envs\RareCLIP\Lib\site-packages",
):
    if os.path.isdir(_fb) and _fb not in sys.path:
        sys.path.append(_fb)

from RTDETR_Exp31_32_Ablation.eval_8exp import IOU_BINS, eval_checkpoint
from RTDETR_Exp31_32_Ablation.train_8exp import resolve_abs_dataset_yaml
from RTDETR_Imp3_DRCQR.train_drcqr import DATASETS, MODEL_REGISTRY, resolve_effective_device


def main() -> None:
    p = argparse.ArgumentParser(description="Single-GPU Fused Evaluator for DR-CQR Models")
    p.add_argument("--dataset", type=str, default="DUT-Anti-UAV", choices=DATASETS)
    p.add_argument("--data", type=str, default="")
    p.add_argument("--save-root", type=str, default="Final_Lishun_muchuan_model")
    p.add_argument("--split", choices=("test", "val"), default="test")
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--models", type=str, default="", help="Optional comma-separated subset of model names")
    p.add_argument("--bench-warmup", type=int, default=20)
    p.add_argument("--bench-iters", type=int, default=50)
    args = p.parse_args()

    eff_dev = resolve_effective_device(args.device)
    if eff_dev.lower() != "cpu" and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = eff_dev

    save_root = Path(args.save_root)
    if not save_root.is_absolute():
        save_root = (REPO_ROOT / save_root).resolve()
    ds_dir = save_root / args.dataset
    if not ds_dir.is_dir():
        sys.exit(f"[ERROR] Dataset directory not found: {ds_dir}")

    data_yaml = resolve_abs_dataset_yaml(args.dataset, args.data, out_root=save_root)
    summary_dir = ds_dir / "_summary"
    eval_cache = summary_dir / "_val_cache"
    summary_dir.mkdir(parents=True, exist_ok=True)

    if args.models:
        candidates = [m.strip() for m in args.models.split(",") if m.strip()]
    else:
        ordered = list(MODEL_REGISTRY.keys())
        extra_dirs = sorted(
            [d.name for d in ds_dir.iterdir() if d.is_dir() and not d.name.startswith("_") and d.name not in ordered]
        )
        candidates = ordered + extra_dirs

    rows: List[Dict[str, object]] = []
    for m_key in candidates:
        run_name = m_key if int(args.seed) == 0 else f"{m_key}_seed{args.seed}"
        ckpt = ds_dir / run_name / "weights" / "best.pt"
        if not ckpt.is_file():
            ckpt_alt = ds_dir / m_key / "weights" / "best.pt"
            if ckpt_alt.is_file():
                ckpt = ckpt_alt
                run_name = m_key
            else:
                continue
        print(f"[EVAL] {run_name} -> `{ckpt}` (split={args.split}, device={eff_dev})", flush=True)
        row = eval_checkpoint(
            exp_key=run_name,
            ckpt_path=ckpt,
            data_yaml=data_yaml,
            eval_cache_dir=eval_cache,
            device_str=eff_dev,
            split=args.split,
            imgsz=args.imgsz,
            val_batch=args.batch,
            warmup=args.bench_warmup,
            iters=args.bench_iters,
        )
        rows.append(row)

    if not rows:
        sys.exit(f"[ERROR] No `weights/best.pt` checkpoints found under `{ds_dir}`.")

    md_lines = [
        f"### 1. 标准 11 列测试集结果（`{args.dataset} {args.split}`）",
        "| 模型 | Params (M) | GFLOPs | P | R | F1 | mAP50 | mAP75 | mAP50:95 | FP16 b16 (ms / FPS) | FP32 b1 (ms / FPS) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['Model']} | {r['Params_M']:.2f} | {r['GFLOPs']:.2f} | {r['P']:.4f} | {r['R']:.4f} | "
            f"{r['F1']:.4f} | {r['mAP50']:.4f} | {r['mAP75']:.4f} | {r['mAP50_95']:.4f} | "
            f"{r['FP16_b16_ms']:.2f} / {r['FP16_b16_FPS']:.1f} | {r['FP32_b1_ms']:.2f} / {r['FP32_b1_FPS']:.1f} |"
        )

    ranked = sorted(rows, key=lambda x: float(x["mAP50_95"]), reverse=True)
    md_lines.extend(
        [
            "",
            "### 2. 按 `mAP50:95` 排名与 IoU `0.50 -> 0.95` 逐档 AP 细分",
            "| Rank | 模型 | Params(M) | FP16 b1 (ms/FPS) | " + " | ".join(IOU_BINS) + " | mAP50:95 |",
            "| --- | --- | --- | --- | " + " | ".join(["---"] * len(IOU_BINS)) + " | --- |",
        ]
    )
    for idx, r in enumerate(ranked, start=1):
        ap_cells = " | ".join(f"{float(r[b]):.4f}" for b in IOU_BINS)
        md_lines.append(
            f"| {idx} | {r['Model']} | {r['Params_M']:.2f} | {r['FP16_b1_ms']:.2f}/{r['FP16_b1_FPS']:.1f} | "
            f"{ap_cells} | {r['mAP50_95']:.4f} |"
        )

    report_text = "\n".join(md_lines) + "\n"
    print("\n" + report_text, flush=True)

    md_file = summary_dir / f"summary_report_{args.split}.md"
    csv_file = summary_dir / f"summary_detailed_{args.split}.csv"
    md_file.write_text(report_text, encoding="utf-8")
    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[SAVED] Markdown report: `{md_file}`\n[SAVED] Detailed CSV:    `{csv_file}`", flush=True)


if __name__ == "__main__":
    main()
