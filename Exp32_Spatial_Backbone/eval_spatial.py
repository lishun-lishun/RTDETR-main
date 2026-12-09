#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Idle Single-GPU Unified Evaluation for `Exp32_Spatial_Backbone` (`split=test`, `imgsz=640`, `batch=8`):
  - Outputs standard 11-column metrics (`Params (M) | GFLOPs | P | R | F1 | mAP50 | mAP75 | mAP50:95 | FP16 b16 | FP32 b1`),
    gain comparison table, and IoU `AP50 -> AP95` per-threshold breakdown.
  - Saves `summary_11cols.tsv`, `summary_detailed.csv`, `summary.json`, and `summary_report.md` under
    `Final_Exp32_Spatial_Backbone/DUT-Anti-UAV/_eval_summary/`.
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
for _fb in (
    str(REPO_ROOT),
    str(REPO_ROOT / ".pypkg"),
    r"E:\envs\my_env\Lib\site-packages",
    r"E:\envs\isaaclab\Lib\site-packages",
    r"E:\envs\RareCLIP\Lib\site-packages",
):
    if os.path.isdir(_fb) and _fb not in sys.path:
        sys.path.append(_fb)
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np
import torch

import Exp32_Spatial_Backbone  # noqa: F401
from prepare_configs import NAMES
from RTDETR_Exp31_32_Ablation.train_8exp import resolve_abs_dataset_yaml
from ultralytics import RTDETR
from ultralytics.utils.torch_utils import get_flops

ORDERED_RUNS = [
    "B0_Native_Exp32",
    "B1_SIPT_Haar72",
    "B2_SIPT_Phase72",
    "B3_Learned108_Control",
    "B4_SPS_Stem",
    "B5_SPRD_Stem2",
    "B6_SPRD_P2P3_Fusion",
    "B9_SPRD_Transition1",
    "B7_SIPT_SPS",
    "B8_SIPT_SPRD",
]


def compute_exact_gflops(model: torch.nn.Module, imgsz: int = 640) -> float:
    try:
        from torch.utils.flop_counter import FlopCounterMode

        m_cpu = copy.deepcopy(model).cpu().float().eval()
        x = torch.zeros((1, 3, imgsz, imgsz), dtype=torch.float32)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            _ = m_cpu(x)
        gf = float(fc.get_total_flops()) / 1e9
        if gf > 0.0:
            return gf
    except Exception:
        pass
    try:
        return float(get_flops(copy.deepcopy(model).cpu().float().eval(), imgsz=imgsz))
    except Exception:
        return 0.0


def parse_results_csv(run_dir: Path) -> dict:
    csv_path = run_dir / "results.csv"
    out = {
        "total_epochs": 0,
        "best_epoch": 0,
        "val_best_map50": 0.0,
        "val_best_map50_95": 0.0,
        "val_last_map50_95": 0.0,
    }
    if not csv_path.is_file():
        return out
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return out
    cleaned = [{k.strip(): v.strip() for k, v in r.items() if k is not None} for r in rows]
    out["total_epochs"] = len(cleaned)

    def get_col(row, candidates):
        for c in candidates:
            if c in row and row[c] != "":
                return float(row[c])
        return 0.0

    best_idx = 0
    best_score = -1.0
    for i, r in enumerate(cleaned):
        m50 = get_col(r, ["metrics/mAP50(B)", "metrics/mAP50"])
        m5095 = get_col(r, ["metrics/mAP50-95(B)", "metrics/mAP50-95"])
        score = 0.1 * m50 + 0.9 * m5095
        if score > best_score:
            best_score = score
            best_idx = i

    best_row = cleaned[best_idx]
    last_row = cleaned[-1]
    out["best_epoch"] = int(float(best_row.get("epoch", best_idx + 1)))
    out["val_best_map50"] = get_col(best_row, ["metrics/mAP50(B)", "metrics/mAP50"])
    out["val_best_map50_95"] = get_col(best_row, ["metrics/mAP50-95(B)", "metrics/mAP50-95"])
    out["val_last_map50_95"] = get_col(last_row, ["metrics/mAP50-95(B)", "metrics/mAP50-95"])
    return out


def benchmark_speed(
    fused_model: torch.nn.Module,
    device: torch.device,
    imgsz: int,
    batch: int,
    fp16: bool,
    warmup: int = 25,
    iters: int = 60,
) -> tuple[float, float]:
    use_half = bool(fp16 and device.type == "cuda")
    m = copy.deepcopy(fused_model).to(device).eval()
    if use_half:
        m = m.half()
    else:
        m = m.float()
    dtype = torch.float16 if use_half else torch.float32
    x = torch.randn((batch, 3, imgsz, imgsz), device=device, dtype=dtype)

    with torch.inference_mode():
        for _ in range(warmup):
            _ = m(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = m(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ms_per_img = (time.perf_counter() - t0) * 1000.0 / (iters * batch)

    fps = 1000.0 / ms_per_img if ms_per_img > 0 else 0.0
    del m, x
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ms_per_img, fps


def format_delta_table(results: list[dict], base_idx: int) -> str:
    base = results[base_idx]
    lines = [
        f"### 2. 相对 {base['model']} 的对比",
        "| 模型 | ΔParams (M) | ΔGFLOPs | ΔP | ΔR | ΔF1 | ΔmAP50 | ΔmAP75 | ΔmAP50:95 | ΔFP16 FPS | ΔFP32 FPS |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for i, r in enumerate(results):
        if i == base_idx:
            lines.append(
                f"| {r['model']} | {r['params_m']:.2f} | {r['gflops']:.2f} | "
                f"{r['P']:.4f} | {r['R']:.4f} | {r['F1']:.4f} | "
                f"{r['mAP50']:.4f} | {r['mAP75']:.4f} | {r['mAP50_95']:.4f} | "
                f"{r['fp16_b16_fps']:.1f} | {r['fp32_b1_fps']:.1f} |"
            )
        else:
            df16 = (r["fp16_b16_fps"] - base["fp16_b16_fps"]) / max(base["fp16_b16_fps"], 1e-6) * 100.0
            df32 = (r["fp32_b1_fps"] - base["fp32_b1_fps"]) / max(base["fp32_b1_fps"], 1e-6) * 100.0
            lines.append(
                f"| {r['model']} | {r['params_m']-base['params_m']:+.2f} | {r['gflops']-base['gflops']:+.2f} | "
                f"{(r['P']-base['P'])*100:+.2f}% | {(r['R']-base['R'])*100:+.2f}% | {(r['F1']-base['F1'])*100:+.2f}% | "
                f"{(r['mAP50']-base['mAP50'])*100:+.2f}% | {(r['mAP75']-base['mAP75'])*100:+.2f}% | {(r['mAP50_95']-base['mAP50_95'])*100:+.2f}% | "
                f"{df16:+.1f}% | {df32:+.1f}% |"
            )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, default="DUT-Anti-UAV")
    p.add_argument("--base-dir", type=str, default="Final_Exp32_Spatial_Backbone/DUT-Anti-UAV")
    p.add_argument(
        "--ref-dir",
        type=str,
        default="Final_NewBackbone_Imp1/DUT-Anti-UAV",
        help="Optional directory containing `03_Ref_Exp32_NativeNeck` / `01_Baseline_R18` / `02_Baseline_HRNet` for direct comparison",
    )
    p.add_argument("--data", type=str, default="dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--split", choices=("test", "val"), default="test")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=0 if os.name == "nt" else 4)
    p.add_argument("--warmup", type=int, default=25)
    p.add_argument("--iters", type=int, default=60)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    base_dir = Path(args.base_dir)
    if not base_dir.is_absolute():
        base_dir = (REPO_ROOT / base_dir).resolve()
    out_dir = base_dir / "_eval_summary"
    val_cache_dir = out_dir / "_val_runs"
    out_dir.mkdir(parents=True, exist_ok=True)

    has_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if has_cuda else "cpu")
    val_device = "0" if has_cuda else "cpu"

    custom = (args.data or "").strip()
    if custom and not (Path(custom).is_file() or (REPO_ROOT / custom).is_file()):
        custom = ""
    eval_yaml = resolve_abs_dataset_yaml(args.dataset, custom_data=custom, out_root=out_dir)

    candidates: list[tuple[str, Path]] = []
    if args.ref_dir:
        ref_root = Path(args.ref_dir) if Path(args.ref_dir).is_absolute() else (REPO_ROOT / args.ref_dir).resolve()
        for ref_name in ("01_Baseline_R18", "02_Baseline_HRNet", "03_Ref_Exp32_NativeNeck"):
            if (ref_root / ref_name / "weights" / "best.pt").is_file() and not (base_dir / ref_name / "weights" / "best.pt").is_file():
                candidates.append((ref_name, ref_root / ref_name))

    seen = {n for n, _ in candidates}
    for name in ORDERED_RUNS:
        if (base_dir / name / "weights" / "best.pt").is_file() and name not in seen:
            candidates.append((name, base_dir / name))
            seen.add(name)
        elif (base_dir / f"{name}_seed0" / "weights" / "best.pt").is_file() and name not in seen:
            candidates.append((name, base_dir / f"{name}_seed0"))
            seen.add(name)

    # Also discover any additional custom subdirectories with weights/best.pt under base_dir
    if base_dir.is_dir():
        for sub in sorted(base_dir.iterdir()):
            if sub.is_dir() and not sub.name.startswith("_") and (sub / "weights" / "best.pt").is_file() and sub.name not in seen:
                candidates.append((sub.name, sub))
                seen.add(sub.name)

    results = []
    for name, run_dir in candidates:
        cache_json = out_dir / f"{name}.json"
        if cache_json.is_file() and not args.force:
            results.append(json.loads(cache_json.read_text(encoding="utf-8")))
            continue

        weights = run_dir / "weights" / "best.pt"
        train_info = parse_results_csv(run_dir)
        size_mb = weights.stat().st_size / (1024.0 * 1024.0)
        print(f"\n[EVAL] {name} | weights={weights} ({size_mb:.2f} MB) | split={args.split} | batch={args.batch}", flush=True)

        det = RTDETR(str(weights))
        metrics = det.val(
            data=str(eval_yaml),
            split=args.split,
            imgsz=args.imgsz,
            batch=args.batch,
            device=val_device,
            workers=args.workers,
            project=str(val_cache_dir),
            name=name,
            exist_ok=True,
            plots=False,
            save_json=False,
            verbose=False,
        )

        p_val = float(metrics.box.mp)
        r_val = float(metrics.box.mr)
        f1 = (2.0 * p_val * r_val / (p_val + r_val)) if (p_val + r_val) > 0 else 0.0
        map50 = float(metrics.box.map50)
        map75 = float(metrics.box.map75)
        map50_95 = float(metrics.box.map)
        all_ap = np.asarray(metrics.box.all_ap)
        ap_per_iou = all_ap.mean(axis=0).tolist() if all_ap.ndim == 2 and len(all_ap) > 0 else [0.0] * 10
        if len(ap_per_iou) != 10:
            ap_per_iou = [0.0] * 10

        del det, metrics
        gc.collect()
        if has_cuda:
            torch.cuda.empty_cache()

        net = RTDETR(str(weights)).model.eval()
        net.fuse(verbose=False)
        params_m = sum(param.numel() for param in net.parameters()) / 1e6

        fp16_b16_ms, fp16_b16_fps = benchmark_speed(
            net, device, imgsz=args.imgsz, batch=16, fp16=True, warmup=args.warmup, iters=args.iters
        )
        fp16_b1_ms, fp16_b1_fps = benchmark_speed(
            net, device, imgsz=args.imgsz, batch=1, fp16=True, warmup=args.warmup, iters=args.iters
        )
        fp32_b1_ms, fp32_b1_fps = benchmark_speed(
            net, device, imgsz=args.imgsz, batch=1, fp16=False, warmup=args.warmup, iters=args.iters
        )
        gflops = compute_exact_gflops(net, imgsz=args.imgsz)

        del net
        gc.collect()
        if has_cuda:
            torch.cuda.empty_cache()

        rec = {
            "model": name,
            "run_dir": str(run_dir),
            "size_mb": round(size_mb, 2),
            **train_info,
            "params_m": round(params_m, 4),
            "gflops": round(gflops, 4),
            "P": round(p_val, 4),
            "R": round(r_val, 4),
            "F1": round(f1, 4),
            "mAP50": round(map50, 4),
            "mAP75": round(map75, 4),
            "mAP50_95": round(map50_95, 4),
            "ap_iou": [round(float(v), 4) for v in ap_per_iou],
            "fp16_b16_ms": round(fp16_b16_ms, 2),
            "fp16_b16_fps": round(fp16_b16_fps, 1),
            "fp16_b1_ms": round(fp16_b1_ms, 2),
            "fp16_b1_fps": round(fp16_b1_fps, 1),
            "fp32_b1_ms": round(fp32_b1_ms, 2),
            "fp32_b1_fps": round(fp32_b1_fps, 1),
        }
        cache_json.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        results.append(rec)

    if not results:
        raise SystemExit(f"[ERROR] No completed models with `weights/best.pt` found under `{base_dir}`.")

    sections = []
    sec0 = [
        "### 0. 训练日志收敛摘要（results.csv）",
        "| 模型 | 训练总轮数 | 最佳 Epoch | Val Best mAP50 | Val Best mAP50:95 | Val Last mAP50:95 | 权重体积(MB) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        sec0.append(
            f"| {r['model']} | {r['total_epochs']} | {r['best_epoch']} | "
            f"{r['val_best_map50']:.4f} | {r['val_best_map50_95']:.4f} | {r['val_last_map50_95']:.4f} | {r['size_mb']:.2f} |"
        )
    sections.append("\n".join(sec0))

    sec1 = [
        f"### 1. 标准 11 列测试集结果（{args.dataset} {args.split}）",
        "| 模型 | Params (M) | GFLOPs | P | R | F1 | mAP50 | mAP75 | mAP50:95 | FP16 b16 (ms / FPS) | FP32 b1 (ms / FPS) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        sec1.append(
            f"| {r['model']} | {r['params_m']:.2f} | {r['gflops']:.2f} | "
            f"{r['P']:.4f} | {r['R']:.4f} | {r['F1']:.4f} | "
            f"{r['mAP50']:.4f} | {r['mAP75']:.4f} | {r['mAP50_95']:.4f} | "
            f"{r['fp16_b16_ms']:.2f} / {r['fp16_b16_fps']:.1f} | {r['fp32_b1_ms']:.2f} / {r['fp32_b1_fps']:.1f} |"
        )
    sections.append("\n".join(sec1))

    ref_idx = next(
        (
            i
            for i, r in enumerate(results)
            if r["model"] in ("03_Ref_Exp32_NativeNeck", "B0_Native_Exp32", "01_Baseline_R18")
        ),
        0,
    )
    sections.append(format_delta_table(results, ref_idx))

    ranked = sorted(results, key=lambda x: x["mAP50_95"], reverse=True)
    sec3 = [
        "### 3. 按 mAP50:95 排名与 IoU 0.50 -> 0.95 逐档 AP 细分",
        "| Rank | 模型 | Params(M) | FP16 b1 (ms/FPS) | AP50 | AP55 | AP60 | AP65 | AP70 | AP75 | AP80 | AP85 | AP90 | AP95 | mAP50:95 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, r in enumerate(ranked, 1):
        aps = " | ".join(f"{v:.4f}" for v in r["ap_iou"])
        sec3.append(
            f"| {rank} | {r['model']} | {r['params_m']:.2f} | "
            f"{r['fp16_b1_ms']:.2f}/{r['fp16_b1_fps']:.1f} | {aps} | {r['mAP50_95']:.4f} |"
        )
    sections.append("\n".join(sec3))

    md_report = "\n\n".join(sections) + "\n"
    print("\n" + md_report, flush=True)

    tsv_path = out_dir / "summary_11cols.tsv"
    csv_path = out_dir / "summary_detailed.csv"
    json_path = out_dir / "summary.json"
    md_path = out_dir / "summary_report.md"

    header_11 = [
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
    print("--- TSV（标准 11 列，可直接复制到 Excel） ---", flush=True)
    print("\t".join(header_11), flush=True)
    with open(tsv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(header_11)
        for r in results:
            row = [
                r["model"],
                f"{r['params_m']:.2f}",
                f"{r['gflops']:.2f}",
                f"{r['P']:.4f}",
                f"{r['R']:.4f}",
                f"{r['F1']:.4f}",
                f"{r['mAP50']:.4f}",
                f"{r['mAP75']:.4f}",
                f"{r['mAP50_95']:.4f}",
                f"{r['fp16_b16_ms']:.2f} / {r['fp16_b16_fps']:.1f}",
                f"{r['fp32_b1_ms']:.2f} / {r['fp32_b1_fps']:.1f}",
            ]
            w.writerow(row)
            print("\t".join(row), flush=True)

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "model",
            "size_mb",
            "total_epochs",
            "best_epoch",
            "val_best_map50",
            "val_best_map50_95",
            "val_last_map50_95",
            "params_m",
            "gflops",
            "P",
            "R",
            "F1",
            "mAP50",
            "mAP75",
            "mAP50_95",
            "fp16_b16_ms",
            "fp16_b16_fps",
            "fp16_b1_ms",
            "fp16_b1_fps",
            "fp32_b1_ms",
            "fp32_b1_fps",
        ] + [f"AP{50 + 5 * i}" for i in range(10)]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in results:
            row = {k: r[k] for k in fieldnames if k in r}
            for i in range(10):
                row[f"AP{50 + 5 * i}"] = r["ap_iou"][i]
            w.writerow(row)

    md_path.write_text(md_report, encoding="utf-8")
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SAVED] {tsv_path} | {csv_path} | {json_path} | {md_path}", flush=True)


if __name__ == "__main__":
    main()
