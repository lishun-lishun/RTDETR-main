#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-GPU Clean Serial Evaluation for all 9 models under `Final_Last_Model/DUT-Anti-UAV/`.
All evaluation summaries, caches, and reports are saved strictly under
`Final_Last_Model/DUT-Anti-UAV/_eval_summary/`.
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

REPO_ROOT = Path(__file__).resolve().parent.parent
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

import numpy as np
import torch

from RTDETR_Exp31_32_Ablation.train_8exp import resolve_abs_dataset_yaml
from ultralytics import RTDETR
from ultralytics.utils.torch_utils import get_flops

EXP_NAMES = [
    "01_Baseline_R18",
    "02_Baseline_HRNet",
    "03_Imp1_Exp32_HRNetRepStarFast",
    "04_Imp2_R18_NeckN55",
    "05_Imp3_R18_AmbiguityCost",
    "06_Imp1_Imp2_Exp32_NeckN55",
    "07_Imp1_Imp3_Exp32_AmbiguityCost",
    "08_Imp2_Imp3_R18_NeckN55_AmbiguityCost",
    "09_Final_Ours_Full_Exp32_NeckN55_AmbiguityCost",
]


def compute_exact_gflops(model: torch.nn.Module, imgsz: int = 640) -> float:
    """
    Compute exact GFLOPs via PyTorch `FlopCounterMode` (accurately covering both Conv2d
    and `LatentContextPyramid`'s `MultiheadAttention` in 04/06/08/09, matching the 21-model
    benchmark table: R18=58.08G, HRNet=77.40G, Exp32_N55=43.06-43.20G), with `get_flops` fallback.
    """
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
        return -1.0


def read_train_summary(name: str, mdir: Path) -> dict:
    csv_path = mdir / "results.csv"
    if not csv_path.is_file():
        return {
            "model": name,
            "epochs": "N/A",
            "best_epoch": "N/A",
            "val_best_mAP50": "N/A",
            "val_best_mAP50_95": "N/A",
            "val_last_mAP50_95": "N/A",
        }
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append({k.strip(): v.strip() for k, v in row.items() if k is not None})
    if not rows:
        return {
            "model": name,
            "epochs": 0,
            "best_epoch": "N/A",
            "val_best_mAP50": "N/A",
            "val_best_mAP50_95": "N/A",
            "val_last_mAP50_95": "N/A",
        }

    def _f(r, key_sub):
        for k, v in r.items():
            if key_sub in k:
                try:
                    return float(v)
                except ValueError:
                    return None
        return None

    best_idx, best_fit = 0, -1.0
    for i, r in enumerate(rows):
        v50 = _f(r, "mAP50(B)")
        if v50 is None:
            v50 = _f(r, "mAP50")
        v95 = _f(r, "mAP50-95")
        fit = (0.1 * (v50 or 0.0) + 0.9 * v95) if v95 is not None else None
        if fit is not None and fit > best_fit:
            best_fit = fit
            best_idx = i
    best_r, last_r = rows[best_idx], rows[-1]
    b50 = _f(best_r, "mAP50(B)")
    if b50 is None:
        b50 = _f(best_r, "mAP50")
    b95 = _f(best_r, "mAP50-95")
    l95 = _f(last_r, "mAP50-95")
    return {
        "model": name,
        "epochs": len(rows),
        "best_epoch": best_r.get("epoch", str(best_idx + 1)),
        "val_best_mAP50": f"{b50:.4f}" if b50 is not None else "N/A",
        "val_best_mAP50_95": f"{b95:.4f}" if b95 is not None else "N/A",
        "val_last_mAP50_95": f"{l95:.4f}" if l95 is not None else "N/A",
    }


def bench_speed(model, device, batch: int, half: bool, imgsz: int = 640, warmup: int = 20, iters: int = 50) -> dict:
    m = copy.deepcopy(model).eval().to(device)
    use_half = bool(half and device.type == "cuda")
    dtype = torch.float16 if use_half else torch.float32
    if use_half:
        m = m.half()
    x = torch.randn(batch, 3, imgsz, imgsz, device=device, dtype=dtype)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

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
        mean_ms = (time.perf_counter() - t0) * 1000.0 / (iters * batch)

    vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0

    del m, x
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"ms": round(mean_ms, 2), "fps": round(fps, 1), "vram_mb": round(vram_mb, 1)}


def eval_one(
    name: str,
    ckpt: Path,
    data_yaml: Path,
    val_cache_dir: Path,
    split: str = "test",
    imgsz: int = 640,
    val_batch: int = 16,
    warmup: int = 20,
    iters: int = 50,
) -> dict:
    # Lock CUDA runtime first so `val_device="0"` stays pinned to `CUDA_VISIBLE_DEVICES`
    has_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if has_cuda else "cpu")
    val_device = "0" if has_cuda else "cpu"

    print("=" * 76, flush=True)
    print(f"[EVAL] {name} -> {ckpt} (split={split})", flush=True)
    print("=" * 76, flush=True)

    det = RTDETR(str(ckpt))
    res = det.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        batch=val_batch,
        device=val_device,
        project=str(val_cache_dir),
        name=name,
        exist_ok=True,
        verbose=False,
    )

    p_val = float(res.box.mp)
    r_val = float(res.box.mr)
    f1_val = 2.0 * p_val * r_val / (p_val + r_val) if (p_val + r_val) > 0 else 0.0
    map50 = float(res.box.map50)
    map75 = float(res.box.map75)
    map50_95 = float(res.box.map)

    iou_aps = {}
    all_ap = getattr(res.box, "all_ap", None)
    if all_ap is not None and len(all_ap) > 0:
        ap_per_iou = np.asarray(all_ap, dtype=np.float64).mean(axis=0)
        if ap_per_iou.shape[0] == 10:
            for i, t in enumerate(range(50, 100, 5)):
                iou_aps[f"AP{t}"] = round(float(ap_per_iou[i]), 4)

    del det, res
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    net = RTDETR(str(ckpt)).model.eval()
    net.fuse(verbose=False)
    params_m = sum(p.numel() for p in net.parameters()) / 1e6
    layers = len(list(net.modules()))
    size_mb = ckpt.stat().st_size / (1024.0 * 1024.0)
    gflops = compute_exact_gflops(net, imgsz=imgsz)

    sp16_b16 = bench_speed(net, device, batch=16, half=True, imgsz=imgsz, warmup=warmup, iters=iters)
    sp16_b1 = bench_speed(net, device, batch=1, half=True, imgsz=imgsz, warmup=warmup, iters=iters)
    sp32_b1 = bench_speed(net, device, batch=1, half=False, imgsz=imgsz, warmup=warmup, iters=iters)

    del net
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model": name,
        "ckpt": str(ckpt),
        "size_mb": round(size_mb, 2),
        "layers": layers,
        "params_m": round(params_m, 2),
        "gflops": round(gflops, 2),
        "P": round(p_val, 4),
        "R": round(r_val, 4),
        "F1": round(f1_val, 4),
        "mAP50": round(map50, 4),
        "mAP75": round(map75, 4),
        "mAP50_95": round(map50_95, 4),
        "fp16_b16_ms": sp16_b16["ms"],
        "fp16_b16_fps": sp16_b16["fps"],
        "fp16_b16_vram_mb": sp16_b16["vram_mb"],
        "fp16_b1_ms": sp16_b1["ms"],
        "fp16_b1_fps": sp16_b1["fps"],
        "fp32_b1_ms": sp32_b1["ms"],
        "fp32_b1_fps": sp32_b1["fps"],
        "fp32_b1_vram_mb": sp32_b1["vram_mb"],
        **iou_aps,
    }


def format_md_section(title: str, headers: list[str], rows: list[list]) -> str:
    lines = [
        f"### {title}",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("original", "hrnet_factorial"), default="original")
    parser.add_argument("--seed", type=int, default=0, help="Training seed directory for hrnet_factorial")
    parser.add_argument("--dataset", type=str, default="DUT-Anti-UAV")
    parser.add_argument("--data", type=str, default="dataset/DUT-Anti-UAV.yaml")
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    base_dir = (REPO_ROOT / "Final_Last_Model" / args.dataset).resolve()
    out_dir = base_dir / "_eval_summary"
    names = EXP_NAMES
    if args.suite == "hrnet_factorial":
        from Final_Last_Model_Suite.hrnet_factorial import FACTORS, comparison_rows, output_dir

        names = list(FACTORS)
        base_dir = output_dir(args.dataset, args.seed)
        out_dir = base_dir / f"_eval_{args.split}"
    val_cache_dir = out_dir / "_val_runs"
    out_dir.mkdir(parents=True, exist_ok=True)

    custom = args.data.strip()
    if custom and not (Path(custom).is_file() or (REPO_ROOT / custom).is_file()):
        custom = ""
    data_yaml = resolve_abs_dataset_yaml(args.dataset, custom_data=custom, out_root=out_dir)

    train_rows = [read_train_summary(n, base_dir / n) for n in names]
    results = []
    for name in names:
        cache = out_dir / f"{name}.json"
        if args.suite == "original" and cache.exists() and not args.force:
            results.append(json.loads(cache.read_text(encoding="utf-8")))
            continue
        ckpt = base_dir / name / "weights" / "best.pt"
        if not ckpt.exists() and args.suite == "hrnet_factorial":
            print(f"[SKIP] Missing best.pt for {name}", flush=True)
            continue
        if not ckpt.exists():
            alt = base_dir / name / "weights" / "last.pt"
            ckpt = alt if alt.exists() else None
        if ckpt is None:
            print(f"[SKIP] Missing checkpoint for {name}", flush=True)
            continue
        rec = eval_one(
            name,
            ckpt,
            data_yaml,
            val_cache_dir=val_cache_dir,
            split=args.split,
            imgsz=args.imgsz,
            val_batch=args.batch,
            warmup=args.warmup,
            iters=args.iters,
        )
        cache.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        results.append(rec)

    if not results:
        raise SystemExit(f"No models evaluated under `{base_dir}`.")

    md_blocks = []
    htr = ["模型", "训练总轮数", "最佳 Epoch", "Val Best mAP50", "Val Best mAP50:95", "Val Last mAP50:95"]
    md_blocks.append(
        format_md_section(
            "0. 训练日志收敛摘要（results.csv）",
            htr,
            [
                [
                    r["model"],
                    r["epochs"],
                    r["best_epoch"],
                    r["val_best_mAP50"],
                    r["val_best_mAP50_95"],
                    r["val_last_mAP50_95"],
                ]
                for r in train_rows
            ],
        )
    )

    h11 = [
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
    rows11 = [
        [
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
        for r in results
    ]
    md_blocks.append(format_md_section(f"1. 标准 11 列测试集结果（{args.dataset} {args.split}）", h11, rows11))

    reference = "02_Baseline_HRNet" if args.suite == "hrnet_factorial" else "01_Baseline_R18"
    base = next((r for r in results if r["model"] == reference), results[0])
    hd = [
        "模型",
        "ΔParams (M)",
        "ΔGFLOPs",
        "ΔP",
        "ΔR",
        "ΔF1",
        "ΔmAP50",
        "ΔmAP75",
        "ΔmAP50:95",
        "ΔFP16 FPS",
        "ΔFP32 FPS",
    ]
    rows_d = []
    for r in results:
        if r["model"] == base["model"]:
            rows_d.append(
                [
                    r["model"],
                    f"{r['params_m']:.2f}",
                    f"{r['gflops']:.2f}",
                    f"{r['P']:.4f}",
                    f"{r['R']:.4f}",
                    f"{r['F1']:.4f}",
                    f"{r['mAP50']:.4f}",
                    f"{r['mAP75']:.4f}",
                    f"{r['mAP50_95']:.4f}",
                    f"{r['fp16_b16_fps']:.1f}",
                    f"{r['fp32_b1_fps']:.1f}",
                ]
            )
        else:
            fp16_delta = ((r["fp16_b16_fps"] / max(base["fp16_b16_fps"], 1e-9)) - 1.0) * 100.0
            fp32_delta = ((r["fp32_b1_fps"] / max(base["fp32_b1_fps"], 1e-9)) - 1.0) * 100.0
            rows_d.append(
                [
                    r["model"],
                    f"{r['params_m'] - base['params_m']:+.2f}",
                    f"{r['gflops'] - base['gflops']:+.2f}",
                    f"{(r['P'] - base['P']) * 100:+.2f}%",
                    f"{(r['R'] - base['R']) * 100:+.2f}%",
                    f"{(r['F1'] - base['F1']) * 100:+.2f}%",
                    f"{(r['mAP50'] - base['mAP50']) * 100:+.2f}%",
                    f"{(r['mAP75'] - base['mAP75']) * 100:+.2f}%",
                    f"{(r['mAP50_95'] - base['mAP50_95']) * 100:+.2f}%",
                    f"{fp16_delta:+.1f}%",
                    f"{fp32_delta:+.1f}%",
                ]
            )
    md_blocks.append(format_md_section(f"2. 相对 {base['model']} 的增益对比", hd, rows_d))

    if "AP50" in results[0]:
        ranked = sorted(results, key=lambda x: x["mAP50_95"], reverse=True)
        h_iou = ["Rank", "模型", "Params(M)", "FP16 b1 (ms/FPS)"] + [f"AP{t}" for t in range(50, 100, 5)] + ["mAP50:95"]
        rows_iou = [
            [i + 1, r["model"], f"{r['params_m']:.2f}", f"{r['fp16_b1_ms']:.2f}/{r['fp16_b1_fps']:.1f}"]
            + [f"{r.get(f'AP{t}', 0.0):.4f}" for t in range(50, 100, 5)]
            + [f"{r['mAP50_95']:.4f}"]
            for i, r in enumerate(ranked)
        ]
        md_blocks.append(format_md_section("3. 按 mAP50:95 排名与 IoU 0.50 -> 0.95 逐档 AP 细分", h_iou, rows_iou))

    if args.suite == "hrnet_factorial":
        md_blocks.append(format_md_section(
            "4. 相对每项指标最强对照的差值（百分点）",
            ["模型", "比较对象", "ΔAP50", "ΔAP75", "ΔAP50:95", "结论"],
            comparison_rows(results, train_rows),
        ))
    md_report = "\n\n".join(md_blocks) + "\n"
    print("\n" + md_report, flush=True)

    print("--- TSV（标准 11 列，可直接复制到 Excel） ---")
    print("\t".join(h11))
    for row in rows11:
        print("\t".join(str(x) for x in row))

    (out_dir / "summary_report.md").write_text(md_report, encoding="utf-8")
    (out_dir / "summary.json").write_text(
        json.dumps({"train": train_rows, (args.split if args.suite == "hrnet_factorial" else "test"): results},
                   ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with open(out_dir / "summary_11cols.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(h11)
        w.writerows(rows11)
    with open(out_dir / "summary_detailed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"\n[SAVED] {out_dir}/summary_report.md | summary_11cols.tsv | summary_detailed.csv | summary.json", flush=True)


if __name__ == "__main__":
    main()
