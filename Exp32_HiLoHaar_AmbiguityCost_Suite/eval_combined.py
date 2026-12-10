#!/usr/bin/env python3
"""Single-GPU clean evaluation comparing 09_Full_Exp32_HiLoHaar_AmbiguityCost (and optional 05b/07b)
against 01_Baseline_R18, 02_Baseline_HRNet, 03_Imp1, 04_Imp2, 06_Imp1_Imp2, 08_Full_Exp32_All.
"""
import argparse
import copy
import csv
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
for _fb in (
    str(REPO_ROOT),
    str(REPO_ROOT / ".pypkg"),
    r"E:\envs\isaaclab\Lib\site-packages",
    r"E:\envs\RareCLIP\Lib\site-packages",
):
    if os.path.isdir(_fb) and _fb not in sys.path:
        sys.path.append(_fb)
os.chdir(REPO_ROOT)

from ultralytics import RTDETR
from ultralytics.utils.torch_utils import get_flops

EXP_ORDER = [
    "01_Baseline_R18",
    "02_Baseline_HRNet",
    "03_Imp1_Exp32_Backbone",
    "04_Imp2_HRNet_HiLoHaar",
    "05b_Imp3_HRNet_AmbiguityCost",
    "06_Imp1_Imp2_Exp32_HiLoHaar",
    "07b_Imp1_Imp3_Exp32_AmbiguityCost",
    "08_Full_Exp32_All",
    "09_Full_Exp32_HiLoHaar_AmbiguityCost",
]


def parse_results_csv(run_dir: Path) -> dict:
    csv_path = run_dir / "results.csv"
    out = {"total_epochs": 0, "best_epoch": 0, "val_best_map50": 0.0, "val_best_map50_95": 0.0, "val_last_map50_95": 0.0}
    if not csv_path.exists():
        return out
    rows = list(csv.DictReader(open(csv_path, "r", encoding="utf-8")))
    if not rows:
        return out
    cleaned = [{k.strip(): v.strip() for k, v in r.items() if k is not None} for r in rows]
    out["total_epochs"] = len(cleaned)
    get_c = lambda r, ks: next((float(r[k]) for k in ks if k in r and r[k] != ""), 0.0)
    best_i = max(range(len(cleaned)), key=lambda i: 0.1 * get_c(cleaned[i], ["metrics/mAP50(B)", "metrics/mAP50"]) + 0.9 * get_c(cleaned[i], ["metrics/mAP50-95(B)", "metrics/mAP50-95"]))
    out["best_epoch"] = int(float(cleaned[best_i].get("epoch", best_i + 1)))
    out["val_best_map50"] = get_c(cleaned[best_i], ["metrics/mAP50(B)", "metrics/mAP50"])
    out["val_best_map50_95"] = get_c(cleaned[best_i], ["metrics/mAP50-95(B)", "metrics/mAP50-95"])
    out["val_last_map50_95"] = get_c(cleaned[-1], ["metrics/mAP50-95(B)", "metrics/mAP50-95"])
    return out


def build_abs_eval_yaml(run_dir: Path, out_dir: Path, override_data: str = None) -> Path:
    data_yaml = Path(override_data) if override_data else None
    if data_yaml is None and (run_dir / "args.yaml").exists():
        cfg_args = yaml.safe_load((run_dir / "args.yaml").read_text(encoding="utf-8")) or {}
        if cfg_args.get("data"):
            p = Path(cfg_args["data"])
            data_yaml = p if p.is_absolute() else (REPO_ROOT / p)
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    base = Path(cfg["path"]) if cfg.get("path") else data_yaml.parent
    if not base.is_absolute():
        base = (REPO_ROOT / base).resolve()
    fixed = dict(cfg)
    fixed["path"] = str(base)
    for k in ("train", "val", "test"):
        if k in fixed and fixed[k] and not Path(fixed[k]).is_absolute():
            fixed[k] = str((base / fixed[k]).resolve())
    if not fixed.get("test") and fixed.get("val"):
        fixed["test"] = fixed["val"]
    if not fixed.get("val") and fixed.get("test"):
        fixed["val"] = fixed["test"]
    eval_yaml = out_dir / f"{run_dir.name}.eval.yaml"
    eval_yaml.write_text(yaml.safe_dump(fixed, sort_keys=False), encoding="utf-8")
    return eval_yaml


@torch.inference_mode()
def benchmark_speed(nn_model, device, imgsz=640, batch=1, fp16=False, warmup=30, iters=100):
    nn_model.eval().to(device).float()
    x = torch.randn(batch, 3, imgsz, imgsz, device=device, dtype=torch.float32)
    for _ in range(warmup):
        with torch.cuda.amp.autocast(enabled=fp16, dtype=torch.float16):
            _ = nn_model(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        with torch.cuda.amp.autocast(enabled=fp16, dtype=torch.float16):
            _ = nn_model(x)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / (iters * batch)
    return ms, (1000.0 / ms if ms > 0 else 0.0)


def print_delta(results: list, ref_name: str, tag: str):
    idx = next((i for i, r in enumerate(results) if r["model"] == ref_name), None)
    if idx is None:
        return
    base = results[idx]
    print(f"\n### {tag} 相对 {base['model']} 的增益对比")
    print("| 模型 | ΔParams (M) | ΔGFLOPs | ΔP | ΔR | ΔF1 | ΔmAP50 | ΔmAP75 | ΔmAP50:95 | ΔFP16 FPS | ΔFP32 FPS |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for i, r in enumerate(results):
        if i == idx:
            print(f"| {r['model']} | {r['params_m']:.2f} | {r['gflops']:.2f} | {r['P']:.4f} | {r['R']:.4f} | {r['F1']:.4f} | {r['mAP50']:.4f} | {r['mAP75']:.4f} | {r['mAP50_95']:.4f} | {r['fp16_b16_fps']:.1f} | {r['fp32_b1_fps']:.1f} |")
        else:
            df16 = (r["fp16_b16_fps"] - base["fp16_b16_fps"]) / max(base["fp16_b16_fps"], 1e-6) * 100.0
            df32 = (r["fp32_b1_fps"] - base["fp32_b1_fps"]) / max(base["fp32_b1_fps"], 1e-6) * 100.0
            print(f"| {r['model']} | {r['params_m']-base['params_m']:+.2f} | {r['gflops']-base['gflops']:+.2f} | {(r['P']-base['P'])*100:+.2f}% | {(r['R']-base['R'])*100:+.2f}% | {(r['F1']-base['F1'])*100:+.2f}% | {(r['mAP50']-base['mAP50'])*100:+.2f}% | {(r['mAP75']-base['mAP75'])*100:+.2f}% | {(r['mAP50_95']-base['mAP50_95'])*100:+.2f}% | {df16:+.1f}% | {df32:+.1f}% |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=str, default="Final_Exp32_Original_Ablation/DUT-Anti-UAV")
    parser.add_argument("--only-new", action="store_true", help="Evaluate only 09/07b/05b")
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    base_dir = Path(args.base_dir) if Path(args.base_dir).is_absolute() else (REPO_ROOT / args.base_dir)
    out_dir = base_dir / "_eval_summary_ambiguity"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    names = ["05b_Imp3_HRNet_AmbiguityCost", "07b_Imp1_Imp3_Exp32_AmbiguityCost", "09_Full_Exp32_HiLoHaar_AmbiguityCost"] if args.only_new else EXP_ORDER
    results = []
    for name in names:
        run_dir = base_dir / name
        weights = run_dir / "weights" / "best.pt"
        if not weights.is_file():
            continue
        train_info = parse_results_csv(run_dir)
        eval_yaml = build_abs_eval_yaml(run_dir, out_dir, args.data)
        print(f"\n[EVAL] {name} | {weights}")
        model = RTDETR(str(weights))
        model.model.fuse()
        params_m = sum(p.numel() for p in model.model.parameters()) / 1e6
        m_cpu = copy.deepcopy(model.model).cpu().float().eval()
        gflops = float(get_flops(m_cpu, imgsz=args.imgsz))
        if gflops <= 0.0:
            try:
                from torch.utils.flop_counter import FlopCounterMode

                with torch.no_grad(), FlopCounterMode(display=False) as fc:
                    _ = m_cpu(torch.zeros((1, 3, args.imgsz, args.imgsz), dtype=torch.float32))
                gflops = float(fc.get_total_flops()) / 1e9
            except Exception:
                gflops = 0.0
        metrics = model.val(data=str(eval_yaml), split="test", imgsz=args.imgsz, batch=args.batch, device=0, workers=0 if os.name == "nt" else 4, plots=False, save_json=False, verbose=False)
        p, r = float(metrics.box.mp), float(metrics.box.mr)
        f1 = 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0
        all_ap = np.asarray(metrics.box.all_ap)
        ap_iou = all_ap.mean(axis=0).tolist() if all_ap.ndim == 2 else all_ap.tolist()
        if len(ap_iou) != 10:
            ap_iou = [0.0] * 10
        f16_16_ms, f16_16_fps = benchmark_speed(model.model, device, args.imgsz, 16, True, 20, 60)
        f16_1_ms, f16_1_fps = benchmark_speed(model.model, device, args.imgsz, 1, True, 30, 100)
        f32_1_ms, f32_1_fps = benchmark_speed(model.model, device, args.imgsz, 1, False, 30, 100)
        results.append({
            "model": name, **train_info, "params_m": params_m, "gflops": gflops,
            "P": p, "R": r, "F1": f1, "mAP50": float(metrics.box.map50), "mAP75": float(metrics.box.map75),
            "mAP50_95": float(metrics.box.map), "ap_iou": ap_iou,
            "fp16_b16_ms": f16_16_ms, "fp16_b16_fps": f16_16_fps,
            "fp16_b1_ms": f16_1_ms, "fp16_b1_fps": f16_1_fps,
            "fp32_b1_ms": f32_1_ms, "fp32_b1_fps": f32_1_fps,
        })
        del model
        gc.collect()
        torch.cuda.empty_cache()

    if not results:
        raise SystemExit("[ERROR] No completed models found.")

    print("\n### 0. 训练日志收敛摘要（results.csv）")
    print("| 模型 | 训练总轮数 | 最佳 Epoch | Val Best mAP50 | Val Best mAP50:95 | Val Last mAP50:95 |")
    print("| --- | --- | --- | --- | --- | --- |")
    for r in results:
        print(f"| {r['model']} | {r['total_epochs']} | {r['best_epoch']} | {r['val_best_map50']:.4f} | {r['val_best_map50_95']:.4f} | {r['val_last_map50_95']:.4f} |")

    print("\n### 1. 标准 11 列测试集结果（DUT-Anti-UAV test）")
    print("| 模型 | Params (M) | GFLOPs | P | R | F1 | mAP50 | mAP75 | mAP50:95 | FP16 b16 (ms / FPS) | FP32 b1 (ms / FPS) |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in results:
        print(f"| {r['model']} | {r['params_m']:.2f} | {r['gflops']:.2f} | {r['P']:.4f} | {r['R']:.4f} | {r['F1']:.4f} | {r['mAP50']:.4f} | {r['mAP75']:.4f} | {r['mAP50_95']:.4f} | {r['fp16_b16_ms']:.2f} / {r['fp16_b16_fps']:.1f} | {r['fp32_b1_ms']:.2f} / {r['fp32_b1_fps']:.1f} |")

    print_delta(results, "01_Baseline_R18", "2A.")
    print_delta(results, "02_Baseline_HRNet", "2B.")
    print_delta(results, "06_Imp1_Imp2_Exp32_HiLoHaar", "2C.")

    ranked = sorted(results, key=lambda x: x["mAP50_95"], reverse=True)
    print("\n### 3. 按 mAP50:95 排名与 IoU 0.50 → 0.95 逐档 AP 细分")
    print("| Rank | 模型 | Params(M) | FP16 b1 (ms/FPS) | AP50 | AP55 | AP60 | AP65 | AP70 | AP75 | AP80 | AP85 | AP90 | AP95 | mAP50:95 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for rk, r in enumerate(ranked, 1):
        aps = " | ".join(f"{v:.4f}" for v in r["ap_iou"])
        print(f"| {rk} | {r['model']} | {r['params_m']:.2f} | {r['fp16_b1_ms']:.2f}/{r['fp16_b1_fps']:.1f} | {aps} | {r['mAP50_95']:.4f} |")

    tsv_path = out_dir / "summary_11cols.tsv"
    header = ["模型", "Params (M)", "GFLOPs", "P", "R", "F1", "mAP50", "mAP75", "mAP50:95", "FP16 b16 (ms / FPS)", "FP32 b1 (ms / FPS)"]
    with open(tsv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(header)
        for r in results:
            w.writerow([r["model"], f"{r['params_m']:.2f}", f"{r['gflops']:.2f}", f"{r['P']:.4f}", f"{r['R']:.4f}", f"{r['F1']:.4f}", f"{r['mAP50']:.4f}", f"{r['mAP75']:.4f}", f"{r['mAP50_95']:.4f}", f"{r['fp16_b16_ms']:.2f} / {r['fp16_b16_fps']:.1f}", f"{r['fp32_b1_ms']:.2f} / {r['fp32_b1_fps']:.1f}"])
    (out_dir / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SAVED] {tsv_path} | {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
