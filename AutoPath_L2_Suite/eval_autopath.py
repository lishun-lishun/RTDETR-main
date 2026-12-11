#!/usr/bin/env python3
"""Standard single-GPU evaluation & paired pure-FP16 CUDA-event benchmark for AutoPath-L2 (V1 + V2 + V3).

Automatically prefers `weights/best_frozen.pt` for V3 (post-freeze optimal checkpoint) when present,
falling back to `weights/best.pt`, and evaluates all completed models side-by-side with original
`03_Imp1_Exp32_Backbone` and `02_Baseline_HRNet`.
"""
import argparse
import copy
import csv
import gc
import json
import os
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

import ultralytics.nn.tasks  # noqa: F401
from AutoPath_L2_Suite import (
    collect_autopath_stats,
    collect_autopath_v2_stats,
    collect_autopath_v3_stats,
    register_autopath_backbones,
)


def parse_results_csv(run_dir: Path) -> dict:
    p = run_dir / "results.csv"
    out = dict(total_epochs=0, best_epoch=0, val_best_map50=0.0, val_best_map50_95=0.0, val_last_map50_95=0.0)
    if not p.is_file():
        return out
    rows = [{k.strip(): v.strip() for k, v in r.items() if k} for r in csv.DictReader(p.open(encoding="utf-8"))]
    if not rows:
        return out
    gc_ = lambda r, ks: next((float(r[k]) for k in ks if k in r and r[k] != ""), 0.0)
    bi = max(
        range(len(rows)),
        key=lambda i: 0.1 * gc_(rows[i], ["metrics/mAP50(B)", "metrics/mAP50"])
        + 0.9 * gc_(rows[i], ["metrics/mAP50-95(B)", "metrics/mAP50-95"]),
    )
    return dict(
        total_epochs=len(rows),
        best_epoch=int(float(rows[bi].get("epoch", bi + 1))),
        val_best_map50=gc_(rows[bi], ["metrics/mAP50(B)", "metrics/mAP50"]),
        val_best_map50_95=gc_(rows[bi], ["metrics/mAP50-95(B)", "metrics/mAP50-95"]),
        val_last_map50_95=gc_(rows[-1], ["metrics/mAP50-95(B)", "metrics/mAP50-95"]),
    )


def build_abs_eval_yaml(run_dir: Path, out_dir: Path, override_data: str = None) -> Path:
    dy = Path(override_data) if override_data else None
    if dy is not None and not dy.is_absolute():
        dy = (REPO_ROOT / dy).resolve()
    if dy is None and (run_dir / "args.yaml").is_file():
        a = yaml.safe_load((run_dir / "args.yaml").read_text(encoding="utf-8")) or {}
        if a.get("data"):
            cand = Path(a["data"]) if Path(a["data"]).is_absolute() else (REPO_ROOT / a["data"]).resolve()
            if cand.is_file():
                dy = cand
    if dy is None:
        for c in (REPO_ROOT / "dataset/DUT-Anti-UAV.yaml", REPO_ROOT / "data/DUT-Anti-UAV.yaml"):
            if c.is_file():
                dy = c
                break
    try:
        from RTDETR_Exp31_32_Ablation.train_8exp import resolve_abs_dataset_yaml

        ds_name = dy.stem if (dy is not None and dy.suffix in (".yaml", ".yml")) else "DUT-Anti-UAV"
        return resolve_abs_dataset_yaml(ds_name, custom_data=str(dy) if dy else "", out_root=out_dir)
    except Exception:
        pass
    cfg = yaml.safe_load(dy.read_text(encoding="utf-8")) or {}
    base = Path(cfg["path"]) if cfg.get("path") else dy.parent
    if not base.is_absolute():
        base = (REPO_ROOT / base).resolve()
    fixed = dict(cfg)
    fixed["path"] = str(base)
    for k in ("train", "val", "test"):
        if fixed.get(k) and not Path(fixed[k]).is_absolute():
            fixed[k] = str((base / fixed[k]).resolve())
    if not fixed.get("test") and fixed.get("val"):
        fixed["test"] = fixed["val"]
    ey = out_dir / f"{run_dir.name}.eval.yaml"
    ey.write_text(yaml.safe_dump(fixed, sort_keys=False), encoding="utf-8")
    return ey


@torch.inference_mode()
def time_cuda_events(nn_model, device, dtype, batch, imgsz=640, warmup=30, iters=80):
    m = copy.deepcopy(nn_model).to(device, dtype=dtype).eval()
    x = torch.randn(batch, 3, imgsz, imgsz, device=device, dtype=dtype)
    for _ in range(warmup):
        _ = m(x)
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        _ = m(x)
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b) / batch)
    del m
    med = statistics.median(samples)
    return med, 1000.0 / max(med, 1e-9)


def print_delta(results: list, ref_name: str, tag: str):
    idx = next((i for i, r in enumerate(results) if r["model"] == ref_name), None)
    if idx is None:
        return
    b = results[idx]
    print(f"\n### {tag} 相对 {b['model']} 的增益对比")
    print("| 模型 | ΔParams (M) | ΔGFLOPs | ΔP | ΔR | ΔF1 | ΔmAP50 | ΔmAP75 | ΔmAP50:95 | ΔFP16 b16 FPS | ΔFP32 b1 FPS |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for i, r in enumerate(results):
        if i == idx:
            print(f"| {r['model']} | {r['params_m']:.2f} | {r['gflops']:.2f} | {r['P']:.4f} | {r['R']:.4f} | {r['F1']:.4f} | {r['mAP50']:.4f} | {r['mAP75']:.4f} | {r['mAP50_95']:.4f} | {r['fp16_b16_fps']:.1f} | {r['fp32_b1_fps']:.1f} |")
        else:
            df16 = (r["fp16_b16_fps"] - b["fp16_b16_fps"]) / max(b["fp16_b16_fps"], 1e-6) * 100.0
            df32 = (r["fp32_b1_fps"] - b["fp32_b1_fps"]) / max(b["fp32_b1_fps"], 1e-6) * 100.0
            print(
                f"| {r['model']} | {r['params_m']-b['params_m']:+.2f} | {r['gflops']-b['gflops']:+.2f} | "
                f"{(r['P']-b['P'])*100:+.2f}% | {(r['R']-b['R'])*100:+.2f}% | {(r['F1']-b['F1'])*100:+.2f}% | "
                f"{(r['mAP50']-b['mAP50'])*100:+.2f}% | {(r['mAP75']-b['mAP75'])*100:+.2f}% | "
                f"{(r['mAP50_95']-b['mAP50_95'])*100:+.2f}% | {df16:+.1f}% | {df32:+.1f}% |"
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-dir", type=str, default="Final_AutoPath_L2/DUT-Anti-UAV")
    p.add_argument("--orig-dir", type=str, default="Final_Exp32_Original_Ablation/DUT-Anti-UAV")
    p.add_argument("--data", type=str, default=None)
    p.add_argument("--split", type=str, default="test", choices=["test", "val"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--no-refs", action="store_true")
    args = p.parse_args()

    register_autopath_backbones()
    from ultralytics import RTDETR
    from ultralytics.utils.torch_utils import get_flops

    base_dir = Path(args.base_dir) if Path(args.base_dir).is_absolute() else (REPO_ROOT / args.base_dir).resolve()
    orig_dir = Path(args.orig_dir) if Path(args.orig_dir).is_absolute() else (REPO_ROOT / args.orig_dir).resolve()
    out_dir = base_dir / "_eval_summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    targets = []
    if not args.no_refs:
        for ref_name in ("03_Imp1_Exp32_Backbone", "02_Baseline_HRNet"):
            w = orig_dir / ref_name / "weights" / "best.pt"
            if w.is_file():
                targets.append((ref_name, orig_dir / ref_name, w))

    for name in (
        "01_AutoPathL2_Exp32",
        "02_AutoPathL2_HRNet",
        "03_AutoPathL2V2_Exp32",
        "04_AutoPathL2V2_HRNet",
        "05_AutoPathL2V3_Exp32",
        "06_AutoPathL2V3_HRNet",
    ):
        run_dir = base_dir / name
        w_frozen = run_dir / "weights" / "best_frozen.pt"
        w_best = run_dir / "weights" / "best.pt"
        w = w_frozen if w_frozen.is_file() else w_best
        if w.is_file():
            targets.append((name, run_dir, w))

    if not targets:
        raise SystemExit(f"[ERROR] No completed models found under {base_dir}")

    results, fused_models = [], []
    for name, run_dir, w in targets:
        ti = parse_results_csv(run_dir)
        ey = build_abs_eval_yaml(run_dir, out_dir, args.data)
        print(f"\n[EVAL] {name} | {w}")
        model = RTDETR(str(w))
        model.model.fuse().eval()
        if any(getattr(m, "autopath_v3", False) for m in model.model.modules()):
            topo = collect_autopath_v3_stats(model.model)
        elif any(getattr(m, "autopath_v2", False) for m in model.model.modules()):
            topo = collect_autopath_v2_stats(model.model)
        else:
            topo = collect_autopath_stats(model.model)
        params_m = sum(x.numel() for x in model.model.parameters()) / 1e6
        layers = len(list(model.model.modules()))
        gflops = float(get_flops(copy.deepcopy(model.model).cpu().float(), imgsz=args.imgsz))
        if gflops <= 0.0:
            try:
                from torch.utils.flop_counter import FlopCounterMode

                m_cpu = copy.deepcopy(model.model).cpu().float().eval()
                with torch.no_grad(), FlopCounterMode(display=False) as fc:
                    _ = m_cpu(torch.zeros((1, 3, args.imgsz, args.imgsz), dtype=torch.float32))
                gflops = float(fc.get_total_flops()) / 1e9
            except Exception:
                pass

        v = model.val(data=str(ey), split=args.split, imgsz=args.imgsz, batch=args.batch, device="" if dev.type == "cuda" else "cpu", workers=4, plots=False, save_json=False, verbose=False)
        P, R = float(v.box.mp), float(v.box.mr)
        F1 = 2 * P * R / max(P + R, 1e-12)
        ap = np.asarray(v.box.all_ap)
        ap_iou = ap.mean(axis=0).tolist() if ap.ndim == 2 else [0.0] * 10

        fused_models.append(copy.deepcopy(model.model).cpu().eval())
        results.append(dict(
            model=name, ckpt=w.name, **ti, params_m=params_m, layers=layers, gflops=gflops,
            P=P, R=R, F1=F1, mAP50=float(v.box.map50), mAP75=float(v.box.map75), mAP50_95=float(v.box.map),
            ap_iou=ap_iou, topo=topo,
        ))
        del model
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if dev.type == "cuda":
        for dtype, bs, key in ((torch.float32, 1, "fp32_b1"), (torch.float16, 1, "fp16_b1"), (torch.float16, 16, "fp16_b16")):
            meds = [[] for _ in fused_models]
            for rep in range(3):
                order = list(range(len(fused_models)))
                if rep % 2 == 1:
                    order.reverse()
                for idx in order:
                    ms, _ = time_cuda_events(fused_models[idx], dev, dtype, bs, imgsz=args.imgsz, warmup=30, iters=80)
                    meds[idx].append(ms)
                    fused_models[idx].cpu()
                    torch.cuda.empty_cache()
            for r, mlist in zip(results, meds):
                ms = statistics.median(mlist)
                r[f"{key}_ms"] = ms
                r[f"{key}_fps"] = 1000.0 / max(ms, 1e-9)

    print("\n### 0. 训练日志收敛与自学习裁剪摘要")
    print("| 模型 | 权重 | 总轮数 | 最佳Epoch | Val Best mAP50:95 | 保留节点 | 保留路径 | 部署模块数 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in results:
        t = r["topo"]
        n_str = f"{t['nodes_active']}/{t['nodes_total']}" if t["nodes_total"] else "-"
        e_str = f"{t['edges_active']}/{t['edges_total']}" if t["edges_total"] else "-"
        print(f"| {r['model']} | {r['ckpt']} | {r['total_epochs']} | {r['best_epoch']} | {r['val_best_map50_95']:.4f} | {n_str} | {e_str} | {r['layers']} |")

    print(f"\n### 1. 标准 11 列测试集结果（DUT-Anti-UAV {args.split}，配对纯 FP16/FP32 中位数测速）")
    print("| 模型 | Params (M) | GFLOPs | P | R | F1 | mAP50 | mAP75 | mAP50:95 | FP16 b16 (ms / FPS) | FP32 b1 (ms / FPS) |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in results:
        print(
            f"| {r['model']} | {r['params_m']:.2f} | {r['gflops']:.2f} | {r['P']:.4f} | {r['R']:.4f} | {r['F1']:.4f} | "
            f"{r['mAP50']:.4f} | {r['mAP75']:.4f} | {r['mAP50_95']:.4f} | "
            f"{r.get('fp16_b16_ms', 0):.2f} / {r.get('fp16_b16_fps', 0):.1f} | {r.get('fp32_b1_ms', 0):.2f} / {r.get('fp32_b1_fps', 0):.1f} |"
        )

    print_delta(results, "03_Imp1_Exp32_Backbone", "2A.")
    print_delta(results, "02_Baseline_HRNet", "2B.")

    print("\n### 3. 按 mAP50:95 排名与 IoU 0.50 → 0.95 逐档 AP 细分")
    print("| Rank | 模型 | Params(M) | FP16 b1 (ms/FPS) | AP50 | AP55 | AP60 | AP65 | AP70 | AP75 | AP80 | AP85 | AP90 | AP95 | mAP50:95 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for rk, r in enumerate(sorted(results, key=lambda x: x["mAP50_95"], reverse=True), 1):
        aps = " | ".join(f"{v:.4f}" for v in r["ap_iou"])
        print(f"| {rk} | {r['model']} | {r['params_m']:.2f} | {r.get('fp16_b1_ms', 0):.2f}/{r.get('fp16_b1_fps', 0):.1f} | {aps} | {r['mAP50_95']:.4f} |")

    (out_dir / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SAVED] {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
