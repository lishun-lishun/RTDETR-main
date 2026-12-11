#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified idle single-GPU evaluator for UAV_Q2_8Backbones_Suite.

Outputs:
  - Table 0: Training convergence summary (`results.csv`)
  - Table 1: Standard 11-column test benchmark (`Params | GFLOPs | P | R | F1 | mAP50 | mAP75 | mAP50:95 | FP16 b16 | FP32 b1`)
  - Table 2A / 2B: Paired delta gains vs `01_Baseline_R18` and `02_Baseline_HRNet` on the exact same GPU
  - Table 3: Ranked `AP50 -> AP95` IoU localization breakdown + `FP16 b1` latency
  - Saved files: `summary_11cols.tsv`, `summary_detailed.csv`, `summary.json`, `eval_report.md`
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import statistics
import sys
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

import torch
from ultralytics import RTDETR
from ultralytics.utils.torch_utils import get_flops, get_num_params

from UAV_Q2_8Backbones_Suite import Q2_EXP_SPECS, register_uav_q2_backbones

R18_FALLBACKS = (
    "Final_UAV_Q2_8Backbones/DUT-Anti-UAV/00_Baseline_R18/weights/best.pt",
    "Final_Exp32_Original_Ablation/DUT-Anti-UAV/01_Baseline_R18/weights/best.pt",
    "Final_Last_Model/DUT-Anti-UAV/01_Baseline_R18/weights/best.pt",
    "Final_R18_IDRealloc_Ablation/DUT-Anti-UAV/00_Baseline_R18/weights/best.pt",
    "runs/neck_rebuild_exp31_legacy/DUT-Anti-UAV/01_Baseline_R18/weights/best.pt",
)
HRNET_FALLBACKS = (
    "Final_UAV_Q2_8Backbones/DUT-Anti-UAV/00_Baseline_HRNet/weights/best.pt",
    "Final_Exp32_Original_Ablation/DUT-Anti-UAV/02_Baseline_HRNet/weights/best.pt",
    "Final_Last_Model/DUT-Anti-UAV/02_Baseline_HRNet/weights/best.pt",
    "runs/neck_rebuild_exp31_legacy/DUT-Anti-UAV/02_Baseline_HRNet/weights/best.pt",
)


def _find_first_existing(candidates: tuple[str, ...]) -> Path | None:
    for rel in candidates:
        p = (REPO_ROOT / rel).resolve()
        if p.is_file():
            return p
    return None


def _read_results_csv(run_dir: Path) -> dict | None:
    p = run_dir / "results.csv"
    if not p.is_file():
        return None
    rows = []
    with p.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({k.strip(): v.strip() for k, v in r.items() if k})
    if not rows:
        return None
    k50 = next((k for k in rows[0] if "mAP50(B)" in k), None)
    k95 = next((k for k in rows[0] if "mAP50-95(B)" in k), None)
    if not k50 or not k95:
        return None
    best_idx = max(range(len(rows)), key=lambda i: float(rows[i][k95]))
    return dict(
        epochs=len(rows),
        best_ep=best_idx + 1,
        best_map50=float(rows[best_idx][k50]),
        best_map95=float(rows[best_idx][k95]),
        last_map95=float(rows[-1][k95]),
    )


@torch.no_grad()
def _bench_cuda_events(
    model: torch.nn.Module,
    imgsz: int,
    batch: int,
    dtype: torch.dtype,
    device: torch.device,
    warmup: int = 30,
    iters: int = 100,
) -> float:
    m = copy.deepcopy(model).to(device=device, dtype=dtype).eval()
    x = torch.randn(batch, 3, imgsz, imgsz, device=device, dtype=dtype)
    for _ in range(warmup):
        _ = m(x)
    torch.cuda.synchronize(device)
    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    s_ev.record()
    for _ in range(iters):
        _ = m(x)
    e_ev.record()
    torch.cuda.synchronize(device)
    ms_per_img = (s_ev.elapsed_time(e_ev) / iters) / batch
    del m, x
    torch.cuda.empty_cache()
    return ms_per_img


def _compute_gflops(m_fused: torch.nn.Module, imgsz: int) -> float:
    gflops = float(get_flops(copy.deepcopy(m_fused).cpu().float(), imgsz=imgsz))
    if gflops <= 0.0:
        try:
            from torch.utils.flop_counter import FlopCounterMode

            m_cpu = copy.deepcopy(m_fused).cpu().float().eval()
            with torch.no_grad(), FlopCounterMode(display=False) as fc:
                _ = m_cpu(torch.zeros((1, 3, imgsz, imgsz), dtype=torch.float32))
            gflops = float(fc.get_total_flops()) / 1e9
        except Exception:
            pass
    return gflops


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="Final_UAV_Q2_8Backbones/DUT-Anti-UAV")
    ap.add_argument("--r18-ckpt", default="")
    ap.add_argument("--hrnet-ckpt", default="")
    ap.add_argument("--data", default="dataset/DUT-Anti-UAV.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    register_uav_q2_backbones()

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    single_cvd = bool(cvd and len([x for x in cvd.split(",") if x.strip()]) == 1)
    dev = torch.device(
        "cuda:0"
        if (single_cvd and torch.cuda.is_available())
        else (f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    )
    val_device = "" if (single_cvd and torch.cuda.is_available()) else args.device

    proj = (REPO_ROOT / args.project).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir.strip() else (proj / "_eval_summary")
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_data = args.data
    try:
        from RTDETR_Exp31_32_Ablation.train_8exp import resolve_abs_dataset_yaml

        dp = Path(eval_data)
        if not dp.is_absolute():
            dp = (REPO_ROOT / dp).resolve()
        ds_name = dp.stem if dp.suffix in (".yaml", ".yml") else "DUT-Anti-UAV"
        eval_data = str(resolve_abs_dataset_yaml(ds_name, custom_data=str(dp) if dp.is_file() else "", out_root=out_dir))
    except Exception:
        pass

    entries: list[tuple[str, Path]] = []
    r18_pt = Path(args.r18_ckpt).resolve() if args.r18_ckpt.strip() else _find_first_existing(R18_FALLBACKS)
    hr_pt = Path(args.hrnet_ckpt).resolve() if args.hrnet_ckpt.strip() else _find_first_existing(HRNET_FALLBACKS)
    if r18_pt and r18_pt.is_file():
        entries.append(("01_Baseline_R18", r18_pt))
    if hr_pt and hr_pt.is_file():
        entries.append(("02_Baseline_HRNet", hr_pt))

    for exp_name in Q2_EXP_SPECS.keys():
        pt = proj / exp_name / "weights" / "best.pt"
        if pt.is_file():
            entries.append((exp_name, pt))

    if not entries:
        raise FileNotFoundError(f"No trained best.pt found under {proj}")

    results: dict[str, dict] = {}
    fused_models: dict[str, torch.nn.Module] = {}

    for name, pt in entries:
        print(f"\n[EVAL] {name} -> {pt}", flush=True)
        det = RTDETR(str(pt))
        metrics = det.val(
            data=eval_data,
            split=args.split,
            imgsz=args.imgsz,
            batch=args.batch,
            device=val_device,
            plots=False,
            verbose=False,
        )
        m_fused = copy.deepcopy(det.model).to(dev).eval().fuse(verbose=False)
        params_m = get_num_params(m_fused) / 1e6
        gflops = _compute_gflops(m_fused, args.imgsz)
        p = float(metrics.box.mp)
        r = float(metrics.box.mr)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        ap_all = [float(x) for x in metrics.box.all_ap.mean(axis=0).tolist()]
        results[name] = dict(
            name=name,
            weights=str(pt),
            params_m=params_m,
            gflops=gflops,
            n_mods=len(list(m_fused.modules())),
            P=p,
            R=r,
            F1=f1,
            mAP50=float(metrics.box.map50),
            mAP75=float(metrics.box.map75),
            mAP50_95=float(metrics.box.map),
            ap_ious=ap_all,
            train_log=_read_results_csv(pt.parent.parent),
        )
        fused_models[name] = m_fused

    names = [n for n, _ in entries]
    fp16_b16 = {n: [] for n in names}
    fp16_b1 = {n: [] for n in names}
    fp32_b1 = {n: [] for n in names}
    for rep in range(args.repeat):
        order = names if rep % 2 == 0 else list(reversed(names))
        for n in order:
            fp16_b16[n].append(_bench_cuda_events(fused_models[n], args.imgsz, 16, torch.float16, dev))
            fp16_b1[n].append(_bench_cuda_events(fused_models[n], args.imgsz, 1, torch.float16, dev))
            fp32_b1[n].append(_bench_cuda_events(fused_models[n], args.imgsz, 1, torch.float32, dev))

    for n in names:
        m16_16 = statistics.median(fp16_b16[n])
        m16_1 = statistics.median(fp16_b1[n])
        m32_1 = statistics.median(fp32_b1[n])
        results[n].update(
            fp16_b16_ms=m16_16,
            fp16_b16_fps=1000.0 / m16_16,
            fp16_b1_ms=m16_1,
            fp16_b1_fps=1000.0 / m16_1,
            fp32_b1_ms=m32_1,
            fp32_b1_fps=1000.0 / m32_1,
        )

    lines: list[str] = []
    lines.append("### 0. 训练日志收敛摘要（results.csv）")
    lines.append("| 模型 | 训练总轮数 | 最佳 Epoch | Val Best mAP50 | Val Best mAP50:95 | Val Last mAP50:95 |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for n in names:
        tl = results[n]["train_log"]
        if tl:
            lines.append(
                f"| {n} | {tl['epochs']} | {tl['best_ep']} | {tl['best_map50']:.4f} | "
                f"{tl['best_map95']:.4f} | {tl['last_map95']:.4f} |"
            )
        else:
            lines.append(f"| {n} | - | - | - | - | - |")

    lines.append("\n### 1. 标准 11 列测试集结果（DUT-Anti-UAV test，同卡 fused）")
    lines.append(
        "| 模型 | Params (M) | GFLOPs | P | R | F1 | mAP50 | mAP75 | mAP50:95 | FP16 b16 (ms / FPS) | FP32 b1 (ms / FPS) |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for n in names:
        d = results[n]
        lines.append(
            f"| {n} | {d['params_m']:.2f} | {d['gflops']:.2f} | {d['P']:.4f} | {d['R']:.4f} | {d['F1']:.4f} | "
            f"{d['mAP50']:.4f} | {d['mAP75']:.4f} | {d['mAP50_95']:.4f} | "
            f"{d['fp16_b16_ms']:.2f} / {d['fp16_b16_fps']:.1f} | {d['fp32_b1_ms']:.2f} / {d['fp32_b1_fps']:.1f} |"
        )

    for ref_key, title in (("01_Baseline_R18", "2A. 相对 01_Baseline_R18 的增益对比"), ("02_Baseline_HRNet", "2B. 相对 02_Baseline_HRNet 的增益对比")):
        if ref_key in results:
            b = results[ref_key]
            lines.append(f"\n### {title}")
            lines.append("| 模型 | ΔParams (M) | ΔGFLOPs | ΔP | ΔR | ΔF1 | ΔmAP50 | ΔmAP75 | ΔmAP50:95 | ΔFP16 FPS | ΔFP32 FPS |")
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for n in names:
                d = results[n]
                if n == ref_key:
                    lines.append(
                        f"| {n} | {d['params_m']:.2f} | {d['gflops']:.2f} | {d['P']:.4f} | {d['R']:.4f} | "
                        f"{d['F1']:.4f} | {d['mAP50']:.4f} | {d['mAP75']:.4f} | {d['mAP50_95']:.4f} | "
                        f"{d['fp16_b16_fps']:.1f} | {d['fp32_b1_fps']:.1f} |"
                    )
                else:
                    lines.append(
                        f"| {n} | {d['params_m']-b['params_m']:+.2f} | {d['gflops']-b['gflops']:+.2f} | "
                        f"{(d['P']-b['P'])*100:+.2f}% | {(d['R']-b['R'])*100:+.2f}% | {(d['F1']-b['F1'])*100:+.2f}% | "
                        f"{(d['mAP50']-b['mAP50'])*100:+.2f}% | {(d['mAP75']-b['mAP75'])*100:+.2f}% | "
                        f"{(d['mAP50_95']-b['mAP50_95'])*100:+.2f}% | "
                        f"{(d['fp16_b16_fps']/b['fp16_b16_fps']-1)*100:+.1f}% | "
                        f"{(d['fp32_b1_fps']/b['fp32_b1_fps']-1)*100:+.1f}% |"
                    )

    ranked = sorted(names, key=lambda k: results[k]["mAP50_95"], reverse=True)
    lines.append("\n### 3. 按 mAP50:95 排名与 IoU 0.50 -> 0.95 逐档 AP 细分")
    lines.append(
        "| Rank | 模型 | Params(M) | FP16 b1 (ms/FPS) | AP50 | AP55 | AP60 | AP65 | AP70 | AP75 | AP80 | AP85 | AP90 | AP95 | mAP50:95 |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for idx, n in enumerate(ranked, 1):
        d = results[n]
        aps = " | ".join(f"{x:.4f}" for x in d["ap_ious"][:10])
        lines.append(
            f"| {idx} | {n} | {d['params_m']:.2f} | {d['fp16_b1_ms']:.2f}/{d['fp16_b1_fps']:.1f} | "
            f"{aps} | {d['mAP50_95']:.4f} |"
        )

    report_md = "\n".join(lines)
    print("\n" + report_md + "\n", flush=True)

    (out_dir / "eval_report.md").write_text(report_md + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    tsv_lines = [
        "模型\tParams (M)\tGFLOPs\tP\tR\tF1\tmAP50\tmAP75\tmAP50:95\tFP16 b16 (ms / FPS)\tFP32 b1 (ms / FPS)"
    ]
    for n in names:
        d = results[n]
        tsv_lines.append(
            f"{n}\t{d['params_m']:.2f}\t{d['gflops']:.2f}\t{d['P']:.4f}\t{d['R']:.4f}\t{d['F1']:.4f}\t"
            f"{d['mAP50']:.4f}\t{d['mAP75']:.4f}\t{d['mAP50_95']:.4f}\t"
            f"{d['fp16_b16_ms']:.2f} / {d['fp16_b16_fps']:.1f}\t{d['fp32_b1_ms']:.2f} / {d['fp32_b1_fps']:.1f}"
        )
    (out_dir / "summary_11cols.tsv").write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

    with (out_dir / "summary_detailed.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "model",
                "params_m",
                "gflops",
                "n_mods",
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
                *[f"AP{iou}" for iou in range(50, 100, 5)],
            ]
        )
        for n in names:
            d = results[n]
            w.writerow(
                [
                    n,
                    round(d["params_m"], 4),
                    round(d["gflops"], 4),
                    d["n_mods"],
                    round(d["P"], 5),
                    round(d["R"], 5),
                    round(d["F1"], 5),
                    round(d["mAP50"], 5),
                    round(d["mAP75"], 5),
                    round(d["mAP50_95"], 5),
                    round(d["fp16_b16_ms"], 4),
                    round(d["fp16_b16_fps"], 2),
                    round(d["fp16_b1_ms"], 4),
                    round(d["fp16_b1_fps"], 2),
                    round(d["fp32_b1_ms"], 4),
                    round(d["fp32_b1_fps"], 2),
                    *[round(x, 5) for x in d["ap_ious"][:10]],
                ]
            )

    print(
        f"[SAVED] {out_dir / 'summary_11cols.tsv'} | {out_dir / 'summary_detailed.csv'} | "
        f"{out_dir / 'summary.json'} | {out_dir / 'eval_report.md'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
