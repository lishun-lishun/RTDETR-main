#!/usr/bin/env python3
"""Standard 11-column + 3-tier pure FP16/FP32 CUDA-Event + IoU AP50->AP95 evaluator for R18_IDRealloc_Suite."""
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

from R18_IDRealloc_Suite import register_id_realloc_r18

DEFAULT_BASELINE = "Final_Exp32_Original_Ablation/DUT-Anti-UAV/01_Baseline_R18/weights/best.pt"
EXP_NAMES = [
    "P1a_StemOnly",
    "P1b_S2TrimOnly",
    "P2a_S5_256_Only",
    "P2b_S5_384_Only",
    "P3a_S3Deep3_Only",
    "P3b_PolyP23_Only",
    "P5_IsoCSLC_Only",
    "C1_IDRealloc_IsoCSLC_256",
    "C2_IDRealloc_IsoCSLC_384",
    "01_H1_CompactStemS2",
    "02_H2a_S5_256",
    "03_H2b_S5_384",
    "04_H3a_P3Deep3_PolyDown",
    "05_H3b_P3Deep4_PolyDown",
    "06_H4a_Full_RF_S5_256",
    "07_H4b_Full_RF_S5_384",
]


def _read_results_csv(run_dir: Path):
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
def _bench_cuda_events(model: torch.nn.Module, imgsz: int, batch: int, dtype: torch.dtype,
                       device: torch.device, warmup: int = 30, iters: int = 100) -> float:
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="Final_R18_IDRealloc_Ablation/DUT-Anti-UAV")
    ap.add_argument("--baseline", default=DEFAULT_BASELINE)
    ap.add_argument("--data", default="dataset/DUT-Anti-UAV.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out-dir", default="Final_R18_IDRealloc_Ablation/DUT-Anti-UAV/_eval_summary")
    args = ap.parse_args()

    register_id_realloc_r18()
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    single_cvd = bool(cvd and len([x for x in cvd.split(",") if x.strip()]) == 1)
    dev = torch.device("cuda:0" if (single_cvd and torch.cuda.is_available()) else (f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"))
    val_device = "" if (single_cvd and torch.cuda.is_available()) else args.device

    out_dir = Path(args.out_dir)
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

    entries = []
    proj = Path(args.project)
    local_base_pt = proj / "00_Baseline_R18" / "weights" / "best.pt"
    base_pt = local_base_pt if local_base_pt.is_file() else Path(args.baseline)
    if base_pt.is_file():
        entries.append(("01_Baseline_R18", base_pt))
    for name in EXP_NAMES:
        pt = proj / name / "weights" / "best.pt"
        if pt.is_file():
            entries.append((name, pt))

    if not entries:
        raise FileNotFoundError(f"No best.pt found under {proj}")

    results = {}
    fused_models = {}
    for name, pt in entries:
        print(f"\n[EVAL] {name} -> {pt}", flush=True)
        det = RTDETR(str(pt))
        metrics = det.val(
            data=eval_data,
            split=args.split,
            imgsz=args.imgsz,
            batch=16,
            device=val_device,
            plots=False,
            verbose=False,
        )
        m_fused = copy.deepcopy(det.model).to(dev).eval().fuse(verbose=False)
        params_m = get_num_params(m_fused) / 1e6
        gflops = float(get_flops(copy.deepcopy(m_fused).cpu().float(), imgsz=args.imgsz))
        if gflops <= 0.0:
            try:
                from torch.utils.flop_counter import FlopCounterMode

                m_cpu = copy.deepcopy(m_fused).cpu().float().eval()
                with torch.no_grad(), FlopCounterMode(display=False) as fc:
                    _ = m_cpu(torch.zeros((1, 3, args.imgsz, args.imgsz), dtype=torch.float32))
                gflops = float(fc.get_total_flops()) / 1e9
            except Exception:
                pass
        p = float(metrics.box.mp)
        r = float(metrics.box.mr)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        ap_all = [float(x) for x in metrics.box.all_ap.mean(axis=0).tolist()]
        results[name] = dict(
            name=name,
            weights=str(pt),
            params_m=params_m,
            gflops=gflops,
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
    fp16_b16_runs = {n: [] for n in names}
    fp16_b1_runs = {n: [] for n in names}
    fp32_b1_runs = {n: [] for n in names}
    for rep in range(args.repeat):
        order = names if rep % 2 == 0 else list(reversed(names))
        for n in order:
            fp16_b16_runs[n].append(_bench_cuda_events(fused_models[n], args.imgsz, 16, torch.float16, dev))
            fp16_b1_runs[n].append(_bench_cuda_events(fused_models[n], args.imgsz, 1, torch.float16, dev))
            fp32_b1_runs[n].append(_bench_cuda_events(fused_models[n], args.imgsz, 1, torch.float32, dev))

    for n in names:
        ms16_16 = statistics.median(fp16_b16_runs[n])
        ms16_1 = statistics.median(fp16_b1_runs[n])
        ms32_1 = statistics.median(fp32_b1_runs[n])
        results[n].update(
            fp16_b16_ms=ms16_16, fp16_b16_fps=1000.0 / ms16_16,
            fp16_b1_ms=ms16_1, fp16_b1_fps=1000.0 / ms16_1,
            fp32_b1_ms=ms32_1, fp32_b1_fps=1000.0 / ms32_1,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "### 1. 标准 11 列测试集结果（DUT-Anti-UAV test，fused）",
        "| 模型 | Params (M) | GFLOPs | P | R | F1 | mAP50 | mAP75 | mAP50:95 | FP16 b16 (ms / FPS) | FP32 b1 (ms / FPS) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for n in names:
        d = results[n]
        lines.append(
            f"| {n} | {d['params_m']:.2f} | {d['gflops']:.2f} | {d['P']:.4f} | {d['R']:.4f} | "
            f"{d['F1']:.4f} | {d['mAP50']:.4f} | {d['mAP75']:.4f} | {d['mAP50_95']:.4f} | "
            f"{d['fp16_b16_ms']:.2f} / {d['fp16_b16_fps']:.1f} | {d['fp32_b1_ms']:.2f} / {d['fp32_b1_fps']:.1f} |"
        )

    lines += [
        "\n### 2. 三档纯 FP16 / FP32 配对测速明细（CUDA Events 中位数）",
        "| 模型 | FP32 b1 (ms / FPS) | FP16 b1 (ms / FPS) | FP16 b16 (ms / FPS) |",
        "| --- | --- | --- | --- |",
    ]
    for n in names:
        d = results[n]
        lines.append(
            f"| {n} | {d['fp32_b1_ms']:.2f} / {d['fp32_b1_fps']:.1f} | "
            f"{d['fp16_b1_ms']:.2f} / {d['fp16_b1_fps']:.1f} | "
            f"{d['fp16_b16_ms']:.2f} / {d['fp16_b16_fps']:.1f} |"
        )

    if "01_Baseline_R18" in results:
        b = results["01_Baseline_R18"]
        lines += [
            "\n### 3. 相对 01_Baseline_R18 的增益对比",
            "| 模型 | ΔParams (M) | ΔGFLOPs | ΔP | ΔR | ΔF1 | ΔmAP50 | ΔmAP75 | ΔmAP50:95 | ΔFP16 b16 FPS | ΔFP32 b1 FPS |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for n in names:
            d = results[n]
            if n == "01_Baseline_R18":
                lines.append(
                    f"| {n} | {b['params_m']:.2f} | {b['gflops']:.2f} | {b['P']:.4f} | {b['R']:.4f} | "
                    f"{b['F1']:.4f} | {b['mAP50']:.4f} | {b['mAP75']:.4f} | {b['mAP50_95']:.4f} | "
                    f"{b['fp16_b16_fps']:.1f} | {b['fp32_b1_fps']:.1f} |"
                )
            else:
                df16 = (d["fp16_b16_fps"] - b["fp16_b16_fps"]) / b["fp16_b16_fps"] * 100.0
                df32 = (d["fp32_b1_fps"] - b["fp32_b1_fps"]) / b["fp32_b1_fps"] * 100.0
                lines.append(
                    f"| {n} | {d['params_m']-b['params_m']:+.2f} | {d['gflops']-b['gflops']:+.2f} | "
                    f"{(d['P']-b['P'])*100:+.2f}% | {(d['R']-b['R'])*100:+.2f}% | {(d['F1']-b['F1'])*100:+.2f}% | "
                    f"{(d['mAP50']-b['mAP50'])*100:+.2f}% | {(d['mAP75']-b['mAP75'])*100:+.2f}% | "
                    f"{(d['mAP50_95']-b['mAP50_95'])*100:+.2f}% | {df16:+.1f}% | {df32:+.1f}% |"
                )

    lines += [
        "\n### 4. IoU 梯度定位精度（AP50 → AP95）",
        "| 模型 | AP50 | AP55 | AP60 | AP65 | AP70 | AP75 | AP80 | AP85 | AP90 | AP95 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for n in names:
        vals = " | ".join(f"{v:.4f}" for v in results[n]["ap_ious"])
        lines.append(f"| {n} | {vals} |")

    md = "\n".join(lines) + "\n"
    (out_dir / "eval_summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
