#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Zero-Training Single-GPU Speed, Params, GFLOPs & Algebraic Fuse Gate for UAV_Scratch8_Suite."""
from __future__ import annotations

import argparse
import copy
import gc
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
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils.torch_utils import get_flops, get_num_params

from UAV_Scratch8_Suite import ALL_8_SCRATCH_EXPS, register_uav_scratch8_backbones
from UAV_Scratch8_Suite.prepare_configs import generate_configs


@torch.no_grad()
def _bench_cuda_events(
    model: torch.nn.Module,
    imgsz: int,
    batch: int,
    dtype: torch.dtype,
    device: torch.device,
    warmup: int = 25,
    iters: int = 80,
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
    g = float(get_flops(copy.deepcopy(m_fused).cpu().float(), imgsz=imgsz))
    if g <= 0.0:
        try:
            from torch.utils.flop_counter import FlopCounterMode

            mc = copy.deepcopy(m_fused).cpu().float().eval()
            with torch.no_grad(), FlopCounterMode(display=False) as fc:
                _ = mc(torch.zeros((1, 3, imgsz, imgsz), dtype=torch.float32))
            g = float(fc.get_total_flops()) / 1e9
        except Exception:
            pass
    return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--nc", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--min-params", type=float, default=9.0)
    ap.add_argument("--max-params", type=float, default=13.0)
    ap.add_argument("--max-gflops", type=float, default=48.0)
    ap.add_argument("--max-lat-ratio", type=float, default=1.05)
    ap.add_argument("--max-fuse-diff", type=float, default=1e-4)
    ap.add_argument("--out", default="Final_UAV_Scratch8/DUT-Anti-UAV/_speed_gate.json")
    args = ap.parse_args()

    register_uav_scratch8_backbones()
    generate_configs()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device={dev} | Zero-Pretraining Scratch8 Gate", flush=True)

    models_fused: dict[str, torch.nn.Module] = {}
    stats: dict[str, dict] = {}

    for name in ALL_8_SCRATCH_EXPS:
        cfg = SUITE_DIR / "configs" / f"{name}.yaml"
        print(f"[BUILD] {name} ...", flush=True)
        m = RTDETRDetectionModel(cfg=str(cfg), ch=3, nc=args.nc, verbose=False)
        x_chk = torch.randn(2, 3, args.imgsz, args.imgsz)
        # Warm BN stats once in train mode so folding tests non-trivial running_mean/running_var!
        if name != "00_Baseline_R18":
            m.model[0].train()
            with torch.no_grad():
                _ = m.model[0](x_chk)
        m.eval()
        with torch.no_grad():
            if name == "00_Baseline_R18":
                yb = x_chk[:1]
                for i in range(8):
                    yb = m.model[i](yb)
                bb_before = [yb.detach().clone()]
            else:
                bb_before = [t.detach().clone() for t in m.model[0](x_chk[:1])]
            _ = m(x_chk[:1])
            m.fuse(verbose=False)
            if name == "00_Baseline_R18":
                ya = x_chk[:1]
                for i in range(8):
                    ya = m.model[i](ya)
                bb_after = [ya.detach().clone()]
            else:
                bb_after = [t.detach().clone() for t in m.model[0](x_chk[:1])]
            _ = m(x_chk[:1])
        max_diff = max(float((a - b).abs().max().item()) for a, b in zip(bb_before, bb_after))

        bb_p = (
            sum(get_num_params(m.model[i]) for i in range(8)) / 1e6
            if name == "00_Baseline_R18"
            else get_num_params(m.model[0]) / 1e6
        )
        params_m = get_num_params(m) / 1e6
        gflops = _compute_gflops(m, args.imgsz)
        n_mods = len(list(m.modules()))
        stats[name] = dict(bb_params_m=bb_p, params_m=params_m, gflops=gflops, n_mods=n_mods, fuse_max_diff=max_diff)
        models_fused[name] = m
        gc.collect()

    names = list(ALL_8_SCRATCH_EXPS)
    if dev.type == "cuda":
        fp16_16 = {n: [] for n in names}
        fp16_1 = {n: [] for n in names}
        fp32_1 = {n: [] for n in names}
        for rep in range(args.repeat):
            order = names if rep % 2 == 0 else list(reversed(names))
            for n in order:
                fp16_16[n].append(_bench_cuda_events(models_fused[n], args.imgsz, 16, torch.float16, dev))
                fp16_1[n].append(_bench_cuda_events(models_fused[n], args.imgsz, 1, torch.float16, dev))
                fp32_1[n].append(_bench_cuda_events(models_fused[n], args.imgsz, 1, torch.float32, dev))
        for n in names:
            a, b, c = statistics.median(fp16_16[n]), statistics.median(fp16_1[n]), statistics.median(fp32_1[n])
            stats[n].update(
                fp16_b16_ms=a,
                fp16_b16_fps=1000.0 / a,
                fp16_b1_ms=b,
                fp16_b1_fps=1000.0 / b,
                fp32_b1_ms=c,
                fp32_b1_fps=1000.0 / c,
            )

    r18 = stats["00_Baseline_R18"]
    print("\n### Zero-Training Scratch-8 Speed & FLOPs Gate (fused, 640x640, nc=1)")
    print(
        "| 模型 | BB(M) | Params(M) | GFLOPs | Modules | FuseDiff | FP16 b16 (ms/FPS) | FP16 b1 (ms/FPS) | FP32 b1 (ms/FPS) | Gate |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for n in names:
        d = stats[n]
        if dev.type == "cuda":
            r16 = d["fp16_b16_ms"] / r18["fp16_b16_ms"]
            r32 = d["fp32_b1_ms"] / r18["fp32_b1_ms"]
            d["lat_ratio_fp16_b16"] = r16
            d["lat_ratio_fp32_b1"] = r32
            if n == "00_Baseline_R18":
                gate = "REF"
            else:
                ok = (
                    (args.min_params <= d["params_m"] <= args.max_params)
                    and (d["gflops"] <= args.max_gflops)
                    and (r16 <= args.max_lat_ratio)
                    and (r32 <= args.max_lat_ratio)
                    and (d["fuse_max_diff"] < args.max_fuse_diff)
                )
                gate = f"PASS ({r16:.2f}x/{r32:.2f}x)" if ok else f"OVER ({r16:.2f}x/{r32:.2f}x)"
            d["gate"] = gate
            print(
                f"| {n} | {d['bb_params_m']:.2f} | {d['params_m']:.2f} | {d['gflops']:.2f} | {d['n_mods']} | "
                f"{d['fuse_max_diff']:.2e} | {d['fp16_b16_ms']:.2f}/{d['fp16_b16_fps']:.1f} | "
                f"{d['fp16_b1_ms']:.2f}/{d['fp16_b1_fps']:.1f} | {d['fp32_b1_ms']:.2f}/{d['fp32_b1_fps']:.1f} | {gate} |"
            )
        else:
            print(
                f"| {n} | {d['bb_params_m']:.2f} | {d['params_m']:.2f} | {d['gflops']:.2f} | {d['n_mods']} | "
                f"{d['fuse_max_diff']:.2e} | CPU | CPU | CPU | - |"
            )

    out_p = (REPO_ROOT / args.out).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
