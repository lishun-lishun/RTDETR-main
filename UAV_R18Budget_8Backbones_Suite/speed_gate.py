#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Zero-Training Paired Single-GPU Speed, R18-Budget Complexity, Algebraic Fuse & Step-1 Gradient Gate."""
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
import torch.nn as nn
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils.torch_utils import get_flops, get_num_params

from UAV_R18Budget_8Backbones_Suite import ALL_8_R18BUDGET_EXPS, ALL_WITH_R18_EXPS, register_uav_r18budget_backbones
from UAV_R18Budget_8Backbones_Suite.prepare_configs import generate_configs


@torch.no_grad()
def _bench_once(
    model_cpu: torch.nn.Module,
    x: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
    warmup: int = 10,
    iters: int = 25,
) -> float:
    m = copy.deepcopy(model_cpu).to(device=device, dtype=dtype).eval()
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
    ms_per_img = (s_ev.elapsed_time(e_ev) / iters) / int(x.shape[0])
    del m
    torch.cuda.empty_cache()
    return ms_per_img


@torch.no_grad()
def _bench_paired_abba(
    cand_cpu: torch.nn.Module,
    ref_cpu: torch.nn.Module,
    x: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
    rounds: int = 2,
) -> tuple[float, float]:
    """ABBA paired measurement (`Cand -> Ref -> Ref -> Cand`) with pre-allocated input tensor."""
    c_list, r_list = [], []
    for _ in range(rounds):
        c_list.append(_bench_once(cand_cpu, x, dtype, device))
        r_list.append(_bench_once(ref_cpu, x, dtype, device))
        r_list.append(_bench_once(ref_cpu, x, dtype, device))
        c_list.append(_bench_once(cand_cpu, x, dtype, device))
    return statistics.median(c_list), statistics.median(r_list)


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


def _measure_step1_spatial_grad_norm(m: torch.nn.Module, name: str, x_in: torch.Tensor) -> float:
    mc = copy.deepcopy(m).train()
    mc.zero_grad(set_to_none=True)
    if name == "00_Baseline_R18":
        y = x_in
        outs = []
        for i in range(8):
            y = mc.model[i](y)
            if i in (5, 6, 7):
                outs.append(y)
        bb_mods = [mc.model[i] for i in range(8)]
    else:
        outs = list(mc.model[0](x_in))
        bb_mods = [mc.model[0]]
    loss = sum(t.pow(2).mean() for t in outs)
    loss.backward()
    gnorms = []
    for root in bb_mods:
        for mod in root.modules():
            if isinstance(mod, nn.Conv2d) and mod.weight.grad is not None:
                if mod.kernel_size[0] >= 3 or mod.kernel_size[1] >= 3:
                    gnorms.append(float(mod.weight.grad.norm().item()))
    del mc
    return statistics.mean(gnorms) if gnorms else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--nc", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=2, help="Number of ABBA 4-run rounds")
    ap.add_argument("--max-params", type=float, default=19.88, help="Must be <= R18 (19.87M)")
    ap.add_argument("--max-gflops", type=float, default=58.05, help="Must be <= R18 (58.01G)")
    ap.add_argument("--max-lat-ratio", type=float, default=1.05)
    ap.add_argument("--max-fuse-diff", type=float, default=1e-4)
    ap.add_argument("--out", default="Final_UAV_R18Budget8/DUT-Anti-UAV/_speed_gate.json")
    args = ap.parse_args()

    register_uav_r18budget_backbones()
    generate_configs()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device={dev} | Paired ABBA R18-Budget Scratch-8 Gate", flush=True)

    torch.manual_seed(0)
    x_chk = torch.randn(2, 3, args.imgsz, args.imgsz)
    models_fused: dict[str, torch.nn.Module] = {}
    stats: dict[str, dict] = {}

    for name in ALL_WITH_R18_EXPS:
        cfg = SUITE_DIR / "configs" / f"{name}.yaml"
        print(f"[BUILD] {name} ...", flush=True)
        m = RTDETRDetectionModel(cfg=str(cfg), ch=3, nc=args.nc, verbose=False)
        grad_norm = _measure_step1_spatial_grad_norm(m, name, x_chk)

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
        stats[name] = dict(
            bb_params_m=bb_p,
            params_m=params_m,
            gflops=gflops,
            n_mods=n_mods,
            fuse_max_diff=max_diff,
            step1_grad_norm=grad_norm,
        )
        models_fused[name] = m.cpu()
        gc.collect()

    ref_cpu = models_fused["00_Baseline_R18"]
    r18_16_all, r18_32_all = [], []
    if dev.type == "cuda":
        x_fp16_b16 = torch.randn(16, 3, args.imgsz, args.imgsz, device=dev, dtype=torch.float16)
        x_fp32_b1 = torch.randn(1, 3, args.imgsz, args.imgsz, device=dev, dtype=torch.float32)
        for n in ALL_8_R18BUDGET_EXPS:
            c16, r16 = _bench_paired_abba(models_fused[n], ref_cpu, x_fp16_b16, torch.float16, dev, args.repeat)
            c32, r32 = _bench_paired_abba(models_fused[n], ref_cpu, x_fp32_b1, torch.float32, dev, args.repeat)
            r18_16_all.append(r16)
            r18_32_all.append(r32)
            stats[n].update(
                fp16_b16_ms=c16,
                fp16_b16_fps=1000.0 / c16,
                ref_fp16_b16_ms=r16,
                fp32_b1_ms=c32,
                fp32_b1_fps=1000.0 / c32,
                ref_fp32_b1_ms=r32,
                lat_ratio_fp16_b16=c16 / r16,
                lat_ratio_fp32_b1=c32 / r32,
            )
        m16 = statistics.median(r18_16_all)
        m32 = statistics.median(r18_32_all)
        stats["00_Baseline_R18"].update(
            fp16_b16_ms=m16,
            fp16_b16_fps=1000.0 / m16,
            fp32_b1_ms=m32,
            fp32_b1_fps=1000.0 / m32,
            lat_ratio_fp16_b16=1.0,
            lat_ratio_fp32_b1=1.0,
        )

    r18 = stats["00_Baseline_R18"]
    print("\n### R18-Budget Scratch-8 Paired ABBA Speed, Complexity & Gradient Gate (fused, 640x640, nc=1)")
    print(
        "| 模型 | BB(M) | Params(M) | GFLOPs | Mods | FuseDiff | Step1Grad | FP16 b16 (ms/FPS) | FP32 b1 (ms/FPS) | Gate |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for n in ALL_WITH_R18_EXPS:
        d = stats[n]
        gr = d["step1_grad_norm"] / max(r18["step1_grad_norm"], 1e-8)
        d["grad_ratio_vs_r18"] = gr
        if dev.type == "cuda":
            r16 = d["lat_ratio_fp16_b16"]
            r32 = d["lat_ratio_fp32_b1"]
            if n == "00_Baseline_R18":
                gate = "REF (1.00x/1.00x)"
            else:
                ok = (
                    (d["params_m"] <= args.max_params)
                    and (d["gflops"] <= args.max_gflops)
                    and (r16 <= args.max_lat_ratio)
                    and (r32 <= args.max_lat_ratio)
                    and (d["fuse_max_diff"] < args.max_fuse_diff)
                )
                gate = f"PASS ({r16:.2f}x/{r32:.2f}x)" if ok else f"OVER ({r16:.2f}x/{r32:.2f}x)"
            d["gate"] = gate
            print(
                f"| {n} | {d['bb_params_m']:.2f} | {d['params_m']:.2f} | {d['gflops']:.2f} | {d['n_mods']} | "
                f"{d['fuse_max_diff']:.2e} | {gr:.2f}x | {d['fp16_b16_ms']:.2f}/{d['fp16_b16_fps']:.1f} | "
                f"{d['fp32_b1_ms']:.2f}/{d['fp32_b1_fps']:.1f} | {gate} |"
            )

    out_p = (REPO_ROOT / args.out).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
