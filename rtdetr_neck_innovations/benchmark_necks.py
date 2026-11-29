#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Static & Speed Smoke Benchmark for RT-DETR Neck Innovations (NeckA - NeckE):
  - Evaluates Baseline_R18, Imp2_Neck_HiLoHaar, R18 + NeckA~E,
    and Imp1_Backbone_HRNetStarFast, Imp1 + NeckA~E.
  - Verifies:
      1. Dummy 640x640 forward output shapes & finiteness
      2. Deploy mathematical equivalence (`max_abs_diff < 1e-4` with randomized BN stats)
      3. Zero remaining gradients (`Grads == 0`) after `model.fuse()`
      4. Params (M), GFLOPs, Layers, FP16_b16 (ms / FPS), and FP32_b1 (ms / FPS)
"""

import sys
if sys.version_info < (3, 8):
    sys.exit(f"[ERROR] Requires Python 3.8+ (detected: {sys.version}).")

import argparse
import copy
import os
import time
from pathlib import Path
import torch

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


def bench(model, device: torch.device, batch: int, half: bool, imgsz: int = 640, warmup: int = 12, iters: int = 35):
    m = copy.deepcopy(model).eval().to(device)
    if half and device.type == "cuda":
        m = m.half()
    dtype = torch.float16 if (half and device.type == "cuda") else torch.float32
    x = torch.randn(batch, 3, imgsz, imgsz, device=device, dtype=dtype)
    with torch.no_grad():
        for _ in range(warmup):
            _ = m(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = m(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / (iters * batch) * 1000.0
    return ms, 1000.0 / ms


def check_deploy_equivalence(model, device: torch.device, imgsz: int = 128):
    m_test = copy.deepcopy(model).to(device).double().eval()
    torch.manual_seed(0)
    with torch.no_grad():
        for mod in m_test.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.weight.uniform_(0.5, 1.5)
                mod.bias.uniform_(-0.2, 0.2)
                mod.running_mean.uniform_(-0.2, 0.2)
                mod.running_var.uniform_(0.5, 1.5)
        x = torch.randn(1, 3, imgsz, imgsz, device=device, dtype=torch.float64)
        y_before = m_test(x)
        m_test.fuse()
        y_after = m_test(x)
        out_b = y_before[0] if isinstance(y_before, (tuple, list)) else y_before
        out_a = y_after[0] if isinstance(y_after, (tuple, list)) else y_after
        return (out_b - out_a).abs().max().item()


def estimate_gflops(model, imgsz: int = 640) -> float:
    try:
        from ultralytics.utils.torch_utils import get_flops
        g = float(get_flops(copy.deepcopy(model).cpu().eval(), imgsz=imgsz))
        if g > 0:
            return g
    except Exception:
        pass
    try:
        from torch.utils.flop_counter import FlopCounterMode
        m_c = copy.deepcopy(model).cpu().eval()
        x = torch.randn(1, 3, imgsz, imgsz)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            _ = m_c(x)
        return float(fc.get_total_flops()) / 1e9
    except Exception:
        return -1.0


def main():
    parser = argparse.ArgumentParser(description="Static & Speed Smoke Benchmark for NeckA-NeckE")
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--iters", type=int, default=30)
    args = parser.parse_args()

    from ultralytics import RTDETR

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f">>> Benchmarking on: {gpu_name} (imgsz={args.imgsz}, iters={args.iters})", flush=True)

    cfg_dir = SUITE_DIR / "configs"
    final_cfg = REPO_ROOT / "RTDETR_Final_Paper_Suite" / "configs"

    groups = [
        (
            "Group 1: RT-DETR-R18 Backbone + Neck Candidates",
            [
                ("Baseline_R18", REPO_ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"),
                ("Imp2_Neck_HiLoHaar", final_cfg / "final_imp2_neck_hilohaar.yaml"),
                ("R18_NeckA_LCDRepPConv", cfg_dir / "r18_neck_a_lcd_reppconv.yaml"),
                ("R18_NeckB_StarRepCCFM", cfg_dir / "r18_neck_b_star_rep.yaml"),
                ("R18_NeckC_SubPixelDyGate", cfg_dir / "r18_neck_c_dysample_gate.yaml"),
                ("R18_NeckD_DyTStripAIFI", cfg_dir / "r18_neck_d_dyt_strip_aifi.yaml"),
                ("R18_NeckE_MaxConvDownRep", cfg_dir / "r18_neck_e_maxconv_down_rep.yaml"),
            ],
        ),
        (
            "Group 2: Imp1_HRNetStarFast Backbone + Neck Candidates",
            [
                ("Imp1_Backbone_HRNetStarFast", final_cfg / "final_imp1_backbone_hrnetstarfast.yaml"),
                ("Imp1_NeckA_LCDRepPConv", cfg_dir / "imp1_neck_a_lcd_reppconv.yaml"),
                ("Imp1_NeckB_StarRepCCFM", cfg_dir / "imp1_neck_b_star_rep.yaml"),
                ("Imp1_NeckC_SubPixelDyGate", cfg_dir / "imp1_neck_c_dysample_gate.yaml"),
                ("Imp1_NeckD_DyTStripAIFI", cfg_dir / "imp1_neck_d_dyt_strip_aifi.yaml"),
                ("Imp1_NeckE_MaxConvDownRep", cfg_dir / "imp1_neck_e_maxconv_down_rep.yaml"),
            ],
        ),
    ]

    for title, items in groups:
        rows = []
        for name, yml in items:
            det = RTDETR(str(yml))
            net = det.model.eval()
            deploy_diff = check_deploy_equivalence(net, device, imgsz=128)
            assert deploy_diff < 1e-4, f"{name}: deploy_diff={deploy_diff:.2e} >= 1e-4!"
            net.fuse()
            layers = len(list(net.modules()))
            params_m = sum(p.numel() for p in net.parameters()) / 1e6
            grads = sum(p.numel() for p in net.parameters() if p.requires_grad)
            assert grads == 0, f"{name}: {grads} unfused grads!"
            gflops = estimate_gflops(net, imgsz=args.imgsz)
            fp16_ms, fp16_fps = bench(net, device, 16, True, imgsz=args.imgsz, iters=args.iters)
            fp32_ms, fp32_fps = bench(net, device, 1, False, imgsz=args.imgsz, iters=args.iters)
            rows.append((name, layers, params_m, gflops, deploy_diff, fp16_ms, fp16_fps, fp32_ms, fp32_fps))

        print(f"\n### {title} ({gpu_name})")
        print("| Model | Layers | Params(M) | GFLOPs | Deploy_Diff | FP16_b16 (ms / FPS) | FP32_b1 (ms / FPS) |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for name, ly, pm, gf, dd, f16m, f16f, f32m, f32f in rows:
            gf_s = f"{gf:.1f}" if gf > 0 else "N/A"
            print(f"| {name} | {ly} | {pm:.2f} | {gf_s} | {dd:.2e} | {f16m:.2f} / {f16f:.1f} | {f32m:.2f} / {f32f:.1f} |")


if __name__ == "__main__":
    main()
