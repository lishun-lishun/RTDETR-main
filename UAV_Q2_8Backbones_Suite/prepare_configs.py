#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate single-factor RT-DETR configs for UAV_Q2_8Backbones_Suite & run full GPU smoke/speed verification."""
from __future__ import annotations

import argparse
import copy
import os
import sys
import tempfile
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

import torch
import yaml
from ultralytics import RTDETR
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils.torch_utils import get_flops, get_num_params

from UAV_Q2_8Backbones_Suite import Q2_EXP_SPECS, register_uav_q2_backbones

# 100% Untouched Native RT-DETR Neck + Decoder (exact same head as 01_Baseline_R18 and 02_Baseline_HRNet)
NATIVE_RTDETR_HEAD = [
    [-1, 1, "Conv", [256, 1, 1, "None", 1, 1, False]],
    [-1, 1, "AIFI", [1024, 8]],
    [-1, 1, "Conv", [256, 1, 1]],
    [-1, 1, "nn.Upsample", ["None", 2, "nearest"]],
    [2, 1, "Conv", [256, 1, 1, "None", 1, 1, False]],
    [[-2, -1], 1, "Concat", [1]],
    [-1, 3, "RepC3", [256, 0.5]],
    [-1, 1, "Conv", [256, 1, 1]],
    [-1, 1, "nn.Upsample", ["None", 2, "nearest"]],
    [1, 1, "Conv", [256, 1, 1, "None", 1, 1, False]],
    [[-2, -1], 1, "Concat", [1]],
    [-1, 3, "RepC3", [256, 0.5]],
    [-1, 1, "Conv", [256, 3, 2]],
    [[-1, 10], 1, "Concat", [1]],
    [-1, 3, "RepC3", [256, 0.5]],
    [-1, 1, "Conv", [256, 3, 2]],
    [[-1, 6], 1, "Concat", [1]],
    [-1, 3, "RepC3", [256, 0.5]],
    [[15, 18, 21], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]],
]


def build_multi_out_yaml(backbone_cls: str, args_list: list) -> dict:
    return {
        "nc": 80,
        "scales": {"l": [1.0, 1.0, 1024]},
        "backbone": [
            [-1, 1, backbone_cls, args_list],
            [0, 1, "HRNetFeature", [0]],
            [0, 1, "HRNetFeature", [1]],
            [0, 1, "HRNetFeature", [2]],
        ],
        "head": copy.deepcopy(NATIVE_RTDETR_HEAD),
    }


def generate_configs() -> Path:
    cfg_dir = SUITE_DIR / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    # Copy exact 01_Baseline_R18 reference config
    r18_src = REPO_ROOT / "ultralytics" / "cfg" / "models" / "rt-detr" / "rtdetr-r18.yaml"
    if r18_src.is_file():
        (cfg_dir / "00_Baseline_R18.yaml").write_text(r18_src.read_text(encoding="utf-8"), encoding="utf-8")

    # Exact 02_Baseline_HRNet reference config
    hr_cfg = build_multi_out_yaml("BaseHRNetV2W18", [True])
    (cfg_dir / "00_Baseline_HRNet.yaml").write_text(
        yaml.safe_dump(hr_cfg, sort_keys=False), encoding="utf-8"
    )

    for exp_name, (cls_name, _variant, desc) in Q2_EXP_SPECS.items():
        cfg = build_multi_out_yaml(cls_name, [True])
        header = f"# {exp_name}: {desc}\n# Fair Single-Factor Backbone Ablation (Native RT-DETR Neck + Native GIoU)\n"
        out_p = cfg_dir / f"{exp_name}.yaml"
        out_p.write_text(header + yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        print(f"[CFG] Wrote {out_p.relative_to(REPO_ROOT)}")
    return cfg_dir


@torch.no_grad()
def _bench_ms(model: torch.nn.Module, imgsz: int, batch: int, dtype: torch.dtype, dev: torch.device,
              warmup: int = 25, iters: int = 80) -> float:
    m = copy.deepcopy(model).to(device=dev, dtype=dtype).eval()
    x = torch.randn(batch, 3, imgsz, imgsz, device=dev, dtype=dtype)
    for _ in range(warmup):
        _ = m(x)
    torch.cuda.synchronize(dev)
    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    s_ev.record()
    for _ in range(iters):
        _ = m(x)
    e_ev.record()
    torch.cuda.synchronize(dev)
    ms = (s_ev.elapsed_time(e_ev) / iters) / batch
    del m, x
    torch.cuda.empty_cache()
    return ms


def _compute_gflops(m_fused: torch.nn.Module, imgsz: int = 640) -> float:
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


def run_smoke(cfg_dir: Path, device_str: str, run_bench: bool = True) -> None:
    register_uav_q2_backbones()
    dev = torch.device(device_str if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = False

    print(f"\n==================== SMOKE & DEPLOY VERIFICATION ON {dev} ====================")
    rows = []

    for exp_name in Q2_EXP_SPECS.keys():
        cfg_path = cfg_dir / f"{exp_name}.yaml"
        m = RTDETRDetectionModel(str(cfg_path), nc=1, ch=3, verbose=False).to(dev)
        x_eval = torch.randn(2, 3, 640, 640, device=dev)

        # 1. Warm up backbone BN stats cleanly in FP32, then verify exact backbone & full-model fuse() equivalence
        m.model[0].train()
        with torch.no_grad():
            _ = m.model[0](x_eval)
        m.eval()
        with torch.no_grad():
            bb_pre = m.model[0](x_eval)
            y_pre = m(x_eval)
            y_pre = y_pre[0] if isinstance(y_pre, (list, tuple)) else y_pre

            m_fused = copy.deepcopy(m).fuse(verbose=False).eval()
            bb_post = m_fused.model[0](x_eval)
            y_post = m_fused(x_eval)
            y_post = y_post[0] if isinstance(y_post, (list, tuple)) else y_post

            bb_err = max((a - b).abs().max().item() for a, b in zip(bb_pre, bb_post))
            full_err = (y_pre - y_post).abs().max().item()
        if bb_err >= 1e-4:
            raise RuntimeError(f"[BB FUSE FAIL] {exp_name}: bb_err={bb_err:.2e} >= 1e-4")

        # 2. Checkpoint save -> RTDETR(ckpt) -> model.fuse() roundtrip check (FP32 exactness)
        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "test_best.pt"
            torch.save({"model": copy.deepcopy(m).cpu().float(), "train_args": {"model": str(cfg_path)}}, ckpt_p)
            det = RTDETR(str(ckpt_p))
            det_fused = det.model.to(dev).float().eval().fuse(verbose=False)
            with torch.no_grad():
                bb_rt = det_fused.model[0](x_eval)
                rt_err = max((a - b).abs().max().item() for a, b in zip(bb_post, bb_rt))
        if rt_err >= 1e-4:
            raise RuntimeError(f"[ROUNDTRIP FAIL] {exp_name}: rt_err={rt_err:.2e} >= 1e-4")

        # 3. AMP forward + real RT-DETR Criterion backward gradient check
        m.train()
        m.args = type(
            "Args",
            (),
            {"box": 7.5, "cls": 0.5, "dfl": 1.5, "nc": 1},
        )()
        batch = {
            "img": x_eval,
            "batch_idx": torch.tensor([0, 1], device=dev, dtype=torch.long),
            "cls": torch.tensor([[0.0], [0.0]], device=dev),
            "bboxes": torch.tensor([[0.5, 0.5, 0.02, 0.02], [0.3, 0.7, 0.015, 0.015]], device=dev),
        }
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
            loss, _ = m.loss(batch)
            total_loss = loss.sum()
        total_loss.backward()
        bb_grads = [
            p.grad.detach().abs().mean().item()
            for p in m.model[0].parameters()
            if p.requires_grad and p.grad is not None
        ]
        if not bb_grads or not all(torch.isfinite(torch.tensor(bb_grads))):
            raise RuntimeError(f"[GRAD FAIL] {exp_name} invalid backbone gradients!")

        bb_p = get_num_params(m_fused.model[0]) / 1e6
        full_p = get_num_params(m_fused) / 1e6
        full_g = _compute_gflops(m_fused, imgsz=640)
        n_mods = len(list(m_fused.modules()))

        ms16_b16, ms32_b1 = 0.0, 0.0
        if run_bench and dev.type == "cuda":
            ms16_b16 = _bench_ms(m_fused, 640, 16, torch.float16, dev)
            ms32_b1 = _bench_ms(m_fused, 640, 1, torch.float32, dev)

        print(
            f"[SMOKE OK] {exp_name:24s} | BB={bb_p:4.2f}M | Full={full_p:5.2f}M / {full_g:5.2f}G | "
            f"Mods={n_mods:3d} | bb_err={bb_err:.2e} | full_err={full_err:.2e} | rt_err={rt_err:.2e} | "
            f"FP16_b16={ms16_b16:.2f}ms | FP32_b1={ms32_b1:.2f}ms",
            flush=True,
        )
        rows.append((exp_name, bb_p, full_p, full_g, n_mods, ms16_b16, ms32_b1))

    if run_bench and dev.type == "cuda":
        print("\n==================== PAIRED BASELINE SPEED COMPARISON ====================")
        ref_cfgs = [
            ("00_Baseline_R18", cfg_dir / "00_Baseline_R18.yaml"),
            ("00_Baseline_HRNet", cfg_dir / "00_Baseline_HRNet.yaml"),
            ("03_Ref_Exp32_Abl", REPO_ROOT / "Exp32_Original_8Exp_Suite" / "configs" / "03_Imp1_Exp32_Backbone.yaml"),
        ]
        for rname, rpath in ref_cfgs:
            if not rpath.is_file():
                continue
            rm = RTDETRDetectionModel(str(rpath), nc=1, ch=3, verbose=False).to(dev).eval().fuse(verbose=False)
            bb_p = (
                sum(get_num_params(rm.model[i]) for i in range(8)) / 1e6
                if "R18" in rname
                else get_num_params(rm.model[0]) / 1e6
            )
            full_p = get_num_params(rm) / 1e6
            full_g = _compute_gflops(rm, imgsz=640)
            n_mods = len(list(rm.modules()))
            ms16 = _bench_ms(rm, 640, 16, torch.float16, dev)
            ms32 = _bench_ms(rm, 640, 1, torch.float32, dev)
            print(
                f"[REF]      {rname:24s} | BB={bb_p:4.2f}M | Full={full_p:5.2f}M / {full_g:5.2f}G | "
                f"Mods={n_mods:3d} | FP16_b16={ms16:.2f}ms ({1000.0/ms16:5.1f} FPS) | "
                f"FP32_b1={ms32:.2f}ms ({1000.0/ms32:4.1f} FPS)"
            )
        for exp_name, bb_p, full_p, full_g, n_mods, ms16, ms32 in rows:
            print(
                f"[OURS]     {exp_name:24s} | BB={bb_p:4.2f}M | Full={full_p:5.2f}M / {full_g:5.2f}G | "
                f"Mods={n_mods:3d} | FP16_b16={ms16:.2f}ms ({1000.0/ms16:5.1f} FPS) | "
                f"FP32_b1={ms32:.2f}ms ({1000.0/ms32:4.1f} FPS)"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run full forward/backward/fuse/roundtrip/latency verification")
    ap.add_argument("--no-bench", action="store_true", help="Skip CUDA-Event speed benchmark during smoke")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    cfg_dir = generate_configs()
    if args.smoke:
        run_smoke(cfg_dir, args.device, run_bench=(not args.no_bench))


if __name__ == "__main__":
    main()
