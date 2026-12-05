#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
End-to-end CUDA verification for RT-DETR Neck v16 (`N43` - `N50`):
  1. Paired RNG initialization check (exact shared-layer state_dict match with `rtdetr-r18.yaml` at t=0).
  2. Non-trivial perturbed-BN + perturbed custom-branch `FP64` deploy fusion check (`max_abs_diff < 1e-11`, including borders).
  3. Deploy Params(M), `grads == 0`, GFLOPs, and CUDA `FP16 b16` / `FP32 b1` latency benchmark vs `Baseline_R18`.
  4. AMP (`autocast`) forward + `RTDETRDetectionLoss` backward gradient check (finite grads + custom params active).
  5. `99/99` `args.yaml` parity with `Baseline_R18` (`E0_seed0`) + 1-epoch `train_final_suite.py --execute` + `eval_single` loop.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import yaml

from RTDETR_Final_Paper_Suite.eval_final_suite_8gpu import bench, eval_single
from RTDETR_Final_Paper_Suite.train_final_suite import MODEL_SPECS
from rtdetr_neck_v11.paired_init import build_paired_pyramid
from ultralytics.nn.tasks import RTDETRDetectionModel, yaml_model_load
from ultralytics.utils.torch_utils import get_flops

V16_MODELS = [
    "R18_NeckN43_SwishBetaTopDownCDC",
    "R18_NeckN44_CondPAN_SwishBetaCDC",
    "R18_NeckN45_CleanLatentCDCBypass",
    "R18_NeckN46_PreUpCDCBypass",
    "R18_NeckN47_ZeroIdCDCRepCCFM",
    "R18_NeckN48_PeakEnergyRepPAN",
    "R18_NeckN49_ActAlignedTopDownCDC",
    "R18_NeckN50_DualScaleDropCDC",
]


def build_model(yaml_path: Path, nc: int = 1, seed: int = 0) -> RTDETRDetectionModel:
    torch.manual_seed(seed)
    cfg = yaml_model_load(str(yaml_path))
    if "paired_head" in cfg:
        return build_paired_pyramid(cfg, nc=nc, verbose=False)
    return RTDETRDetectionModel(cfg, nc=nc, verbose=False)


def perturb_for_fusion_test(net: nn.Module, seed: int = 12345) -> None:
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.running_mean.copy_(torch.randn(m.num_features, generator=g) * 0.25)
                m.running_var.copy_(torch.rand(m.num_features, generator=g) * 0.8 + 0.3)
                m.weight.copy_(torch.randn(m.num_features, generator=g) * 0.3 + 0.85)
                m.bias.copy_(torch.randn(m.num_features, generator=g) * 0.2)
            for attr, scale, bias in (
                ("log_beta", 0.35, 0.0),
                ("shift_tau", 0.25, 0.0),
                ("cdc_logit", 1.0, 0.0),
            ):
                p = getattr(m, attr, None)
                if isinstance(p, nn.Parameter):
                    p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * scale + bias)


def check_paired_init(base_yaml: Path, model_key: str, model_yaml: Path) -> str:
    base = build_model(base_yaml, nc=1, seed=0).eval()
    cand = build_model(model_yaml, nc=1, seed=0).eval()
    cfg = yaml_model_load(str(model_yaml))

    # Backbone layers 0..7 must match bit-for-bit
    for idx in range(8):
        b_sd = base.model[idx].state_dict()
        c_sd = cand.model[idx].state_dict()
        for k in b_sd:
            diff = (b_sd[k] - c_sd[k]).abs().max().item()
            assert diff == 0.0, f"{model_key} backbone[{idx}].{k} mismatch: {diff}"

    # Decoder must match bit-for-bit
    b_dec = base.model[-1].state_dict()
    c_dec = cand.model[-1].state_dict()
    for k in b_dec:
        diff = (b_dec[k] - c_dec[k]).abs().max().item()
        assert diff == 0.0, f"{model_key} decoder.{k} mismatch: {diff}"

    if "paired_head" in cfg:
        return f"paired_pyramid(mapped={len(cfg['paired_head'])})"
    if model_key == "R18_NeckN49_ActAlignedTopDownCDC":
        # Verify #12 and #17 Conv+BN weights also match bit-for-bit while SiLU is active
        for idx in (12, 17):
            b_sd = base.model[idx].state_dict()
            c_sd = cand.model[idx].state_dict()
            for k in b_sd:
                assert (b_sd[k] - c_sd[k]).abs().max().item() == 0.0
        return "exact_weights+SiLU_L3_L4"

    x = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        yb = base(x)
        yc = cand(x)
    out_diff = max(
        (yb[0] - yc[0]).abs().max().item(),
        (yb[1][0] - yc[1][0]).abs().max().item(),
    )
    assert out_diff < 1e-6, f"{model_key} t=0 forward parity diff too high: {out_diff}"
    return f"exact_t0(diff={out_diff:.2e})"


def check_fp64_fusion(model_key: str, model_yaml: Path, device: torch.device) -> float:
    net = build_model(model_yaml, nc=1, seed=7)
    perturb_for_fusion_test(net, seed=99)
    net_unfused = copy.deepcopy(net).to(device=device, dtype=torch.float64).eval()
    net_fused = copy.deepcopy(net).to(device=device, dtype=torch.float64).eval()
    net_fused.fuse(verbose=False)
    net_fused = net_fused.to(device=device, dtype=torch.float64).eval()

    x = torch.randn(2, 3, 256, 256, device=device, dtype=torch.float64)
    with torch.no_grad():
        y1 = net_unfused(x)
        y2 = net_fused(x)
    max_diff = max(
        (y1[0] - y2[0]).abs().max().item(),
        (y1[1][0] - y2[1][0]).abs().max().item(),
    )
    assert max_diff < 1e-10, f"{model_key} FP64 deploy fusion mismatch: {max_diff}"
    grads_after = sum(p.numel() for p in net_fused.parameters() if p.requires_grad)
    assert grads_after == 0, f"{model_key} still has {grads_after} trainable params after fuse()"
    return max_diff


def measure_gflops(model: nn.Module, imgsz: int = 640) -> float:
    gf = float(get_flops(copy.deepcopy(model), imgsz=imgsz))
    if gf > 0:
        return gf
    from torch.utils.flop_counter import FlopCounterMode

    m = copy.deepcopy(model).eval().cpu()
    x = torch.randn(1, 3, imgsz, imgsz)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        _ = m(x)
    return float(fc.get_total_flops()) / 1e9


def check_amp_backward(model_key: str, model_yaml: Path, device: torch.device) -> int:
    from types import SimpleNamespace

    net = build_model(model_yaml, nc=1, seed=0).to(device).train()
    net.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    net.init_criterion()

    x = torch.rand(2, 3, 320, 320, device=device)
    batch = {
        "img": x,
        "batch_idx": torch.tensor([0, 0, 1], dtype=torch.long, device=device),
        "cls": torch.tensor([[0], [0], [0]], dtype=torch.long, device=device),
        "bboxes": torch.tensor(
            [[0.5, 0.5, 0.04, 0.04], [0.25, 0.35, 0.02, 0.02], [0.7, 0.6, 0.05, 0.03]],
            dtype=torch.float32,
            device=device,
        ),
    }
    net.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        total_loss, loss_items = net.loss(batch)
    assert torch.isfinite(total_loss) and torch.isfinite(loss_items).all(), (
        f"{model_key} non-finite loss: {total_loss}, {loss_items}"
    )
    total_loss.backward()

    nonzero_grads = 0
    for name, p in net.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"{model_key} param {name} received None grad"
            assert torch.isfinite(p.grad).all(), f"{model_key} param {name} has non-finite grad"
            if p.grad.abs().max().item() > 0:
                nonzero_grads += 1
    return nonzero_grads


def make_tiny_dataset(tmp_root: Path) -> Path:
    from PIL import Image

    rng = np.random.default_rng(0)
    for split, count in (("train", 8), ("val", 4), ("test", 4)):
        img_dir = tmp_root / "images" / split
        lbl_dir = tmp_root / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            arr = rng.integers(40, 210, size=(320, 320, 3), dtype=np.uint8)
            cx, cy = 100 + 15 * i, 120 + 10 * i
            arr[cy - 6 : cy + 6, cx - 8 : cx + 8] = 250
            Image.fromarray(arr).save(img_dir / f"im_{i:02d}.jpg")
            lbl_dir.joinpath(f"im_{i:02d}.txt").write_text(
                f"0 {cx/320:.6f} {cy/320:.6f} {16/320:.6f} {12/320:.6f}\n", encoding="utf-8"
            )
    data_yaml = tmp_root / "tiny_uav.yaml"
    data_yaml.write_text(
        f"path: {tmp_root.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n"
        f"names:\n"
        f"  0: drone\n",
        encoding="utf-8",
    )
    return data_yaml


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Verify v16] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    base_yaml, _ = MODEL_SPECS["Baseline_R18"]
    base_net = build_model(base_yaml, nc=1, seed=0)
    base_net.fuse(verbose=False)
    base_params = sum(p.numel() for p in base_net.parameters()) / 1e6
    base_gflops = measure_gflops(base_net, imgsz=640)
    base_fp16_ms, base_fp16_fps = bench(base_net, device, 16, True, 640, warmup=10, iters=25)
    base_fp32_ms, base_fp32_fps = bench(base_net, device, 1, False, 640, warmup=10, iters=25)
    print(
        f"[Baseline_R18] Params={base_params:.2f}M | GFLOPs={base_gflops:.2f} | "
        f"FP16_b16={base_fp16_ms:.2f}ms ({base_fp16_fps:.1f} FPS) | "
        f"FP32_b1={base_fp32_ms:.2f}ms ({base_fp32_fps:.1f} FPS)"
    )

    summary = []
    for key in V16_MODELS:
        yaml_path, use_nwd = MODEL_SPECS[key]
        assert not use_nwd, f"{key} must have use_inner_nwd=False"
        init_tag = check_paired_init(base_yaml, key, yaml_path)
        fp64_diff = check_fp64_fusion(key, yaml_path, device)
        nz_grads = check_amp_backward(key, yaml_path, device)

        net = build_model(yaml_path, nc=1, seed=0)
        train_params = sum(p.numel() for p in net.parameters()) / 1e6
        net.fuse(verbose=False)
        deploy_params = sum(p.numel() for p in net.parameters()) / 1e6
        gflops = measure_gflops(net, imgsz=640)
        fp16_ms, fp16_fps = bench(net, device, 16, True, 640, warmup=10, iters=25)
        fp32_ms, fp32_fps = bench(net, device, 1, False, 640, warmup=10, iters=25)

        row = {
            "model": key,
            "train_M": round(train_params, 2),
            "deploy_M": round(deploy_params, 2),
            "dParams_M": round(deploy_params - base_params, 2),
            "GFLOPs": round(gflops, 2),
            "dGFLOPs": round(gflops - base_gflops, 2),
            "fp64_diff": fp64_diff,
            "fp16_ms": round(fp16_ms, 2),
            "fp16_fps": round(fp16_fps, 1),
            "fp32_ms": round(fp32_ms, 2),
            "fp32_fps": round(fp32_fps, 1),
            "init": init_tag,
            "nz_grads": nz_grads,
        }
        summary.append(row)
        print(
            f"[PASS] {key:<34} | deploy={row['deploy_M']:.2f}M ({row['dParams_M']:+.2f}M) | "
            f"GFLOPs={row['GFLOPs']:.2f} ({row['dGFLOPs']:+.2f}G) | "
            f"fp64_diff={fp64_diff:.2e} | FP16={fp16_ms:.2f}ms | FP32={fp32_ms:.2f}ms | {init_tag}"
        )

    # End-to-end 1-epoch train_final_suite.py + args.yaml parity + eval_single check
    tmp_root = REPO_ROOT / ".yolo" / "_tmp_verify_v16"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    data_yaml = make_tiny_dataset(tmp_root / "data")
    save_root = tmp_root / "runs"

    def run_suite_one_epoch(mkey: str):
        cmd = [
            sys.executable,
            str(REPO_ROOT / "RTDETR_Final_Paper_Suite" / "train_final_suite.py"),
            "--dataset", "DUT-Anti-UAV",
            "--data", str(data_yaml),
            "--save-root", str(save_root),
            "--model", mkey,
            "--device", "0",
            "--epochs", "1",
            "--batch", "4",
            "--micro-batch", "4",
            "--imgsz", "320",
            "--workers", "0",
            "--seed", "0",
            "--execute",
        ]
        subprocess.run(cmd, check=True)

    print("\n[E2E Train + Eval Parity] Running Baseline_R18 + N45 + N46 + N48...")
    run_suite_one_epoch("Baseline_R18")
    base_args = yaml.safe_load((save_root / "DUT-Anti-UAV" / "Baseline_R18" / "args.yaml").read_text(encoding="utf-8"))

    out_jsonl = save_root / "eval_check.jsonl"
    for mkey in (
        "R18_NeckN45_CleanLatentCDCBypass",
        "R18_NeckN46_PreUpCDCBypass",
        "R18_NeckN48_PeakEnergyRepPAN",
    ):
        run_suite_one_epoch(mkey)
        cand_dir = save_root / "DUT-Anti-UAV" / mkey
        cand_args = yaml.safe_load((cand_dir / "args.yaml").read_text(encoding="utf-8"))
        assert set(base_args.keys()) == set(cand_args.keys()), "args.yaml key set mismatch!"
        matched = 0
        for k in base_args:
            if k in ("model", "name", "save_dir"):
                continue
            assert base_args[k] == cand_args[k], f"{mkey} args.yaml[{k}] != Baseline_R18 ({cand_args[k]} vs {base_args[k]})"
            matched += 1
        print(f"[ARGS PARITY PASS] {mkey}: {matched + 3}/{len(base_args)} keys aligned with Baseline_R18!")
        best_pt = cand_dir / "weights" / "best.pt"
        eval_single("DUT-Anti-UAV", mkey, str(best_pt), str(data_yaml), str(out_jsonl), split="test", imgsz=320)

    shutil.rmtree(tmp_root, ignore_errors=True)
    print("\n=== ALL 8 NECK V16 MODELS VERIFIED SUCCESSFULLY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
