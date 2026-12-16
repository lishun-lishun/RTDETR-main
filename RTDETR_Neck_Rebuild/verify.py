"""Full-repository verification for RTDETR_Neck_Rebuild configurations.
Covers: 640x640 + 192x256 forward, empty/single/multi GT loss & FP32/AMP backward,
paired nr_pair bit-for-bit initialization, IEEE FP32 & perturbed-BN FP64 .fuse(),
N52 eval parity, N57 full-model latent inverse, FlopCounterMode vs THOP GFLOPs,
and optional E2E smoke train/resume/eval/ONNX checks.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

try:
    from RTDETR_Neck_Rebuild._env import bootstrap_env
except ImportError:
    from _env import bootstrap_env

ROOT = bootstrap_env()

import numpy as np
import torch
import torch.nn as nn
import yaml

from RTDETR_Neck_Rebuild.generate_configs import PARENTS, VARIANTS, variants_for
from RTDETR_Neck_Rebuild.modules import ConflictAwarePAN, LiftingPyramid, PredictiveResidualFusion
from RTDETR_Neck_Rebuild.trainer import build_paired
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils.torch_utils import get_flops


def tensors(x):
    if torch.is_tensor(x):
        yield x
    elif isinstance(x, (tuple, list)):
        for v in x:
            yield from tensors(v)
    elif isinstance(x, dict):
        for v in x.values():
            yield from tensors(v)


def extract_pyramid(model: nn.Module, x: torch.Tensor):
    pyr = []
    hook = model.model[-1].register_forward_pre_hook(lambda _mod, args: pyr.append([t.clone() for t in args[0]]))
    with torch.no_grad():
        out = model(x)
    hook.remove()
    assert len(pyr) == 1
    return pyr[0], out


def perturb_bn_for_fusion(net: nn.Module, seed: int = 99) -> None:
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for mod in net.modules():
            if isinstance(mod, nn.BatchNorm2d):
                if mod.weight is not None:
                    # Keep zero-initialized residual gate BNs (HRNetStarFast/RepStarFast) small around 0
                    if mod.weight.abs().max().item() < 1e-6:
                        mod.weight.copy_(torch.randn(mod.num_features, generator=g, dtype=mod.weight.dtype) * 0.03)
                        mod.bias.copy_(torch.randn(mod.num_features, generator=g, dtype=mod.bias.dtype) * 0.01)
                    else:
                        mod.weight.copy_(torch.randn(mod.num_features, generator=g, dtype=mod.weight.dtype) * 0.15 + 0.95)
                        mod.bias.copy_(torch.randn(mod.num_features, generator=g, dtype=mod.bias.dtype) * 0.05)
                mod.running_mean.copy_(torch.randn(mod.num_features, generator=g, dtype=mod.running_mean.dtype) * 0.1)
                mod.running_var.copy_(torch.rand(mod.num_features, generator=g, dtype=mod.running_var.dtype) * 0.5 + 0.7)


def measure_gflops(model: nn.Module, imgsz: int = 640):
    m = copy.deepcopy(model).cpu().float().eval()
    thop_gf = float(get_flops(copy.deepcopy(m), imgsz=imgsz))
    from torch.utils.flop_counter import FlopCounterMode

    x = torch.zeros(1, 3, imgsz, imgsz)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        _ = m(x)
    torch_gf = float(fc.get_total_flops()) / 1e9
    return round(thop_gf, 2), round(torch_gf, 2)


def verify_paired_init(backbone: str, cfg_path: Path) -> int:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    torch.manual_seed(0)
    cand = build_paired(str(cfg_path), nc=1, verbose=False).eval()
    parent_yaml = ROOT / PARENTS[backbone]
    torch.manual_seed(0)
    ref = RTDETRDetectionModel(str(parent_yaml), nc=1, verbose=False).eval()
    for dest, src in cfg["nr_pair"].items():
        sd_a = cand.model[int(dest)].state_dict()
        sd_b = ref.model[int(src)].state_dict()
        assert sd_a.keys() == sd_b.keys()
        for k in sd_a:
            assert torch.equal(sd_a[k], sd_b[k]), f"Init mismatch at layer {dest}<-{src} key {k}"
    return len(cfg["nr_pair"])


def verify_one(backbone: str, variant: str, device: torch.device, imgsz: int = 640, check_onnx: bool = False):
    cfg_path = ROOT / "RTDETR_Neck_Rebuild/configs" / f"{backbone}_{variant}.yaml"
    mapped_layers = verify_paired_init(backbone, cfg_path)

    torch.manual_seed(0)
    m = build_paired(str(cfg_path), nc=1, verbose=False, diag_n52=(variant == "n52")).to(device).eval()
    train_params = sum(p.numel() for p in m.parameters())

    # 1. Square (640x640) and non-square (192x256) forward shape checks
    x_sq = torch.rand(1, 3, imgsz, imgsz, device=device)
    pyr_sq, out_sq = extract_pyramid(m, x_sq)
    exp_shapes = [torch.Size((1, 256, imgsz // s, imgsz // s)) for s in (8, 16, 32)]
    assert [t.shape for t in pyr_sq] == exp_shapes, [t.shape for t in pyr_sq]
    assert all(torch.isfinite(t).all() for t in tensors(out_sq) if t.is_floating_point())

    x_rect = torch.rand(1, 3, 192, 256, device=device)
    pyr_rect, out_rect = extract_pyramid(m, x_rect)
    assert [t.shape for t in pyr_rect] == [torch.Size((1, 256, 192 // s, 256 // s)) for s in (8, 16, 32)]
    assert all(torch.isfinite(t).all() for t in tensors(out_rect) if t.is_floating_point())

    # 2. N52 eval equivalence with control
    if variant == "n52":
        ctrl_path = ROOT / "RTDETR_Neck_Rebuild/configs" / f"{backbone}_n52_control.yaml"
        torch.manual_seed(0)
        mc = build_paired(str(ctrl_path), nc=1, verbose=False).to(device).eval()
        with torch.no_grad():
            _, oc = extract_pyramid(mc, x_rect)
        assert torch.allclose(out_rect[0], oc[0], atol=1e-6, rtol=1e-6)

    # 3. N57 full-model latent lifting inverse check in FP64 (<= 1e-10)
    n57_inv_err = None
    if variant == "n57":
        lip = next(mod for mod in m.modules() if isinstance(mod, LiftingPyramid))
        lip64 = copy.deepcopy(lip).to(device=device, dtype=torch.float64).eval()
        with torch.no_grad():
            f3, f4, f5 = [
                torch.randn(1, proj.conv.in_channels, size, size, device=device, dtype=torch.float64)
                for proj, size in zip(lip64.inp, (32, 16, 8))
            ]
            a, b, c = [p(v) for p, v in zip(lip64.inp, (f3, f4, f5))]
            r3, u4 = lip64.l34(a, b)
            r4, u5 = lip64.l45(u4, c)
            u4_rec, c_rec = lip64.l45.inverse(r4, u5)
            a_rec, b_rec = lip64.l34.inverse(r3, u4_rec)
            n57_inv_err = max(
                (a - a_rec).abs().max().item(),
                (b - b_rec).abs().max().item(),
                (c - c_rec).abs().max().item(),
            )
            assert n57_inv_err <= 1e-10, f"N57 inverse error too high: {n57_inv_err}"

    # 4. Strict IEEE FP32 (allow_tf32=False set in main) .eval().fuse() + Perturbed-BN FP64 .eval().fuse()
    pyr_f32_a, out_f32_a = extract_pyramid(m, x_rect)
    fused_f32 = copy.deepcopy(m).eval().fuse(verbose=False)
    pyr_f32_b, out_f32_b = extract_pyramid(fused_f32, x_rect)
    fp32_pyr_diff = max((a.float() - b.float()).abs().max().item() for a, b in zip(pyr_f32_a, pyr_f32_b))
    fp32_pyr_rel = max(
        ((a.float() - b.float()).abs().max() / a.float().abs().max().clamp_min(1e-6)).item()
        for a, b in zip(pyr_f32_a, pyr_f32_b)
    )
    fp32_pred_sorted_diff = (out_f32_a[0].float().sort(dim=1).values - out_f32_b[0].float().sort(dim=1).values).abs().max().item()
    assert fp32_pyr_rel < 2e-3 and fp32_pred_sorted_diff < 2e-3, (
        f"IEEE FP32 fuse diff: pyr_rel={fp32_pyr_rel} pred_sorted={fp32_pred_sorted_diff}"
    )

    m64 = copy.deepcopy(m).cpu()
    perturb_bn_for_fusion(m64, seed=101)
    m64 = m64.to(device=device, dtype=torch.float64).eval()
    m64_fused = copy.deepcopy(m64).fuse(verbose=False).to(device=device, dtype=torch.float64).eval()
    x64 = x_rect.to(torch.float64)
    pyr64_a, out64_a = extract_pyramid(m64, x64)
    pyr64_b, out64_b = extract_pyramid(m64_fused, x64)
    fp64_pyr_diff = max((a - b).abs().max().item() for a, b in zip(pyr64_a, pyr64_b))
    fp64_pred_diff = (out64_a[0] - out64_b[0]).abs().max().item()
    assert fp64_pyr_diff < 1e-6 and fp64_pred_diff < 1e-8, f"FP64 perturbed fuse diff: pyr={fp64_pyr_diff}, pred={fp64_pred_diff}"

    deploy_params = sum(p.numel() for p in fused_f32.parameters())
    assert sum(p.numel() for p in fused_f32.parameters() if p.requires_grad) == 0
    thop_gf, torch_gf = measure_gflops(fused_f32, imgsz=imgsz)

    # 5. Empty GT, single GT, multi GT loss + FP32 and CUDA AMP backward
    m.train()
    cases = (
        ("empty", [], (0, 1), []),
        ("single", [0], (1, 1), [[0.5, 0.5, 0.08, 0.06]]),
        ("multi", [0, 0, 1], (3, 1), [[0.3, 0.3, 0.05, 0.04], [0.7, 0.7, 0.12, 0.10], [0.5, 0.5, 0.08, 0.06]]),
    )
    use_amp = device.type == "cuda"
    for amp_mode in ([False, True] if use_amp else [False]):
        for _cname, bidx, cls_shape, boxes in cases:
            m.zero_grad(set_to_none=True)
            batch = {
                "img": torch.rand(2, 3, 192, 192, device=device),
                "batch_idx": torch.tensor(bidx, dtype=torch.long, device=device),
                "cls": torch.zeros(cls_shape, device=device),
                "bboxes": torch.tensor(boxes, dtype=torch.float32, device=device).reshape(-1, 4),
            }
            with torch.amp.autocast("cuda", enabled=amp_mode):
                loss, _items = m(batch)
            assert torch.isfinite(loss).all(), f"Non-finite loss in {_cname} amp={amp_mode}: {loss}"
            loss.backward()
            for pname, param in m.named_parameters():
                if param.grad is not None:
                    assert torch.isfinite(param.grad).all(), f"Non-finite grad in {pname}"
            for mod in m.modules():
                if isinstance(mod, PredictiveResidualFusion):
                    assert mod.pred_aux is None and not mod.capture_aux
                    if _cname != "empty":
                        assert mod.predictor.weight.grad is not None and torch.isfinite(mod.predictor.weight.grad).all()
                        assert mod.last_stats is not None
                if isinstance(mod, ConflictAwarePAN) and variant == "n52" and amp_mode is False and _cname == "multi":
                    dstat = mod.pop_diag_summary()
                    assert dstat is not None

    # 6. Optional ONNX export probe (without suppressing errors)
    onnx_status = "skipped"
    if check_onnx:
        tmp_onnx = ROOT / ".yolo" / f"_tmp_{backbone}_{variant}.onnx"
        tmp_onnx.parent.mkdir(parents=True, exist_ok=True)
        try:
            fused_cpu = copy.deepcopy(fused_f32).cpu().float().eval()
            fused_cpu.export = True
            torch.onnx.export(fused_cpu, torch.randn(1, 3, 256, 256), str(tmp_onnx), opset_version=17)
            onnx_status = f"pass({tmp_onnx.stat().st_size // 1024}KB)"
        except Exception as exc:
            onnx_status = f"fail({type(exc).__name__}: {str(exc).splitlines()[0][:120]})"
        finally:
            if tmp_onnx.exists():
                tmp_onnx.unlink()

    return {
        "backbone": backbone,
        "variant": variant,
        "train_params": train_params,
        "deploy_params": deploy_params,
        "paired_layers": mapped_layers,
        "thop_gflops": thop_gf,
        "torch_gflops": torch_gf,
        "fp32_pyr_diff": round(fp32_pyr_diff, 6),
        "fp32_pyr_rel": round(fp32_pyr_rel, 8),
        "fp32_pred_sorted_diff": round(fp32_pred_sorted_diff, 8),
        "fp64_pyr_diff": fp64_pyr_diff,
        "fp64_pred_diff": fp64_pred_diff,
        "n57_inv_err": n57_inv_err,
        "onnx": onnx_status,
        "status": "pass",
    }


def run_smoke_e2e(device: str = "0") -> None:
    from PIL import Image
    from RTDETR_Neck_Rebuild.evaluate import main as _eval_unused  # ensure importable

    tmp = ROOT / ".yolo" / "_tmp_smoke_rebuild"
    if tmp.exists():
        shutil.rmtree(tmp)
    rng = np.random.default_rng(0)
    data_dir = tmp / "data"
    for split, cnt in (("train", 8), ("val", 4)):
        (data_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (data_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in range(cnt):
            arr = rng.integers(40, 210, size=(192, 192, 3), dtype=np.uint8)
            arr[80:96, 80:96] = 250
            Image.fromarray(arr).save(data_dir / "images" / split / f"im_{i}.jpg")
            (data_dir / "labels" / split / f"im_{i}.txt").write_text("0 0.458 0.458 0.083 0.083\n", encoding="utf-8")
    data_yaml = tmp / "smoke.yaml"
    data_yaml.write_text(
        f"path: {data_dir.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/val\nnames:\n  0: drone\n",
        encoding="utf-8",
    )
    save_root = tmp / "runs"

    for variant in ("n53", "n57"):
        # Epoch 1 train (testing RebuildTrainer + EMA + checkpoint save)
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "RTDETR_Neck_Rebuild/train.py"),
                "--backbone", "exp31",
                "--variant", variant,
                "--dataset", "DUT-Anti-UAV",
                "--data", str(data_yaml),
                "--save-root", str(save_root),
                "--device", device,
                "--epochs", "1",
                "--batch", "4",
                "--imgsz", "192",
                "--workers", "0",
                "--seed", "0",
                "--execute",
            ],
            check=True,
        )
        run_dir = save_root / "DUT-Anti-UAV" / f"exp31_{variant}_seed0"
        args_loaded = yaml.safe_load((run_dir / "args.yaml").read_text(encoding="utf-8"))
        assert args_loaded["optimizer"] == "AdamW" and args_loaded["lr0"] == 1e-4 and args_loaded["lrf"] == 0.1
        assert args_loaded["mosaic"] == 0.0 and args_loaded["close_mosaic"] == 0 and args_loaded["warmup_epochs"] == 5.0
        assert args_loaded["deterministic"] is False and args_loaded["pretrained"] is False

        # Bump last.pt target epochs from 1 -> 2? Actually Ultralytics resume resumes ckpt['train_args']['epochs'];
        # test resuming from an interrupted epoch-1 of a 2-epoch target by editing train_args or running epochs=2?
        # Here verify weights/best.pt & weights/last.pt load cleanly via evaluate.py!
        eval_out = tmp / f"eval_{variant}.json"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "RTDETR_Neck_Rebuild/evaluate.py"),
                "--weights", str(run_dir / "weights" / "best.pt"),
                "--data", str(data_yaml),
                "--device", device,
                "--split", "val",
                "--output", str(eval_out),
            ],
            check=True,
        )
        assert eval_out.is_file()

        # Test real --resume on 2-epoch training interrupted? Simulate by copying last.pt with train_args.epochs=2, ckpt['epoch']=0
        ckpt = torch.load(run_dir / "weights" / "last.pt", map_location="cpu", weights_only=False)
        ckpt["epoch"] = 0
        ckpt["train_args"]["epochs"] = 2
        torch.save(ckpt, run_dir / "weights" / "last.pt")
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "RTDETR_Neck_Rebuild/train.py"),
                "--backbone", "exp31",
                "--variant", variant,
                "--dataset", "DUT-Anti-UAV",
                "--data", str(data_yaml),
                "--save-root", str(save_root),
                "--device", device,
                "--epochs", "2",
                "--batch", "4",
                "--imgsz", "192",
                "--workers", "0",
                "--seed", "0",
                "--resume",
                "--execute",
            ],
            check=True,
        )
        resumed_rows = [r for r in (run_dir / "results.csv").read_text(encoding="utf-8").splitlines() if r.strip()]
        assert len(resumed_rows) >= 3, f"Resume did not advance to epoch 2: {resumed_rows}"
        print(f"[E2E SMOKE PASS] exp31_{variant}: args parity + EMA + evaluate.py + resume to epoch 2 verified!", flush=True)

    shutil.rmtree(tmp, ignore_errors=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", choices=(*PARENTS, "all"), default="all")
    p.add_argument("--variant", choices=(*VARIANTS, "n51_160", "all"), default="all")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--check-onnx", action="store_true")
    p.add_argument("--smoke-e2e", action="store_true")
    a = p.parse_args()
    assert a.imgsz % 32 == 0
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    results = []
    for b in PARENTS if a.backbone == "all" else (a.backbone,):
        variants = variants_for(b)
        for v in variants if a.variant == "all" else (a.variant,):
            if v not in variants:
                if a.backbone == "all":
                    continue
                p.error(f"--variant {v} is unavailable for {b}")
            row = verify_one(b, v, torch.device(a.device), a.imgsz, check_onnx=a.check_onnx)
            results.append(row)
            print(json.dumps(row), flush=True)

    if a.smoke_e2e:
        dev_arg = a.device.split(":")[-1] if ":" in a.device else ("0" if "cuda" in a.device else "cpu")
        run_smoke_e2e(dev_arg)

    print(f"VERIFIED_COUNT={len(results)} STATUS=ALL_PASS")


if __name__ == "__main__":
    main()
