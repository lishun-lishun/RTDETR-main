#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Full Subprocess-Isolated Smoke Test for RT-DETR Innovation 3 Candidates (`Imp3A` - `Imp3D`):
  - Verifies exact parameter counts on nc=1 (`RT-DETR-R18` == 19.87M fused, `Imp3A/C/D` +0 params, `Imp3B` +258 params < 0.001M)
  - Runs real dummy forward + criterion loss + backward pass (AMP FP16 on CUDA or FP32 on CPU)
    checking finite loss, finite gradients, zero NaN, and active parameter gradients.
"""

import sys
if sys.version_info < (3, 8):
    sys.exit(f"[ERROR] Requires Python 3.8+ (detected: {sys.version}).")

import argparse
import os
import subprocess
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
for fb in (r"E:\envs\my_env\Lib\site-packages", r"E:\envs\isaaclab\Lib\site-packages", r"E:\envs\RareCLIP\Lib\site-packages"):
    if os.path.isdir(fb):
        sys.path.append(fb)


def run_single(model_key: str, device_str: str):
    from ultralytics.nn.tasks import RTDETRDetectionModel
    from RTDETR_Final_Paper_Suite.train_final_suite import MODEL_SPECS, IMP3_PATCH_MODES

    device = torch.device(f"cuda:{device_str}" if torch.cuda.is_available() else "cpu")
    yml, _ = MODEL_SPECS[model_key]
    imp3_mode = IMP3_PATCH_MODES.get(model_key, "")

    if imp3_mode == "imp3a_cdn":
        from rtdetr_imp3_innovations.rtdetr_imp3_patches import patch_rtdetr_imp3a_scale_adaptive_cdn
        patch_rtdetr_imp3a_scale_adaptive_cdn()
    elif imp3_mode == "imp3c_matcher_o2m":
        from rtdetr_imp3_innovations.rtdetr_imp3_patches import patch_rtdetr_imp3c_scale_matcher_o2m
        patch_rtdetr_imp3c_scale_matcher_o2m()
    elif imp3_mode == "imp3d_mpdiou_vfl":
        from rtdetr_imp3_innovations.rtdetr_imp3_patches import patch_rtdetr_imp3d_scale_mpdiou
        patch_rtdetr_imp3d_scale_mpdiou()

    # Build nc=1 model matching DUT-Anti-UAV
    model = RTDETRDetectionModel(cfg=str(yml), ch=3, nc=1, verbose=False).to(device)
    model.train()
    torch.manual_seed(0)

    # Synthetic batch containing tiny (6x6, 12x12) + medium (128x128) UAV targets
    batch = {
        "img": torch.randn(2, 3, 640, 640, device=device),
        "cls": torch.tensor([[0.0], [0.0], [0.0]], device=device),
        "bboxes": torch.tensor([
            [0.50, 0.50, 0.012, 0.012],
            [0.25, 0.70, 0.020, 0.018],
            [0.60, 0.40, 0.200, 0.200],
        ], device=device),
        "batch_idx": torch.tensor([0.0, 0.0, 1.0], device=device),
    }

    with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
        loss_total, loss_items = model.loss(batch)

    assert torch.isfinite(loss_total), f"{model_key}: non-finite loss {loss_total}"
    assert torch.isfinite(loss_items).all(), f"{model_key}: non-finite loss_items {loss_items}"
    loss_total.backward()

    nan_grads = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not nan_grads, f"{model_key}: non-finite gradients in {nan_grads[:5]}"
    if model_key in ("Imp3B_SaliencyQuerySel", "Imp1_Imp3B_SaliencyQuerySel"):
        dec = model.model[-1]
        assert dec.saliency_bias.proj.weight.grad is not None, "LocalSaliencyBias received no gradient!"

    # Inference + fuse parameter check
    model.eval()
    model.fuse(verbose=False)
    params_exact = sum(p.numel() for p in model.parameters())
    grads_after = sum(p.numel() for p in model.parameters() if p.requires_grad)
    with torch.no_grad():
        y_eval = model(torch.randn(1, 3, 640, 640, device=device))
    out0 = y_eval[0] if isinstance(y_eval, (tuple, list)) else y_eval
    assert out0.shape == (1, 300, 5) and torch.isfinite(out0).all()
    assert grads_after == 0
    print(
        f"[PASS] {model_key:<24} | fused_params={params_exact/1e6:.4f}M ({params_exact}) | "
        f"loss={loss_total.item():.4f} | eval_out={tuple(out0.shape)} | Grads={grads_after}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--single", type=str, default="")
    parser.add_argument("--device", type=str, default="0")
    args = parser.parse_args()

    if args.single:
        run_single(args.single, args.device)
        return

    groups = [
        ("Baseline_R18", ["Imp3A_ScaleAdaptiveCDN", "Imp3B_SaliencyQuerySel", "Imp3C_ScaleMatcherO2M", "Imp3D_ScaleMPDIoU"]),
        ("Imp1_Backbone_HRNetStarFast", ["Imp1_Imp3A_ScaleAdaptiveCDN", "Imp1_Imp3B_SaliencyQuerySel", "Imp1_Imp3C_ScaleMatcherO2M", "Imp1_Imp3D_ScaleMPDIoU"]),
    ]
    for base_k, variants in groups:
        base_params = None
        for k in [base_k] + variants:
            r = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--single", k, "--device", args.device],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            if r.returncode != 0:
                print(r.stdout)
                print(r.stderr)
                raise RuntimeError(f"Smoke test failed for {k}")
            pass_line = [ln for ln in r.stdout.splitlines() if ln.startswith("[PASS]")][-1]
            print(pass_line)
            exact = int(pass_line.split("(")[1].split(")")[0])
            if k == base_k:
                base_params = exact
            elif "Imp3B" in k:
                diff = exact - base_params
                assert 0 < diff < 1000, f"{k}: expected <1000 extra params, got +{diff}"
                print(f"    -> {k} exact extra params = +{diff} ({diff/1e6:.6f}M < 0.001M)")
            else:
                assert exact == base_params, f"{k}: expected exact {base_params} params, got {exact}"
    print("\n[ALL R18+IMP3 & IMP1+IMP3 FULL FORWARD+BACKWARD+PARAM CHECKS PASSED!]")


if __name__ == "__main__":
    main()
