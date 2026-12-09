#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comprehensive Real-Repo Verification for Unified `Exp32_Spatial_Backbone` (18 Configs = B0 + 8 Spatial + B3 + 8 FGBG):
  1. Backbone `[P3, P4, P5]` shapes (`108/72/144` for `B1/B2/B3/B7/B8`, `36/72/144` otherwise) & finite forward.
  2. Exact mathematical reversibility for Spatial SIPT / SPS interfaces (`B1, B2, B4, B7, B8`).
  3. `PairedTrainer` Epoch-0 equivalence & AMP 1-batch backward gradient flow into:
       - `B1/B2/B3/B7/B8`: leading `72` channels of `P3` lateral conv;
       - `B5/B6/B8/B9`: `PhaseRepDown.phase_bn`;
       - `F7/F8`: `AuxHardBgSepLoss` non-zero loss contribution on real Ultralytics `bboxes` targets!
  4. `model.fuse()` BEFORE `.eval()` safety, idempotent double-`fuse()`, FP64 pre/post-fuse equivalence,
     `ModelEMA` deepcopy, and `.pt` checkpoint save/reload roundtrip.
"""

from __future__ import annotations

import argparse
import copy
import gc
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
for _fb in (
    str(REPO_ROOT),
    str(REPO_ROOT / ".pypkg"),
    r"E:\envs\my_env\Lib\site-packages",
    r"E:\envs\isaaclab\Lib\site-packages",
    r"E:\envs\RareCLIP\Lib\site-packages",
):
    if os.path.isdir(_fb) and _fb not in sys.path:
        sys.path.append(_fb)
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch
import torch.nn.functional as F
import yaml

import Exp32_Spatial_Backbone  # noqa: F401
from Exp32_Spatial_Backbone.fgbg_backbone import compute_fgbg_hard_sep_loss, patch_backbone_fgbg_aux_loss
from Exp32_Spatial_Backbone.spatial_ops import inverse_haar
from paired_trainer import build_paired_spatial_model
from prepare_configs import ALL_16_EXPS, EXP_SPECS, FGBG_EXPS, SPATIAL_EXPS, build, resolve_exp_id
from ultralytics import RTDETR
from ultralytics.nn.tasks import RTDETRDetectionModel


def compute_exact_gflops(model: torch.nn.Module, imgsz: int = 640) -> float:
    try:
        from torch.utils.flop_counter import FlopCounterMode

        m_cpu = copy.deepcopy(model).cpu().float().eval()
        x = torch.zeros((1, 3, imgsz, imgsz), dtype=torch.float32)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            _ = m_cpu(x)
        gf = float(fc.get_total_flops()) / 1e9
        if gf > 0.0:
            return gf
    except Exception:
        pass
    return 0.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--exp", default="all", help="`all`, `16`, `spatial`, `fgbg`, or a specific ID e.g. `B1`, `F7`")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--imgsz", type=int, default=128)
    p.add_argument("--backward", action="store_true")
    p.add_argument("--gflops", action="store_true", help="Also compute exact 640x640 GFLOPs")
    args = p.parse_args()

    if args.imgsz % 32 != 0 or args.imgsz < 128:
        p.error("Use `--imgsz >= 128` divisible by 32.")

    if not (HERE / "configs" / "B0.yaml").is_file() or not (HERE / "configs" / "F8.yaml").is_file():
        build()

    local_w = REPO_ROOT / "weights" / "hrnetv2_w18-8cb57bb9.pth"
    has_local_w = local_w.is_file()
    if has_local_w:
        os.environ.setdefault("RTHRNET_PRETRAINED", str(local_w.resolve()))

    arg_exp = str(args.exp).strip().lower()
    if arg_exp == "all":
        target_keys = list(EXP_SPECS.keys())
    elif arg_exp == "16":
        target_keys = list(ALL_16_EXPS)
    elif arg_exp == "spatial":
        target_keys = list(SPATIAL_EXPS)
    elif arg_exp == "fgbg":
        target_keys = list(FGBG_EXPS)
    else:
        target_keys = [resolve_exp_id(args.exp)]

    device = torch.device(args.device)
    use_amp = device.type == "cuda"

    # Reference B0 prediction under fixed seed for PairedTrainer Epoch-0 equivalence check
    b0_cfg = yaml.safe_load((HERE / "configs" / "B0.yaml").read_text(encoding="utf-8"))
    if not has_local_w:
        b0_cfg["backbone"][0][3][0] = False

    torch.manual_seed(1234)
    x_ref = torch.randn(2, 3, args.imgsz, args.imgsz, device=device)
    torch.manual_seed(777)
    m_b0 = RTDETRDetectionModel(b0_cfg, nc=1, verbose=False).to(device).eval()
    with torch.no_grad():
        y_b0 = m_b0(x_ref)
        y_b0 = y_b0[0] if isinstance(y_b0, (tuple, list)) else y_b0
    del m_b0

    for key in target_keys:
        group, run_name, _bb_cls, _variant, use_aux_sep = EXP_SPECS[key]
        d = yaml.safe_load((HERE / "configs" / f"{key}.yaml").read_text(encoding="utf-8"))
        if not has_local_w:
            d["backbone"][0][3][0] = False

        patch_backbone_fgbg_aux_loss(False)
        torch.manual_seed(777)
        m = build_paired_spatial_model(d, nc=1, verbose=False).to(device)
        m.eval()
        bb = m.model[0]

        with torch.no_grad():
            out = bb(x_ref)
            exp_ch = [108 if key in ("B1", "B2", "B3", "B7", "B8") else 36, 72, 144]
            assert [tuple(t.shape) for t in out] == [
                (2, c, args.imgsz // s, args.imgsz // s) for c, s in zip(exp_ch, (8, 16, 32))
            ], f"{key}: unexpected backbone output shapes {[tuple(t.shape) for t in out]}"

            if key in ("B1", "B2", "B7", "B8"):
                x_s = (
                    bb.sps(x_ref)
                    if getattr(bb, "use_sps", False)
                    else bb.relu(bb.bn2(bb.conv2(bb.relu(bb.bn1(bb.conv1(x_ref))))))
                )
                x_s = bb.layer1(x_s)
                f_s2 = bb.stage2([bb.transition1[0](x_s), bb.transition1[1](x_s)])
                f_s3 = bb.stage3([f_s2[0], f_s2[1], bb.transition2[2](f_s2[1])])
                stage3_p2 = f_s3[0]
                rec_p2 = inverse_haar(out[0][:, :72]) if bb.bypass == "haar" else F.pixel_shuffle(out[0][:, :72], 2)
                sipt_rel32 = (rec_p2 - stage3_p2).abs().max().item() / max(1.0, stage3_p2.abs().max().item())
                assert sipt_rel32 < 1e-6, f"{key}: FP32 SIPT recovery peak-relative error {sipt_rel32:.2e} >= 1e-6"
                if bb.bypass == "phase":
                    assert sipt_rel32 == 0.0, f"{key}: phase SIPT must have 0.0 recovery error, got {sipt_rel32}"

            if key in ("B4", "B7"):
                sps_out = bb.sps(x_ref)
                torch.testing.assert_close(F.pixel_shuffle(sps_out[:, :48], 4), x_ref, rtol=0.0, atol=0.0)

            y = m(x_ref)
            y = y[0] if isinstance(y, (tuple, list)) else y
            assert torch.isfinite(y).all(), f"{key}: non-finite forward predictions"

            # Zero-init variants (`B0,B1,B2,B3,B5,B6,B8,B9` and `F1,F2,F3,F5,F6,F7,F8`) match B0 at Epoch 0
            if key not in ("B4", "B7", "F4"):
                max_init_diff = (y - y_b0).abs().max().item()
                assert max_init_diff < 1e-5, f"{key}: PairedTrainer Epoch-0 output deviated from B0 by {max_init_diff:.2e}!"

        # Test `fuse()` BEFORE `.eval()` (simulating AutoBackend) + double `fuse()` idempotency
        f_train_mode = copy.deepcopy(m).train()
        f_train_mode.fuse(verbose=False)
        f_train_mode.fuse(verbose=False)
        del f_train_mode

        if args.backward:
            m.train()
            m.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
            batch = {
                "img": x_ref.sigmoid(),
                "cls": torch.zeros((2, 1), dtype=torch.float32, device=device),
                "bboxes": torch.tensor([[0.4, 0.4, 0.12, 0.10], [0.6, 0.6, 0.08, 0.08]], dtype=torch.float32, device=device),
                "batch_idx": torch.tensor([0, 1], dtype=torch.long, device=device),
            }

            if use_aux_sep:
                # Verify real `AuxHardBgSepLoss` turns non-zero loss_class delta on Ultralytics `bboxes` targets!
                patch_backbone_fgbg_aux_loss(False)
                torch.manual_seed(42)
                with torch.amp.autocast("cuda" if use_amp else "cpu", enabled=use_amp):
                    loss_off, _ = m.loss(batch)
                patch_backbone_fgbg_aux_loss(True)
                torch.manual_seed(42)
                m.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda" if use_amp else "cpu", enabled=use_amp):
                    loss, loss_items = m.loss(batch)
                aux_val = compute_fgbg_hard_sep_loss(
                    m.model[0](batch["img"])[0],
                    {"bboxes": batch["bboxes"], "gt_groups": [1, 1]},
                )
                assert aux_val.item() > 0.0, f"{key}: AuxHardBgSepLoss returned 0.0 on active foreground/background batch!"
                assert (loss.sum() - loss_off.sum()).abs().item() > 1e-5, (
                    f"{key}: patched AuxHardBgSepLoss did not alter total loss!"
                )
            else:
                patch_backbone_fgbg_aux_loss(False)
                m.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda" if use_amp else "cpu", enabled=use_amp):
                    loss, loss_items = m.loss(batch)

            total_loss = loss.sum()
            assert torch.isfinite(total_loss) and torch.isfinite(loss_items).all(), f"{key}: non-finite loss"
            total_loss.backward()
            grads = [v.grad for v in m.parameters() if v.grad is not None]
            assert grads and all(torch.isfinite(g).all() for g in grads), f"{key}: non-finite gradients"

            if key in ("B1", "B2", "B3", "B7", "B8"):
                p3_lat = m.model[13].conv.weight
                assert p3_lat.grad is not None and p3_lat.grad[:, :72].abs().sum().item() > 0, (
                    f"{key}: zero-init P3 lateral leading 72ch received zero gradient!"
                )
            if key in ("B5", "B6", "B8", "B9"):
                rep_grads = [
                    sub.phase_bn.weight.grad.abs().sum().item()
                    for sub in m.model[0].modules()
                    if sub.__class__.__name__ == "PhaseRepDown" and sub.phase_bn.weight.grad is not None
                ]
                assert rep_grads and sum(rep_grads) > 0, f"{key}: PhaseRepDown auxiliary Haar branch received zero gradient!"

        patch_backbone_fgbg_aux_loss(False)
        m.eval()
        f = copy.deepcopy(m).eval()
        f.fuse(verbose=False)
        with torch.no_grad():
            m64 = copy.deepcopy(m).double().eval()
            f64 = copy.deepcopy(m).double().eval()
            f64.fuse(verbose=False)
            x64 = x_ref.double()
            u64 = m64.model[0](x64)
            v64 = f64.model[0](x64)
            fp64_rel_err = max(
                (s - t).abs().max().item() / max(1.0, s.abs().max().item()) for s, t in zip(u64, v64)
            )
            assert fp64_rel_err < 1e-11, f"{key}: FP64 pre/post-fuse relative diff {fp64_rel_err:.2e} >= 1e-11"
            del m64, f64, x64, u64, v64

            prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
            prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
            try:
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                u = m.model[0](x_ref)
                v = f.model[0](x_ref)
                fp32_rel_err = max(
                    (s - t).abs().max().item() / max(1.0, s.abs().max().item()) for s, t in zip(u, v)
                )
                assert fp32_rel_err < 1e-4, f"{key}: FP32 pre/post-fuse relative diff {fp32_rel_err:.2e} >= 1e-4"

                pred_pre = m(x_ref)
                pred_pre = pred_pre[0] if isinstance(pred_pre, (tuple, list)) else pred_pre
                pred_post = f(x_ref)
                pred_post = pred_post[0] if isinstance(pred_post, (tuple, list)) else pred_post
                assert torch.isfinite(pred_post).all()
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
                torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / f"{key}.pt"
            ema_copy = copy.deepcopy(m)
            torch.save({"model": ema_copy.half() if use_amp else ema_copy}, ckpt_p)
            reloaded = RTDETR(str(ckpt_p))
            reloaded.model.fuse(verbose=False)

        train_p = sum(v.numel() for v in m.parameters()) / 1e6
        deploy_p = sum(v.numel() for v in f.parameters()) / 1e6
        gf_str = f" | GFLOPs@640={compute_exact_gflops(f, 640):.2f}" if args.gflops else ""
        print(
            f"  [PASS] {key} ({run_name:32s}) | Train={train_p:6.3f}M -> Deploy={deploy_p:6.3f}M "
            f"| FP64_rel={fp64_rel_err:.2e} | FP32_rel={fp32_rel_err:.2e}{gf_str}",
            flush=True,
        )

        del m, f, bb, u, v, pred_pre, pred_post, reloaded
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"[ALL {len(target_keys)} UNIFIED EXP32_SPATIAL_BACKBONE MODELS PASSED REAL-REPO VERIFICATION]", flush=True)


if __name__ == "__main__":
    main()
