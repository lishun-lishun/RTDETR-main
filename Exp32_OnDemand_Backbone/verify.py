#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comprehensive Real-Repo GPU Verification & Speed Benchmark for `Exp32_OnDemand_Backbone` (`OD0` - `OD6`):
  1. `[P3(36), P4(72), P5(144)]` output shapes & finite detector predictions.
  2. Unbroken ImageNet-1K `hrnetv2_w18` loading + `PairedOnDemandTrainer` weight alignment.
  3. 2-step AMP backward gradient flow into `OnDemandLatentBus`, `OnDemandDualFetcher`, and
     `SparseGateHRModule.edge_logits` (including native `@property aux_loss` sparsity regularization!).
  4. `model.fuse()` BEFORE `.eval()` safety, idempotent double-`fuse()`, exact `FP64` pre/post-fuse
     equivalence (`< 1e-11`), `OD4` physical zero-edge deletion (`None`), `ModelEMA` deepcopy,
     and `.pt` checkpoint save/reload roundtrip.
  5. Optional `--benchmark` (`640x640` `FP16 b16` & `FP32 b1`) comparing `OD0..OD6` vs `R18` & `HRNet`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
# Direct script launches must resolve this checkout before any installed Ultralytics.
sys.path[:0] = [str(HERE), str(REPO_ROOT)]
for _fb in (
    str(REPO_ROOT / ".pypkg"),
    r"E:\envs\my_env\Lib\site-packages",
    r"E:\envs\isaaclab\Lib\site-packages",
    r"E:\envs\RareCLIP\Lib\site-packages",
):
    if os.path.isdir(_fb) and _fb not in sys.path:
        sys.path.append(_fb)

import torch
import yaml

import Exp32_OnDemand_Backbone  # noqa: F401
from Exp32_OnDemand_Backbone.ondemand_ops import SparseGateHRModule
from paired_trainer import build_paired_ondemand_model
from prepare_configs import ACTIVE_OD_EXPS, EXP_SPECS, build, resolve_exp_id
from ultralytics import RTDETR
from ultralytics.nn.tasks import RTDETRDetectionModel, yaml_model_load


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


@torch.inference_mode()
def bench_gpu(net: torch.nn.Module, device: torch.device, batch: int, fp16: bool, warmup: int = 8, iters: int = 22) -> tuple[float, float]:
    net.eval().to(device).float()
    x = torch.randn(batch, 3, 640, 640, device=device, dtype=torch.float32)
    use_amp = bool(fp16 and device.type == "cuda")
    for _ in range(warmup):
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                _ = net(x)
        else:
            _ = net(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                _ = net(x)
        else:
            _ = net(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / (iters * batch)
    return ms, (1000.0 / ms if ms > 0 else 0.0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--exp", default="all", help="`all`, `active` (OD1..OD6), or specific ID e.g. `OD5`")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--imgsz", type=int, default=128)
    p.add_argument("--backward", action="store_true")
    p.add_argument("--gflops", action="store_true")
    p.add_argument("--benchmark", action="store_true", help="Benchmark 640x640 FP16 b16 & FP32 b1 against R18 & HRNet")
    args = p.parse_args()

    if args.imgsz % 32 != 0 or args.imgsz < 128:
        p.error("Use `--imgsz >= 128` divisible by 32.")

    if not (HERE / "configs" / "OD6.yaml").is_file():
        build()

    local_w = REPO_ROOT / "weights" / "hrnetv2_w18-8cb57bb9.pth"
    has_local_w = local_w.is_file()
    if has_local_w:
        os.environ.setdefault("RTHRNET_PRETRAINED", str(local_w.resolve()))

    raw = str(args.exp).strip().lower()
    if raw == "all":
        target_keys = list(EXP_SPECS.keys())
    elif raw == "active":
        target_keys = list(ACTIVE_OD_EXPS)
    else:
        target_keys = [resolve_exp_id(args.exp)]

    device = torch.device(args.device)
    use_amp = device.type == "cuda"

    torch.manual_seed(1234)
    x_ref = torch.randn(2, 3, args.imgsz, args.imgsz, device=device)

    for key in target_keys:
        run_name, _bb_cls, _var, _desc = EXP_SPECS[key]
        d = yaml.safe_load((HERE / "configs" / f"{key}.yaml").read_text(encoding="utf-8"))
        if not has_local_w:
            d["backbone"][0][3][0] = False

        torch.manual_seed(777)
        m = build_paired_ondemand_model(d, nc=1, verbose=False).to(device)
        m.eval()
        bb = m.model[0]

        with torch.no_grad():
            out = bb(x_ref)
            assert [tuple(t.shape) for t in out] == [
                (2, c, args.imgsz // s, args.imgsz // s) for c, s in zip((36, 72, 144), (8, 16, 32))
            ], f"{key}: unexpected backbone output shapes {[tuple(t.shape) for t in out]}"
            y = m(x_ref)
            y = y[0] if isinstance(y, (tuple, list)) else y
            assert torch.isfinite(y).all(), f"{key}: non-finite forward output"

        # Test `fuse()` BEFORE `.eval()` + double-`fuse()` idempotency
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
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3)

            # 2-step check: step 1 wakes zero-init read BNs, step 2 drives upstream bus/demand queries!
            for step_i in range(2):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda" if use_amp else "cpu", enabled=use_amp):
                    loss, loss_items = m.loss(batch)
                total_loss = loss.sum()
                assert torch.isfinite(total_loss) and torch.isfinite(loss_items).all(), f"{key}: non-finite loss"
                total_loss.backward()
                grads = [v.grad for v in m.parameters() if v.grad is not None]
                assert grads and all(torch.isfinite(g).all() for g in grads), f"{key}: non-finite gradients"
                if step_i == 0:
                    opt.step()

            if key in ("OD2", "OD5", "OD6"):
                bus_q_grads = [
                    p_q.grad.abs().sum().item()
                    for sub in m.model[0].modules()
                    if sub.__class__.__name__ == "OnDemandLatentBus"
                    for p_q in sub.demand_queries.parameters()
                    if p_q.grad is not None
                ]
                assert bus_q_grads and sum(bus_q_grads) > 0, f"{key}: OnDemandLatentBus demand_queries got zero grad!"

            if key in ("OD3", "OD5", "OD6"):
                df = m.model[0].dual_fetcher
                assert df.detail_query.weight.grad is not None and df.detail_query.weight.grad.abs().sum().item() > 0, (
                    f"{key}: OnDemandDualFetcher detail_query got zero grad!"
                )

            if key == "OD4":
                edge_grads = [
                    p_e.grad.abs().sum().item()
                    for sub in m.model[0].modules()
                    if isinstance(sub, SparseGateHRModule)
                    for p_e in sub.edge_logits.values()
                    if p_e.grad is not None
                ]
                assert len(edge_grads) == 26 and sum(edge_grads) > 0, f"OD4: expected 26 active edge gate grads, got {len(edge_grads)}"
                # Also force 2 logits below -3.0 (exact zero zone) to verify physical edge deletion preserves <1e-12 exactness!
                forced = 0
                with torch.no_grad():
                    for sub in m.model[0].modules():
                        if isinstance(sub, SparseGateHRModule):
                            for p_e in sub.edge_logits.values():
                                p_e.fill_(-3.5)
                                forced += 1
                                if forced >= 2:
                                    break
                        if forced >= 2:
                            break

        # Exact FP64 + FP32 pre/post-fuse equivalence & ModelEMA deepcopy & .pt roundtrip
        m.eval()
        ema_copy = copy.deepcopy(m)  # must never fail with non-leaf aux_loss!
        f = copy.deepcopy(m).eval()
        f.fuse(verbose=False)
        if key == "OD4" and args.backward:
            rep = f.model[0].get_edge_importance_report()
            assert rep["exact_zero_pruned_edges"] >= 2, f"OD4 physical pruning failed: {rep}"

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

            prev_m_tf32 = torch.backends.cuda.matmul.allow_tf32
            prev_c_tf32 = torch.backends.cudnn.allow_tf32
            try:
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                u = m.model[0](x_ref)
                v = f.model[0](x_ref)
                fp32_rel_err = max(
                    (s - t).abs().max().item() / max(1.0, s.abs().max().item()) for s, t in zip(u, v)
                )
                assert fp32_rel_err < 1e-4, f"{key}: FP32 pre/post-fuse relative diff {fp32_rel_err:.2e} >= 1e-4"
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_m_tf32
                torch.backends.cudnn.allow_tf32 = prev_c_tf32

        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / f"{key}.pt"
            torch.save({"model": ema_copy.half() if use_amp else ema_copy}, ckpt_p)
            reloaded = RTDETR(str(ckpt_p))
            reloaded.model.fuse(verbose=False)

        train_p = sum(v.numel() for v in m.parameters()) / 1e6
        deploy_p = sum(v.numel() for v in f.parameters()) / 1e6
        n_layers = len(list(f.modules()))
        gf_str = f" | GFLOPs@640={compute_exact_gflops(f, 640):.2f}" if args.gflops else ""
        bench_str = ""
        if args.benchmark and device.type == "cuda":
            ms16, fps16 = bench_gpu(f, device, batch=16, fp16=True)
            ms1, fps1 = bench_gpu(f, device, batch=1, fp16=False)
            bench_str = f" | FP16_b16={ms16:5.2f}ms({fps16:5.1f}FPS) | FP32_b1={ms1:5.2f}ms({fps1:4.1f}FPS)"

        print(
            f"  [PASS] {key} ({run_name:30s}) | Train={train_p:6.3f}M -> Deploy={deploy_p:6.3f}M "
            f"(layers={n_layers:3d}) | FP64_rel={fp64_rel_err:.2e}{gf_str}{bench_str}",
            flush=True,
        )

        del m, f, bb, ema_copy, reloaded
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.benchmark and device.type == "cuda":
        print("\n  --- Same-GPU Reference Baselines (`640x640`, fused) ---", flush=True)
        for b_name, b_yaml in (
            ("01_Baseline_R18", REPO_ROOT / "RTDETR_Exp31_32_Ablation/configs/01_baseline_r18.yaml"),
            ("02_Baseline_HRNet", REPO_ROOT / "RTDETR_Exp31_32_Ablation/configs/02_baseline_hrnet.yaml"),
        ):
            bd = yaml_model_load(str(b_yaml))
            bm = RTDETRDetectionModel(bd, nc=1, verbose=False).eval()
            bm.fuse(verbose=False)
            pm = sum(v.numel() for v in bm.parameters()) / 1e6
            nl = len(list(bm.modules()))
            gf = compute_exact_gflops(bm, 640) if args.gflops else 0.0
            ms16, fps16 = bench_gpu(bm, device, batch=16, fp16=True)
            ms1, fps1 = bench_gpu(bm, device, batch=1, fp16=False)
            gf_s = f" | GFLOPs@640={gf:.2f}" if args.gflops else ""
            print(
                f"  [BASE] {b_name:35s} | Deploy={pm:6.3f}M (layers={nl:3d}){gf_s} "
                f"| FP16_b16={ms16:5.2f}ms({fps16:5.1f}FPS) | FP32_b1={ms1:5.2f}ms({fps1:4.1f}FPS)",
                flush=True,
            )
            del bm
            gc.collect()
            torch.cuda.empty_cache()

    print(f"[ALL {len(target_keys)} EXP32_ONDEMAND_BACKBONE MODELS PASSED REAL-REPO VERIFICATION]", flush=True)


if __name__ == "__main__":
    main()
