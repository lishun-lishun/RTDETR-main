# -*- coding: utf-8 -*-
"""
Verification and speed benchmark for the gated RepEdgePAN and the two
EdgePriorCCFM width controls on R18 and Imp1.
  1. Unit `float64` deploy equivalence (`RepEdgeBlock`, `RepEdgeC3`, `RepEdgeAntiAliasDown`): `max_diff < 1e-4`.
  2. `SemGateFuse` t=0 bit-for-bit identity to `torch.cat`, non-zero `alpha.grad` check, and AMP FP16 check.
  3. Full `R18_Neck_RepEdgePAN` & `Imp1_Neck_RepEdgePAN` build (`nc=1`/`nc=80`), `model.fuse()` verification
     (0 pre-decoder BNs, all `RepEdgeBlock`/`RepEdgeAntiAliasDown` collapsed to single Conv2d, 0 trainable grads),
     and full-model `FP32` & `FP64` pre-decoder equivalence.
  4. AMP FP16 mixed-GT + empty-GT backward, EMA deepcopy, torch checkpoint roundtrip, and train CLI dry-run.
  5. Side-by-side CUDA Params (M), GFLOPs, `FP16 b16 (ms/FPS)`, and `FP32 b1 (ms/FPS)` benchmark vs `Baseline_R18`
     and `Imp1_Backbone_HRNetStarFast`.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import copy
import subprocess
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
sys.path.insert(0, str(REPO_ROOT))
if (REPO_ROOT / ".pypkg").is_dir():
    sys.path.insert(0, str(REPO_ROOT / ".pypkg"))
for env_p in [
    r"E:\envs\my_env\Lib\site-packages",
    r"E:\envs\isaaclab\Lib\site-packages",
    r"E:\envs\RareCLIP\Lib\site-packages",
]:
    if os.path.isdir(env_p):
        sys.path.append(env_p)

import torch
import torch.nn as nn
import yaml

torch.set_num_threads(4)
USE_CUDA = torch.cuda.is_available() and ("--cpu" not in sys.argv)
DEVICE = torch.device("cuda:0" if USE_CUDA else "cpu")

from rtdetr_neck_innovations.neck_repedge_pan import (  # noqa: E402
    RepEdgeAntiAliasDown,
    RepEdgeBlock,
    RepEdgeC3,
    SemGateFuse,
)
from ultralytics.nn.tasks import RTDETRDetectionModel  # noqa: E402
from ultralytics.utils.torch_utils import get_flops  # noqa: E402


def load_yaml_nopre(yp: Path, nc: int = 1) -> dict:
    d = yaml.safe_load(yp.read_text(encoding="utf-8"))
    d["nc"] = nc
    for row in d.get("backbone", []):
        if row[2] == "HRNetStarFast":
            row[3] = [False]
    d["yaml_file"] = str(yp)
    return d


def safe_gflops(mod: nn.Module, imgsz: int = 640) -> float:
    try:
        m_cpu = copy.deepcopy(mod).cpu().float().eval()
        gf = float(get_flops(m_cpu, imgsz=imgsz))
        if gf > 0.0:
            return gf
        from torch.utils.flop_counter import FlopCounterMode

        x = torch.zeros((1, 3, imgsz, imgsz), dtype=torch.float32)
        with FlopCounterMode(display=False) as fc:
            _ = m_cpu(x)
        return float(fc.get_total_flops()) / 1e9
    except Exception:
        return -1.0


def bench_pair(
    baseline: nn.Module, candidate: nn.Module, device: torch.device,
    batch: int, half: bool, imgsz: int = 640, warmup: int = 20,
    iters: int = 40, rounds: int = 4,
):
    """Alternate model order on one device to limit clock and background-load drift."""
    models = {
        "baseline": copy.deepcopy(baseline).eval().to(device),
        "candidate": copy.deepcopy(candidate).eval().to(device),
    }
    if half:
        models = {key: model.half() for key, model in models.items()}
    dtype = torch.float16 if half else torch.float32
    x = torch.randn(batch, 3, imgsz, imgsz, device=device, dtype=dtype)
    samples = {"baseline": [], "candidate": []}
    with torch.no_grad():
        for model in models.values():
            for _ in range(warmup):
                _ = model(x)
        for round_idx in range(rounds):
            order = ("baseline", "candidate") if round_idx % 2 == 0 else ("candidate", "baseline")
            for key in order:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(iters):
                    _ = models[key](x)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                samples[key].append((time.perf_counter() - t0) / (iters * batch) * 1000.0)
    medians = {key: sorted(values)[len(values) // 2] for key, values in samples.items()}
    ratios = [c / b for b, c in zip(samples["baseline"], samples["candidate"])]
    median_ratio = sorted(ratios)[len(ratios) // 2]
    ratio_spread = (max(ratios) - min(ratios)) / median_ratio
    return medians, median_ratio, ratio_spread, samples


def randomize_bns(mod: nn.Module, neck_start: int | None = None):
    torch.manual_seed(7)
    with torch.no_grad():
        items = [(idx, sub) for idx, sub in enumerate(mod.model)] if (neck_start is not None and hasattr(mod, "model")) else [(999, mod)]
        for idx_l, sub in items:
            if idx_l >= (neck_start or 0):
                for m in sub.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        nn.init.uniform_(m.weight, 0.5, 1.5)
                        nn.init.uniform_(m.bias, -0.5, 0.5)
                        nn.init.uniform_(m.running_mean, -0.5, 0.5)
                        nn.init.uniform_(m.running_var, 0.5, 1.5)
            else:
                for m in sub.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        if m.weight is not None and m.weight.abs().max().item() >= 1e-6:
                            nn.init.uniform_(m.weight, 0.8, 1.2)
                        nn.init.uniform_(m.bias, -0.05, 0.05)
                        nn.init.uniform_(m.running_mean, -0.05, 0.05)
                        nn.init.uniform_(m.running_var, 0.8, 1.2)


def forward_pre_decoder(mdl: RTDETRDetectionModel, x_in: torch.Tensor):
    y = []
    for m in mdl.model[:-1]:
        inp = x_in if m.f == -1 else (y[m.f] if isinstance(m.f, int) else [x_in if j == -1 else y[j] for j in m.f])
        if hasattr(m, "backbone"):
            out = list(m(inp))
            for _ in range(5 - len(out)):
                out.insert(0, None)
            for i_idx, feat in enumerate(out):
                y.append(feat if i_idx in mdl.save else None)
            x_in = out[-1]
        else:
            x_in = m(inp)
            y.append(x_in if m.i in mdl.save else None)
    return [y[j] for j in mdl.model[-1].f]


def check_units():
    for cls, kwargs, shape in [
        (RepEdgeBlock, {"c1": 64, "c2": 64}, (2, 64, 40, 40)),
        (RepEdgeC3, {"c1": 128, "c2": 64, "n": 3, "e": 0.5}, (2, 128, 40, 40)),
        (RepEdgeAntiAliasDown, {"c1": 64, "c2": 64}, (2, 64, 80, 80)),
        (RepEdgeAntiAliasDown, {"c1": 64, "c2": 64}, (2, 64, 81, 79)),
    ]:
        m = cls(**kwargs).double().eval()
        randomize_bns(m)
        x = torch.randn(*shape, dtype=torch.float64)
        with torch.no_grad():
            y_train = m(x)
            m.switch_to_deploy()
            m.switch_to_deploy()  # verify idempotency
            y_deploy = m(x)
        diff = float((y_train - y_deploy).abs().max().item())
        print(f"[EQUIV] {cls.__name__:18s}: float64 max_diff = {diff:.3e}", flush=True)
        assert diff < 1e-4, f"{cls.__name__} deploy mismatch: {diff}"

    # A previous RepEdgePAN revision shadowed the historical Neck V2 class.
    from ultralytics.nn import tasks
    from ultralytics.nn.modules.neck_v2 import RepAntiAliasDown as NeckV2Down

    assert tasks.RepAntiAliasDown is NeckV2Down
    assert tasks.RepEdgeAntiAliasDown is RepEdgeAntiAliasDown

    # Verify SemGateFuse exact Concat identity at t=0 + non-zero gradient on alpha
    sg = SemGateFuse(256, 256).to(DEVICE).train()
    xh = torch.randn(2, 256, 40, 40, device=DEVICE, requires_grad=True)
    xl = torch.randn(2, 256, 40, 40, device=DEVICE, requires_grad=True)
    out = sg([xh, xl])
    cat_ref = torch.cat([xh, xl], dim=1)
    id_diff = float((out - cat_ref).abs().max().item())
    assert id_diff == 0.0, f"SemGateFuse t=0 != Concat: {id_diff}"
    (out * torch.randn_like(out)).sum().backward()
    alpha_grad = float(sg.alpha.grad.abs().max().item())
    assert alpha_grad > 0.0, f"SemGateFuse alpha.grad stuck at zero: {alpha_grad}"
    if USE_CUDA:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out_h = sg([xh.detach().half(), xl.detach().half()])
        assert out_h.dtype == torch.float16 and torch.isfinite(out_h).all()
    print(f"[PASS] SemGateFuse: t=0_concat_diff={id_diff:.1e} | |alpha.grad|={alpha_grad:.3e} | AMP=OK", flush=True)


def make_batch(size: int = 192, empty: bool = False):
    img = (torch.randn(2 if empty else 4, 3, size, size, device=DEVICE) * 0.5 + 0.5).contiguous()
    if empty:
        return {
            "img": img,
            "cls": torch.zeros((0, 1), dtype=torch.float32, device=DEVICE),
            "bboxes": torch.zeros((0, 4), dtype=torch.float32, device=DEVICE),
            "batch_idx": torch.zeros((0,), dtype=torch.long, device=DEVICE),
        }
    return {
        "img": img,
        "cls": torch.zeros((3, 1), dtype=torch.float32, device=DEVICE),
        "bboxes": torch.tensor(
            [
                [0.25, 0.30, 6.0 / size, 6.0 / size],
                [0.72, 0.65, 12.0 / size, 10.0 / size],
                [0.50, 0.45, 22.0 / size, 18.0 / size],
            ],
            dtype=torch.float32,
            device=DEVICE,
        ),
        "batch_idx": torch.tensor([0, 0, 2], dtype=torch.long, device=DEVICE),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true", help="Run on CPU even when CUDA is available")
    parser.add_argument("--unit-only", action="store_true", help="Check isolated modules and parser isolation only")
    parser.add_argument("--skip-speed", action="store_true", help="Skip latency benchmarking when the local GPU cannot fit batch 16")
    parser.add_argument("--variant", choices=("gated", "edgeprior", "edgeprior96"), default="gated")
    parser.add_argument("--bench-warmup", type=int, default=20)
    parser.add_argument("--bench-iters", type=int, default=40)
    args = parser.parse_args()
    torch.manual_seed(0)
    gpu_name = torch.cuda.get_device_name(DEVICE) if USE_CUDA else "CPU"
    print(f"[ENV] torch={torch.__version__} | device={DEVICE} ({gpu_name}) | variant={args.variant}", flush=True)
    check_units()
    if args.unit_only:
        print("[PASS] Isolated module and parser checks completed; full-model and speed checks were not run.", flush=True)
        return

    candidate_specs = {
        "gated": (
            ("R18_Neck_RepEdgePAN", "r18_neck_repedge_pan.yaml"),
            ("Imp1_Neck_RepEdgePAN", "imp1_neck_repedge_pan.yaml"),
        ),
        "edgeprior": (
            ("R18_Neck_EdgePriorCCFM", "r18_neck_edgeprior_ccfm.yaml"),
            ("Imp1_Neck_EdgePriorCCFM", "imp1_neck_edgeprior_ccfm.yaml"),
        ),
        "edgeprior96": (
            ("R18_Neck_EdgePriorCCFM96", "r18_neck_edgeprior_ccfm96.yaml"),
            ("Imp1_Neck_EdgePriorCCFM96", "imp1_neck_edgeprior_ccfm96.yaml"),
        ),
    }
    r18_candidate, imp1_candidate = candidate_specs[args.variant]
    specs = [
        ("Baseline_R18", REPO_ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml", False, 8),
        (r18_candidate[0], REPO_ROOT / "RTDETR_Final_Paper_Suite/configs" / r18_candidate[1], True, 8),
        ("Imp1_Backbone_HRNetStarFast", REPO_ROOT / "RTDETR_Final_Paper_Suite/configs/final_imp1_backbone_hrnetstarfast.yaml", False, 4),
        (imp1_candidate[0], REPO_ROOT / "RTDETR_Final_Paper_Suite/configs" / imp1_candidate[1], True, 4),
    ]

    results = {}
    speed_models = {}
    for name, yp, is_repedge, neck_start in specs:
        assert yp.is_file(), f"Missing YAML: {yp}"
        if is_repedge:
            baseline_path = specs[0][1] if neck_start == 8 else specs[2][1]
            baseline_yaml = yaml.safe_load(baseline_path.read_text(encoding="utf-8"))
            candidate_yaml = yaml.safe_load(yp.read_text(encoding="utf-8"))
            assert candidate_yaml["backbone"] == baseline_yaml["backbone"], f"{name} changes the backbone"
            assert candidate_yaml["head"][-1] == baseline_yaml["head"][-1], f"{name} changes the decoder"
        # Parse nc=80 and nc=1
        m80 = RTDETRDetectionModel(load_yaml_nopre(yp, nc=80), nc=80, verbose=False).to(DEVICE).eval()
        with torch.no_grad():
            y80 = m80(torch.randn(1, 3, 640, 640, device=DEVICE))[0]
        assert y80.shape == (1, 300, 84)
        del m80

        mdl = RTDETRDetectionModel(load_yaml_nopre(yp, nc=1), nc=1, verbose=False).to(DEVICE)
        train_p = sum(p.numel() for p in mdl.parameters()) / 1e6

        if is_repedge:
            n_reb = sum(1 for m in mdl.modules() if isinstance(m, RepEdgeBlock))
            n_aad = sum(1 for m in mdl.modules() if isinstance(m, RepEdgeAntiAliasDown))
            n_sg = sum(1 for m in mdl.modules() if isinstance(m, SemGateFuse))
            expected_gates = 2 if args.variant == "gated" else 0
            assert n_reb > 0 and n_aad == 2 and n_sg == expected_gates, f"{name} unexpected module counts: {(n_reb, n_aad, n_sg)}"

            # Full-model deploy equivalence
            m_eq = copy.deepcopy(mdl).cpu().eval()
            randomize_bns(m_eq, neck_start=neck_start)
            x_eq = torch.randn(1, 3, 128, 128)
            with torch.no_grad():
                m_f32 = copy.deepcopy(m_eq).fuse(verbose=False).eval()
                rel32 = max(
                    ((a - b).abs().max() / (a.abs().max() + 1e-12)).item()
                    for a, b in zip(forward_pre_decoder(m_eq, x_eq), forward_pre_decoder(m_f32, x_eq))
                )
                assert rel32 < 1e-4, f"{name} FP32 deploy diff={rel32:.3e}"

                m64_pre = copy.deepcopy(m_eq).double().eval()
                m64_post = copy.deepcopy(m64_pre).fuse(verbose=False).eval()
                abs64 = max(
                    (a - b).abs().max().item()
                    for a, b in zip(forward_pre_decoder(m64_pre, x_eq.double()), forward_pre_decoder(m64_post, x_eq.double()))
                )
                assert abs64 < 1e-4, f"{name} FP64 deploy max_diff={abs64:.3e}"
                print(f"[FUSE] {name}: FP32 relative={rel32:.3e}, FP64 max_diff={abs64:.3e}", flush=True)
            del m_eq, m_f32, m64_pre, m64_post

            # AMP FP16 mixed + empty GT backward + EMA + pickle
            mdl.train()
            amp_dev = "cuda" if USE_CUDA else "cpu"
            amp_dtype = torch.float16 if USE_CUDA else torch.bfloat16
            for emp in (False, True):
                mdl.zero_grad(set_to_none=True)
                with torch.amp.autocast(amp_dev, dtype=amp_dtype):
                    loss, items = mdl.loss(make_batch(size=192 if USE_CUDA else 128, empty=emp))
                assert torch.isfinite(loss) and torch.isfinite(items).all()
                scaler = torch.amp.GradScaler("cuda", enabled=USE_CUDA, init_scale=1.0)
                optimizer = torch.optim.SGD(mdl.parameters(), lr=0.0)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grads = [p.grad for p in mdl.parameters() if p.grad is not None]
                bad = [pname for pname, p in mdl.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
                assert grads and not bad, f"{name} nonfinite gradients, empty={emp}, loss={loss.item():.4f}, bad={bad[:8]}"
                del optimizer
            mdl.zero_grad(set_to_none=True)
            mdl.eval()
            ema = copy.deepcopy(mdl).cpu().eval()
            with tempfile.TemporaryDirectory() as tmpdir:
                ckpt = Path(tmpdir) / "repedge_checkpoint.pt"
                torch.save({"model": mdl.cpu(), "ema": ema}, ckpt)
                loaded = torch.load(ckpt, map_location="cpu", weights_only=False)
                assert isinstance(loaded["model"], RTDETRDetectionModel)
                assert isinstance(loaded["ema"], RTDETRDetectionModel)
                x_ckpt = torch.randn(1, 3, 128, 128)
                with torch.no_grad():
                    expected = mdl(x_ckpt)[0]
                    for key in ("model", "ema"):
                        actual = loaded[key](x_ckpt)[0]
                        assert torch.allclose(expected, actual, atol=1e-5, rtol=1e-5), f"{name} {key} checkpoint mismatch"
            mdl.to(DEVICE)

        fused = copy.deepcopy(mdl).eval().fuse(verbose=False)
        for m in fused.modules():
            if isinstance(m, (RepEdgeBlock, RepEdgeAntiAliasDown)):
                assert m.deploy_conv is not None, f"{name} unfused {type(m).__name__}!"
        bn_pre = sum(1 for mod in list(fused.model[:-1]) for sub in mod.modules() if isinstance(sub, nn.BatchNorm2d))
        assert bn_pre == 0, f"{name} residual pre-decoder BNs={bn_pre}"
        grads_left = sum(p.numel() for p in fused.parameters() if p.requires_grad)
        assert grads_left == 0, f"{name} residual trainable params={grads_left}"
        if is_repedge:
            with torch.no_grad():
                y_fused = fused(torch.randn(1, 3, 640, 640, device=DEVICE))[0]
            assert y_fused.shape == (1, 300, 5), f"{name} fused output shape={tuple(y_fused.shape)}"

        deploy_p = sum(p.numel() for p in fused.parameters()) / 1e6
        gf = safe_gflops(fused, 640)
        if not args.skip_speed:
            if not USE_CUDA:
                raise RuntimeError("FP16 b16 speed acceptance requires CUDA; use --skip-speed for CPU checks")
            speed_models[name] = copy.deepcopy(fused).cpu().eval()
        results[name] = {
            "train_p": train_p,
            "deploy_p": deploy_p,
            "gflops": gf,
            "fp16_ms": float("nan"),
            "fp16_fps": float("nan"),
            "fp32_ms": float("nan"),
            "fp32_fps": float("nan"),
        }
        del mdl, fused
        if USE_CUDA:
            torch.cuda.empty_cache()

    speed_failures = []
    if not args.skip_speed:
        for candidate, baseline in (
            (r18_candidate[0], "Baseline_R18"),
            (imp1_candidate[0], "Imp1_Backbone_HRNetStarFast"),
        ):
            for label, batch, half in (("fp16", 16, True), ("fp32", 1, False)):
                medians, ratio, spread, samples = bench_pair(
                    speed_models[baseline], speed_models[candidate], DEVICE,
                    batch, half, 640, args.bench_warmup, args.bench_iters,
                )
                for key, name in (("baseline", baseline), ("candidate", candidate)):
                    ms = medians[key]
                    results[name][f"{label}_ms"] = ms
                    results[name][f"{label}_fps"] = 1000.0 / ms
                print(
                    f"[PAIRED] {candidate} / {baseline} {label}_b{batch}: "
                    f"ratio={ratio:.3f}x, ratio_spread={spread:.1%}, "
                    f"baseline_samples={[round(v, 2) for v in samples['baseline']]}, "
                    f"candidate_samples={[round(v, 2) for v in samples['candidate']]}",
                    flush=True,
                )
                if spread > 0.05:
                    speed_failures.append(f"{candidate} {label}: unstable timing ({spread:.1%} ratio spread)")
                elif ratio > 1.0:
                    speed_failures.append(f"{candidate} {label}: slower than {baseline} ({ratio:.3f}x)")
                torch.cuda.empty_cache()

    print(f"\n=== {args.variant} Deploy & Speed Summary (ms per image; b16 is throughput latency) ===", flush=True)
    for name, *_ in specs:
        row = results[name]
        print(
            f"{name:28s} | TrainP={row['train_p']:5.2f}M DeployP={row['deploy_p']:5.2f}M | GFLOPs={row['gflops']:5.2f} | "
            f"FP16_b16={row['fp16_ms']:5.2f}ms/{row['fp16_fps']:6.1f}FPS | FP32_b1={row['fp32_ms']:5.2f}ms/{row['fp32_fps']:5.1f}FPS",
            flush=True,
        )

    # CLI dry-run via train_final_suite.py
    from RTDETR_Final_Paper_Suite.train_final_suite import MODEL_SPECS

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as tf:
        tf.write("path: .\ntrain: images/train\nval: images/val\nnames:\n  0: drone\n")
        tmp_data = tf.name
    try:
        for mkey in (r18_candidate[0], imp1_candidate[0]):
            assert mkey in MODEL_SPECS
            cmd = [
                sys.executable,
                str(REPO_ROOT / "RTDETR_Final_Paper_Suite" / "train_final_suite.py"),
                "--dataset",
                "DUT-Anti-UAV",
                "--model",
                mkey,
                "--data",
                tmp_data,
                "--epochs",
                "150",
                "--batch",
                "8",
                "--micro-batch",
                "8",
                "--workers",
                "4",
                "--seed",
                "0",
                "--device",
                "0",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            assert res.returncode == 0, f"Dry-run failed for {mkey}:\n{res.stderr}\n{res.stdout}"
    finally:
        if os.path.exists(tmp_data):
            os.remove(tmp_data)

    if speed_failures:
        raise AssertionError(f"Speed acceptance not established: {speed_failures}")
    if args.skip_speed:
        print(f"[PASS] {args.variant} structural, fusion, AMP, checkpoint, and CLI checks; speed was not measured.", flush=True)
    else:
        print(f"[PASS] {args.variant} structural, fusion, AMP, checkpoint, CLI, and same-device speed checks.", flush=True)


if __name__ == "__main__":
    main()
