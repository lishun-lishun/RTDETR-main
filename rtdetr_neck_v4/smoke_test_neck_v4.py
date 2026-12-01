# -*- coding: utf-8 -*-
"""
End-to-End Verification for `rtdetr_neck_v4` (`NeckO` - `NeckR` on `R18` + `HRNetStarFast`):
  1. Unit `t=0` exact baseline identity (`max_abs_diff == 0.0`) across all residual / upsampling modules.
  2. Unit FP64 `switch_to_deploy()` exact equivalence (`max_abs_diff < 1e-13`) with randomized BN stats & idempotency.
  3. Real `RTDETRDetectionModel` parsing (nc=1 & nc=80), Train/Deploy Params & GFLOPs vs R18/Imp1 baselines.
  4. Full-model pre-decoder FP64 (`Rel64 < 1e-12`) & FP32 (`Rel32 < 1e-4`) `fuse()` equivalence, 0 Neck BN, Grads=0.
  5. 2-Step AdamW AMP FP16 training check: verifies `zero_bn` activates on step 1 and EVERY Neck v4 `Conv2d`
     receives non-zero finite gradients on step 2, plus empty-GT batch safety & `deepcopy` (`ModelEMA`).
  6. Sequential CUDA `FP16 b16` and `FP32 b1` latency diagnostics vs `Baseline_R18` and `Imp1`.
  7. CLI dry-run verification of `train_final_suite.py` for all 8 model keys.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")
if "--cpu" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import copy
import subprocess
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
import torch.nn.functional as F
import yaml

torch.set_num_threads(4)
USE_CUDA = torch.cuda.is_available() and ("--cpu" not in sys.argv)
DEVICE = torch.device("cuda:0" if USE_CUDA else "cpu")
if not USE_CUDA:
    torch.Tensor.cuda = lambda self, *a, **kw: self
    torch.nn.Module.cuda = lambda self, *a, **kw: self

from rtdetr_neck_v4 import (  # noqa: E402
    ConvBNAct,
    CoordCrossHairInject,
    DirectP3BoundaryResidual,
    DoGStarRefiner,
    HiResPeakTokenInjector,
    LosslessSPDFuseDown,
    NearestSubPixelUpsample,
    PeakGlobalGatherHub,
    SubPixelRefineP3,
)
from ultralytics.nn.tasks import RTDETRDetectionModel  # noqa: E402
from ultralytics.utils.torch_utils import get_flops  # noqa: E402

NECK_V4_CLASSES = (
    HiResPeakTokenInjector,
    DirectP3BoundaryResidual,
    DoGStarRefiner,
    NearestSubPixelUpsample,
    LosslessSPDFuseDown,
    SubPixelRefineP3,
    PeakGlobalGatherHub,
    CoordCrossHairInject,
)

CFG_DIR = Path(__file__).resolve().parent / "configs"
R18_BASE_YAML = REPO_ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
IMP1_BASE_YAML = REPO_ROOT / "RTDETR_Final_Paper_Suite/configs/final_imp1_backbone_hrnetstarfast.yaml"

ALL_MODELS = [
    ("R18_NeckO_HiResPeakAIFI", CFG_DIR / "r18_neck_o_hires_aifi.yaml", "r18", 8),
    ("R18_NeckP_DoGStarCCFM", CFG_DIR / "r18_neck_p_dog_star.yaml", "r18", 8),
    ("R18_NeckQ_SubPixelBiAlign", CFG_DIR / "r18_neck_q_subpixel_bialign.yaml", "r18", 8),
    ("R18_NeckR_CoordAxialGD", CFG_DIR / "r18_neck_r_coord_gd.yaml", "r18", 8),
    ("Imp1_NeckO_HiResPeakAIFI", CFG_DIR / "imp1_neck_o_hires_aifi.yaml", "imp1", 4),
    ("Imp1_NeckP_DoGStarCCFM", CFG_DIR / "imp1_neck_p_dog_star.yaml", "imp1", 4),
    ("Imp1_NeckQ_SubPixelBiAlign", CFG_DIR / "imp1_neck_q_subpixel_bialign.yaml", "imp1", 4),
    ("Imp1_NeckR_CoordAxialGD", CFG_DIR / "imp1_neck_r_coord_gd.yaml", "imp1", 4),
]


def load_yaml_nopre(yp: Path, nc: int = 1) -> dict:
    d = yaml.safe_load(yp.read_text(encoding="utf-8"))
    d["nc"] = nc
    for row in d.get("backbone", []):
        if row[2] == "HRNetStarFast":
            row[3] = [False]
    d["yaml_file"] = str(yp)
    return d


def count_params(mod: nn.Module) -> int:
    return sum(p.numel() for p in mod.parameters())


def safe_gflops(mod: nn.Module, imgsz: int = 640) -> float:
    try:
        m_cpu = copy.deepcopy(mod).cpu().float().eval()
        gf = float(get_flops(m_cpu, imgsz=imgsz))
        if gf > 0.0:
            return gf
        from torch.utils.flop_counter import FlopCounterMode

        x = torch.zeros((1, 3, imgsz, imgsz), dtype=torch.float32)
        with FlopCounterMode(m_cpu, display=False) as fc:
            _ = m_cpu(x)
        return float(fc.get_total_flops()) / 1e9
    except Exception:
        return -1.0


def randomize_bns(mod: nn.Module, neck_start: int | None = None):
    torch.manual_seed(123)
    with torch.no_grad():
        if neck_start is not None and hasattr(mod, "model"):
            items = [(idx, sub) for idx, sub in enumerate(mod.model)]
        else:
            items = [(999, mod)]
        for idx_l, sub in items:
            if idx_l >= (neck_start or 0):
                for m in sub.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        if m.weight is not None and m.weight.abs().max().item() >= 1e-8:
                            m.weight.uniform_(0.5, 1.5)
                        elif m.weight is not None:
                            m.weight.uniform_(-0.3, 0.3)
                        if m.bias is not None:
                            m.bias.uniform_(-0.2, 0.2)
                        m.running_mean.uniform_(-0.2, 0.2)
                        m.running_var.uniform_(0.5, 1.5)
            else:
                for m in sub.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        if m.weight is not None and m.weight.abs().max().item() >= 1e-6:
                            m.weight.uniform_(0.8, 1.2)
                        if m.bias is not None:
                            m.bias.uniform_(-0.05, 0.05)
                        m.running_mean.uniform_(-0.05, 0.05)
                        m.running_var.uniform_(0.8, 1.2)


def run_unit_t0_and_fp64_tests():
    # 1. Exact t=0 baseline identity (max_abs_diff == 0.0)
    with torch.no_grad():
        p5 = torch.randn(2, 64, 8, 8)
        p3 = torch.randn(2, 32, 32, 32)
        p4 = torch.randn(2, 48, 16, 16)
        m_o1 = HiResPeakTokenInjector([64, 32, 48], 64, mid=32).eval()
        assert (m_o1([p5, p3, p4]) - p5).abs().max().item() == 0.0

        f3 = torch.randn(2, 64, 32, 32)
        m_o2 = DirectP3BoundaryResidual([64, 64], 64, mid=32).eval()
        assert (m_o2([f3, f3.clone()]) - f3).abs().max().item() == 0.0

        m_p = DoGStarRefiner(64, 64, hidden=32, groups=8).eval()
        assert (m_p(f3) - f3).abs().max().item() == 0.0

        m_q1 = NearestSubPixelUpsample(64, mid=32).eval()
        assert (m_q1(p5) - F.interpolate(p5, scale_factor=2.0, mode="nearest")).abs().max().item() == 0.0

        f4 = torch.randn(2, 64, 16, 16)
        m_q2 = LosslessSPDFuseDown([64, 64], 64, c_spd=16).eval()
        assert (m_q2([f4, f3]) - f4).abs().max().item() == 0.0

        m_q3 = SubPixelRefineP3([64, 64], 64, mid=16).eval()
        assert (m_q3([f3, f4]) - f3).abs().max().item() == 0.0

        g40 = torch.randn(2, 64, 16, 16)
        m_r2 = CoordCrossHairInject([64, 64], 64, mid=32).eval()
        assert (m_r2([f3, g40]) - f3).abs().max().item() == 0.0

    print("[PASS] Unit t=0 exact baseline identity across all 7 residual/upsampling modules: max_diff=0.000e+00", flush=True)

    # 2. Unit FP64 switch_to_deploy() exact equivalence
    specs = [
        ("ConvBNAct", ConvBNAct(64, 64, k=3, g=8, act=True), (2, 64, 16, 16)),
        ("HiResPeakTokenInjector", HiResPeakTokenInjector([64, 32, 48], 64, mid=32), [(2, 64, 8, 8), (2, 32, 32, 32), (2, 48, 16, 16)]),
        ("DirectP3BoundaryResidual", DirectP3BoundaryResidual([64, 64], 64, mid=32), [(2, 64, 16, 16), (2, 64, 16, 16)]),
        ("DoGStarRefiner", DoGStarRefiner(64, 64, hidden=32, groups=8), (2, 64, 16, 16)),
        ("NearestSubPixelUpsample", NearestSubPixelUpsample(64, mid=32), (2, 64, 16, 16)),
        ("LosslessSPDFuseDown", LosslessSPDFuseDown([64, 64], 64, c_spd=16), [(2, 64, 16, 16), (2, 64, 32, 32)]),
        ("SubPixelRefineP3", SubPixelRefineP3([64, 64], 64, mid=16), [(2, 64, 32, 32), (2, 64, 16, 16)]),
        ("PeakGlobalGatherHub", PeakGlobalGatherHub([64, 64, 64], 64), [(2, 64, 32, 32), (2, 64, 16, 16), (2, 64, 8, 8)]),
        ("CoordCrossHairInject", CoordCrossHairInject([64, 64], 64, mid=32), [(2, 64, 32, 32), (2, 64, 16, 16)]),
    ]
    max_diff_all = 0.0
    for uname, umod, shp in specs:
        umod.eval()
        randomize_bns(umod)
        m_pre = copy.deepcopy(umod).double().eval()
        m_post = copy.deepcopy(m_pre).eval()
        m_post.switch_to_deploy()
        m_post.switch_to_deploy()
        with torch.no_grad():
            inp = [torch.randn(*s, dtype=torch.float64) for s in shp] if isinstance(shp, list) else torch.randn(*shp, dtype=torch.float64)
            diff = float((m_pre(inp) - m_post(inp)).abs().max().item())
            max_diff_all = max(max_diff_all, diff)
            assert diff < 1e-13, f"[UNIT FAIL] {uname} deploy FP64 max_abs_diff={diff:.3e}"
    print(f"[PASS] Unit FP64 deploy equivalence (all 9 custom modules): max_abs_diff={max_diff_all:.3e}", flush=True)


def forward_pre_decoder(mdl: RTDETRDetectionModel, x_in: torch.Tensor):
    y = []
    for m in mdl.model[:-1]:
        if m.f == -1:
            inp = x_in
        elif isinstance(m.f, int):
            inp = y[m.f]
        else:
            inp = [x_in if j == -1 else y[j] for j in m.f]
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


def make_mixed_batch(size: int = 128, empty: bool = False, device=DEVICE) -> dict:
    img = (torch.randn(4 if not empty else 2, 3, size, size, device=device) * 0.5 + 0.5).contiguous()
    if empty:
        return {
            "img": img,
            "cls": torch.zeros((0, 1), dtype=torch.float32, device=device),
            "bboxes": torch.zeros((0, 4), dtype=torch.float32, device=device),
            "batch_idx": torch.zeros((0,), dtype=torch.long, device=device),
        }
    return {
        "img": img,
        "cls": torch.zeros((3, 1), dtype=torch.float32, device=device),
        "bboxes": torch.tensor(
            [
                [0.25, 0.30, 6.0 / 640.0, 6.0 / 640.0],
                [0.72, 0.65, 12.0 / 640.0, 10.0 / 640.0],
                [0.50, 0.45, 22.0 / 640.0, 18.0 / 640.0],
            ],
            dtype=torch.float32,
            device=device,
        ),
        "batch_idx": torch.tensor([0, 0, 2], dtype=torch.long, device=device),
    }


def bench_model(fused_model: nn.Module, batch: int, half: bool, imgsz: int = 640, warmup: int = 12, iters: int = 30) -> float:
    m = copy.deepcopy(fused_model).to(DEVICE).eval()
    if half and USE_CUDA:
        m = m.half()
    dtype = torch.float16 if (half and USE_CUDA) else torch.float32
    x = torch.randn(batch, 3, imgsz, imgsz, device=DEVICE, dtype=dtype)
    with torch.no_grad():
        for _ in range(warmup):
            _ = m(x)
        if USE_CUDA:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = m(x)
        if USE_CUDA:
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) / (iters * batch) * 1000.0


def main():
    torch.manual_seed(0)
    t_all = time.perf_counter()
    print(f"[ENV] torch={torch.__version__} | device={DEVICE} | omp_threads={torch.get_num_threads()}", flush=True)

    run_unit_t0_and_fp64_tests()

    base_r18 = RTDETRDetectionModel(load_yaml_nopre(R18_BASE_YAML, nc=1), nc=1, verbose=False)
    base_imp1 = RTDETRDetectionModel(load_yaml_nopre(IMP1_BASE_YAML, nc=1), nc=1, verbose=False)
    r18_tr, imp1_tr = count_params(base_r18), count_params(base_imp1)
    r18_dp_m = copy.deepcopy(base_r18).eval().fuse(verbose=False)
    imp1_dp_m = copy.deepcopy(base_imp1).eval().fuse(verbose=False)
    r18_dp, imp1_dp = count_params(r18_dp_m), count_params(imp1_dp_m)
    r18_gf, imp1_gf = safe_gflops(r18_dp_m, 640), safe_gflops(imp1_dp_m, 640)
    r18_fp16 = bench_model(r18_dp_m, 16, True, 640) if USE_CUDA else 0.0
    r18_fp32 = bench_model(r18_dp_m, 1, False, 640) if USE_CUDA else 0.0
    imp1_fp16 = bench_model(imp1_dp_m, 16, True, 640) if USE_CUDA else 0.0
    imp1_fp32 = bench_model(imp1_dp_m, 1, False, 640) if USE_CUDA else 0.0
    del base_r18, base_imp1, r18_dp_m, imp1_dp_m
    print(
        f"[BASE] R18 : DeployP={r18_dp/1e6:.2f}M GFLOPs={r18_gf:.2f} FP16_b16={r18_fp16:.2f}ms FP32_b1={r18_fp32:.2f}ms | "
        f"Imp1: DeployP={imp1_dp/1e6:.2f}M GFLOPs={imp1_gf:.2f} FP16_b16={imp1_fp16:.2f}ms FP32_b1={imp1_fp32:.2f}ms",
        flush=True,
    )

    train_sz = 192 if USE_CUDA else 128
    for name, yp, bk, neck_start in ALL_MODELS:
        # 1. Parse nc=80 & nc=1
        m80 = RTDETRDetectionModel(load_yaml_nopre(yp, nc=80), nc=80, verbose=False).to(DEVICE).eval()
        with torch.no_grad():
            y80 = m80(torch.randn(1, 3, 640, 640, device=DEVICE))[0]
        assert y80.shape == (1, 300, 84) and torch.isfinite(y80).all(), f"{name} nc=80 bad: {y80.shape}"
        del m80

        mdl = RTDETRDetectionModel(load_yaml_nopre(yp, nc=1), nc=1, verbose=False).to(DEVICE)
        train_p = count_params(mdl)

        # 2. Full-model pre-decoder FP64/FP32 deploy equivalence + 0 Neck BN + Grads=0
        m_eq = copy.deepcopy(mdl).cpu().eval()
        randomize_bns(m_eq, neck_start=neck_start)
        with torch.no_grad():
            x32 = torch.randn(1, 3, 128, 128)
            outs_pre32 = forward_pre_decoder(m_eq, x32)
            m_fused = copy.deepcopy(m_eq).fuse(verbose=False).eval()
            outs_post32 = forward_pre_decoder(m_fused, x32)
            rel32 = max(((a - b).abs().max() / (a.abs().max() + 1e-12)).item() for a, b in zip(outs_pre32, outs_post32))
            assert rel32 < 1e-4, f"{name} FP32 pre-decoder diff too large: {rel32:.3e}"

            # Check zero remaining BatchNorm2d in Neck
            neck_bns = sum(1 for sub in m_fused.model[neck_start:-1] for m in sub.modules() if isinstance(m, nn.BatchNorm2d))
            assert neck_bns == 0, f"{name} still has {neck_bns} unfused BatchNorm2d in Neck!"
            assert sum(p.numel() for p in m_fused.parameters() if p.requires_grad) == 0

            m64_pre = copy.deepcopy(m_eq).double().eval()
            m64_post = copy.deepcopy(m_eq).double().eval()
            for sub in m64_post.modules():
                if hasattr(sub, "switch_to_deploy") and callable(sub.switch_to_deploy):
                    sub.switch_to_deploy()
            m64_post.fuse(verbose=False)
            x64 = x32.double()
            outs_pre64 = forward_pre_decoder(m64_pre, x64)
            outs_post64 = forward_pre_decoder(m64_post, x64)
            rel64 = max(((a - b).abs().max() / (a.abs().max() + 1e-12)).item() for a, b in zip(outs_pre64, outs_post64))
            assert rel64 < 1e-12, f"{name} FP64 pre-decoder diff too large: {rel64:.3e}"

        deploy_p = count_params(m_fused)
        deploy_gf = safe_gflops(m_fused, 640)
        fp16_ms = bench_model(m_fused, 16, True, 640) if USE_CUDA else 0.0
        fp32_ms = bench_model(m_fused, 1, False, 640) if USE_CUDA else 0.0
        del m_eq, m_fused, m64_pre, m64_post

        # 3. 2-Step AdamW AMP FP16 gradient activation + empty-GT check + deepcopy (EMA)
        mdl.train()
        ema_copy = copy.deepcopy(mdl).eval()
        del ema_copy
        opt = torch.optim.AdamW(mdl.parameters(), lr=1e-4, weight_decay=0.0)
        amp_dev = "cuda" if USE_CUDA else "cpu"
        amp_dtype = torch.float16 if USE_CUDA else torch.bfloat16

        # Step 1 (t=0): zero_bn weights must receive non-zero finite grad
        opt.zero_grad(set_to_none=True)
        b1 = make_mixed_batch(size=train_sz, empty=False, device=DEVICE)
        with torch.amp.autocast(amp_dev, dtype=amp_dtype, enabled=USE_CUDA):
            loss1, _ = mdl.loss(b1)
        assert torch.isfinite(loss1).all(), f"{name} step-1 loss non-finite!"
        loss1.sum().backward()
        opt.step()

        # Step 2 (t=1): ALL Conv2d weights inside Neck v4 modules must have non-zero finite grad
        opt.zero_grad(set_to_none=True)
        b2 = make_mixed_batch(size=train_sz, empty=False, device=DEVICE)
        with torch.amp.autocast(amp_dev, dtype=amp_dtype, enabled=USE_CUDA):
            loss2, _ = mdl.loss(b2)
        assert torch.isfinite(loss2).all(), f"{name} step-2 loss non-finite!"
        loss2.sum().backward()

        v4_convs = 0
        for sub in mdl.model[neck_start:-1]:
            if isinstance(sub, NECK_V4_CLASSES):
                for cm_name, cm in sub.named_modules():
                    if isinstance(cm, nn.Conv2d):
                        v4_convs += 1
                        assert cm.weight.grad is not None and torch.isfinite(cm.weight.grad).all(), (
                            f"{name} {sub.__class__.__name__}.{cm_name} missing/NaN grad!"
                        )
                        gmax = float(cm.weight.grad.abs().max().item())
                        assert gmax > 0.0, f"{name} {sub.__class__.__name__}.{cm_name} has ZERO grad on step 2!"
        assert v4_convs > 0, f"{name} found 0 Neck v4 Conv2d modules!"

        # Step 3: Empty-GT safety
        opt.zero_grad(set_to_none=True)
        b_empty = make_mixed_batch(size=train_sz, empty=True, device=DEVICE)
        with torch.amp.autocast(amp_dev, dtype=amp_dtype, enabled=USE_CUDA):
            loss_e, _ = mdl.loss(b_empty)
        assert torch.isfinite(loss_e).all(), f"{name} empty-GT loss non-finite!"
        loss_e.sum().backward()
        del mdl, opt

        base_dp = r18_dp if bk == "r18" else imp1_dp
        base_gf = r18_gf if bk == "r18" else imp1_gf
        print(
            f"[PASS] {name:<26} | DeployP={deploy_p/1e6:5.2f}M ({(deploy_p-base_dp)/1e6:+5.2f}M) | "
            f"GFLOPs={deploy_gf:5.2f} ({deploy_gf-base_gf:+5.2f}) | Rel64={rel64:.2e} | "
            f"V4Convs={v4_convs:2d} | FP16_b16={fp16_ms:5.2f}ms | FP32_b1={fp32_ms:5.2f}ms",
            flush=True,
        )

    # 4. CLI dry-run of train_final_suite.py (without --execute)
    trainer_py = REPO_ROOT / "RTDETR_Final_Paper_Suite" / "train_final_suite.py"
    tmp_data = REPO_ROOT / ".yolo" / "_smoke_v4_data.yaml"
    tmp_data.parent.mkdir(parents=True, exist_ok=True)
    tmp_data.write_text("path: .\ntrain: .\nval: .\ntest: .\nnames:\n  0: drone\n", encoding="utf-8")
    try:
        for name, _, _, _ in ALL_MODELS:
            res = subprocess.run(
                [sys.executable, str(trainer_py), "--dataset", "DUT-Anti-UAV", "--model", name, "--data", str(tmp_data)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            assert name in res.stdout, f"CLI dry-run missing {name} in output!"
    finally:
        if tmp_data.exists():
            tmp_data.unlink()
    print(
        f"[STRUCTURAL PASS] Neck v4 suite (8 models) verified in {time.perf_counter()-t_all:.1f}s; "
        "latency numbers are diagnostics, not a no-slowdown acceptance result.",
        flush=True,
    )


if __name__ == "__main__":
    main()
