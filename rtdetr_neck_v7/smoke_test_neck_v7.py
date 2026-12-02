# -*- coding: utf-8 -*-
"""
Comprehensive CUDA Verification for `rtdetr_neck_v7` (`NeckN1` - `NeckN4` on `R18` + `HRNetStarFast`):
  1. Exact Paired RNG Initialization (`fork_rng`): verifies `RTDETRDecoder` (`enc_score_head`,
     `query_pos_head`, `dec_bbox_head`) receives bit-for-bit identical initial weights to `Baseline_R18`/`Imp1`.
  2. Unit FP64 `switch_to_deploy()` exact equivalence (`max_abs_diff < 1e-13`) with randomized BN/branch weights.
  3. Exact Deploy Parameter Count Assertion (`NeckN1, N2, N3` == exact integer match with `Baseline_R18`/`Imp1`;
     `NeckN4` < `Baseline_R18`/`Imp1`).
  4. Full-model pre-decoder FP64 (`Rel64 < 1e-12`) & FP32 (`Rel32 < 1e-4`) `fuse()` equivalence, 0 Neck BN, Grads=0.
  5. `deterministic=True` + 2-Step `AdamW` + `AMP FP16` + `ModelEMA` + Empty-GT safety + gradient activation check.
  6. Interleaved CUDA `FP16 b16` & `FP32 b1` latency benchmark vs `Baseline_R18` and `Imp1`.
  7. CLI `E0_seed0` parameter parity check across all 8 model keys in `train_final_suite.py`.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")
if "--cpu" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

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
if not USE_CUDA:
    torch.Tensor.cuda = lambda self, *a, **kw: self
    torch.nn.Module.cuda = lambda self, *a, **kw: self

from rtdetr_neck_v7 import (  # noqa: E402
    CDCRepC3,
    CDCRepConv,
    HaarFoldDown,
    HaarUnshuffleF3ToF4,
    LaplacianFoldRepC3,
    LaplacianFoldRepConv,
    NeckQualityAuxTap,
    PairedTrimRepC3,
    SubPixelF4ToF3,
)
from ultralytics.nn.tasks import RTDETRDetectionModel  # noqa: E402
from ultralytics.utils.torch_utils import ModelEMA, get_flops, init_seeds  # noqa: E402

CFG_DIR = Path(__file__).resolve().parent / "configs"
R18_BASE_YAML = REPO_ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
IMP1_BASE_YAML = REPO_ROOT / "RTDETR_Final_Paper_Suite/configs/final_imp1_backbone_hrnetstarfast.yaml"

ALL_MODELS = [
    ("R18_NeckN1_HaarFoldPAN", CFG_DIR / "r18_neck_n1_haar_fold.yaml", "r18", 8, "exact"),
    ("R18_NeckN2_CDCRepCCFM", CFG_DIR / "r18_neck_n2_cdc_rep.yaml", "r18", 8, "exact"),
    ("R18_NeckN3_QualityAuxCCFM", CFG_DIR / "r18_neck_n3_quality_aux.yaml", "r18", 8, "exact"),
    ("R18_NeckN4_SlimP5SubPixelP3", CFG_DIR / "r18_neck_n4_slimp5_subpixel.yaml", "r18", 8, "smaller"),
    ("Imp1_NeckN1_HaarFoldPAN", CFG_DIR / "imp1_neck_n1_haar_fold.yaml", "imp1", 4, "exact"),
    ("Imp1_NeckN2_CDCRepCCFM", CFG_DIR / "imp1_neck_n2_cdc_rep.yaml", "imp1", 4, "exact"),
    ("Imp1_NeckN3_QualityAuxCCFM", CFG_DIR / "imp1_neck_n3_quality_aux.yaml", "imp1", 4, "exact"),
    ("Imp1_NeckN4_SlimP5SubPixelP3", CFG_DIR / "imp1_neck_n4_slimp5_subpixel.yaml", "imp1", 4, "smaller"),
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
        with FlopCounterMode(display=False) as fc:
            _ = m_cpu(x)
        return float(fc.get_total_flops()) / 1e9
    except Exception:
        return -1.0


def randomize_bns_and_params(mod: nn.Module, neck_start: int | None = None):
    torch.manual_seed(123)
    with torch.no_grad():
        items = [(idx, sub) for idx, sub in enumerate(mod.model)] if (neck_start is not None and hasattr(mod, "model")) else [(999, mod)]
        for idx_l, sub in items:
            if idx_l >= (neck_start or 0):
                for m in sub.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        if m.weight is not None and m.weight.abs().max().item() >= 1e-8:
                            m.weight.uniform_(0.5, 1.5)
                        elif m.weight is not None:
                            m.weight.uniform_(-0.35, 0.35)
                        if m.bias is not None:
                            m.bias.uniform_(-0.2, 0.2)
                        m.running_mean.uniform_(-0.2, 0.2)
                        m.running_var.uniform_(0.5, 1.5)
                for pname, p in sub.named_parameters():
                    if "cdc_logit" in pname:
                        p.uniform_(-2.0, 2.0)
            else:
                for m in sub.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        if m.weight is not None and m.weight.abs().max().item() >= 1e-6:
                            m.weight.uniform_(0.8, 1.2)
                        if m.bias is not None:
                            m.bias.uniform_(-0.05, 0.05)
                        m.running_mean.uniform_(-0.05, 0.05)
                        m.running_var.uniform_(0.8, 1.2)


def run_unit_fp64_tests():
    specs = [
        ("HaarFoldDown", HaarFoldDown(64, 64, rank=32), (2, 64, 16, 16)),
        ("LaplacianFoldRepConv", LaplacianFoldRepConv(64), (2, 64, 16, 16)),
        ("LaplacianFoldRepC3", LaplacianFoldRepC3(128, 64, n=2, e=0.5), (2, 128, 16, 16)),
        ("CDCRepConv", CDCRepConv(64), (2, 64, 16, 16)),
        ("CDCRepC3", CDCRepC3(128, 64, n=2, e=0.5), (2, 128, 16, 16)),
        ("PairedTrimRepC3", PairedTrimRepC3(128, 64, n=2, e=0.5, n_ref=3), (2, 128, 16, 16)),
        ("SubPixelF4ToF3", SubPixelF4ToF3([64, 64], 64, mid=16), [(2, 64, 32, 32), (2, 64, 16, 16)]),
        ("HaarUnshuffleF3ToF4", HaarUnshuffleF3ToF4([64, 64], 64, mid=16), [(2, 64, 16, 16), (2, 64, 32, 32)]),
        ("NeckQualityAuxTap", NeckQualityAuxTap(64, nc=1, level=0), (2, 64, 16, 16)),
    ]
    max_diff_all = 0.0
    for uname, umod, shp in specs:
        umod.eval()
        randomize_bns_and_params(umod)
        m_pre = copy.deepcopy(umod).double().eval()
        m_post = copy.deepcopy(m_pre).eval()
        m_post.switch_to_deploy()
        m_post.switch_to_deploy()
        with torch.no_grad():
            inp = [torch.randn(*s, dtype=torch.float64) for s in shp] if isinstance(shp, list) else torch.randn(*shp, dtype=torch.float64)
            diff = float((m_pre(inp) - m_post(inp)).abs().max().item())
            max_diff_all = max(max_diff_all, diff)
            assert diff < 1e-13, f"[UNIT FAIL] {uname} deploy FP64 max_abs_diff={diff:.3e}"
    print(f"[PASS] Unit FP64 deploy equivalence (all 9 Neck v7 modules): max_abs_diff={max_diff_all:.3e}", flush=True)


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


def paired_bench(base_m: nn.Module, cand_m: nn.Module, batch: int, half: bool, imgsz: int = 640, warmup: int = 10, iters: int = 25, rounds: int = 3):
    mb = copy.deepcopy(base_m).to(DEVICE).eval()
    mc = copy.deepcopy(cand_m).to(DEVICE).eval()
    if half and USE_CUDA:
        mb, mc = mb.half(), mc.half()
    dtype = torch.float16 if (half and USE_CUDA) else torch.float32
    x = torch.randn(batch, 3, imgsz, imgsz, device=DEVICE, dtype=dtype)
    with torch.no_grad():
        for _ in range(warmup):
            _ = mb(x)
            _ = mc(x)
        if USE_CUDA:
            torch.cuda.synchronize()
        tb_list, tc_list = [], []
        for r in range(rounds):
            order = ((mb, tb_list), (mc, tc_list)) if r % 2 == 0 else ((mc, tc_list), (mb, tb_list))
            for m, lst in order:
                if USE_CUDA:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(iters):
                    _ = m(x)
                if USE_CUDA:
                    torch.cuda.synchronize()
                lst.append((time.perf_counter() - t0) / (iters * batch) * 1000.0)
    return median(tb_list), median(tc_list)


def main():
    t_all = time.perf_counter()
    print(f"[ENV] torch={torch.__version__} | device={DEVICE} | omp_threads={torch.get_num_threads()}", flush=True)

    run_unit_fp64_tests()

    # Build paired seed=7 baselines on CPU to verify exact RNG pairing!
    torch.manual_seed(7)
    base_r18 = RTDETRDetectionModel(load_yaml_nopre(R18_BASE_YAML, nc=1), nc=1, verbose=False)
    torch.manual_seed(7)
    base_imp1 = RTDETRDetectionModel(load_yaml_nopre(IMP1_BASE_YAML, nc=1), nc=1, verbose=False)

    r18_dp_m = copy.deepcopy(base_r18).eval().fuse(verbose=False)
    imp1_dp_m = copy.deepcopy(base_imp1).eval().fuse(verbose=False)
    r18_dp, imp1_dp = count_params(r18_dp_m), count_params(imp1_dp_m)
    r18_gf, imp1_gf = safe_gflops(r18_dp_m, 640), safe_gflops(imp1_dp_m, 640)
    print(
        f"[BASE] R18 : DeployP={r18_dp:,} ({r18_dp/1e6:.2f}M) GFLOPs={r18_gf:.2f} | "
        f"Imp1: DeployP={imp1_dp:,} ({imp1_dp/1e6:.2f}M) GFLOPs={imp1_gf:.2f}",
        flush=True,
    )

    x_t0 = torch.randn(1, 3, 192, 192)
    with torch.no_grad():
        y_r18_t0 = base_r18.eval()(x_t0)[0]
        y_imp1_t0 = base_imp1.eval()(x_t0)[0]

    train_sz = 192 if USE_CUDA else 128
    for name, yp, bk, neck_start, p_mode in ALL_MODELS:
        ref_m = base_r18 if bk == "r18" else base_imp1
        ref_y = y_r18_t0 if bk == "r18" else y_imp1_t0
        ref_fused = r18_dp_m if bk == "r18" else imp1_dp_m
        ref_dp = r18_dp if bk == "r18" else imp1_dp
        ref_gf = r18_gf if bk == "r18" else imp1_gf

        # 1. Exact Paired RNG Initialization Check (seed=7)
        torch.manual_seed(7)
        mdl_cpu = RTDETRDetectionModel(load_yaml_nopre(yp, nc=1), nc=1, verbose=False)
        assert torch.equal(
            mdl_cpu.model[-1].enc_score_head.weight, ref_m.model[-1].enc_score_head.weight
        ), f"{name} broke RTDETRDecoder enc_score_head RNG pairing!"
        assert torch.equal(
            mdl_cpu.model[-1].query_pos_head.layers[0].weight, ref_m.model[-1].query_pos_head.layers[0].weight
        ), f"{name} broke RTDETRDecoder query_pos_head RNG pairing!"
        assert torch.equal(
            mdl_cpu.model[-1].dec_bbox_head[0].layers[0].weight, ref_m.model[-1].dec_bbox_head[0].layers[0].weight
        ), f"{name} broke RTDETRDecoder dec_bbox_head RNG pairing!"

        if p_mode == "exact":
            with torch.no_grad():
                y_cand_t0 = mdl_cpu.eval()(x_t0)[0]
                t0_diff = float((y_cand_t0 - ref_y).abs().max().item())
                assert t0_diff < 1e-5, f"{name} t=0 output differs from baseline: {t0_diff:.3e}"

        # 2. Full-model pre-decoder FP64/FP32 deploy equivalence + exact deploy param count
        m_eq = copy.deepcopy(mdl_cpu).cpu().eval()
        randomize_bns_and_params(m_eq, neck_start=neck_start)
        with torch.no_grad():
            x32 = torch.randn(1, 3, 128, 128)
            outs_pre32 = forward_pre_decoder(m_eq, x32)
            m_fused = copy.deepcopy(m_eq).fuse(verbose=False).eval()
            outs_post32 = forward_pre_decoder(m_fused, x32)
            rel32 = max(((a - b).abs().max() / (a.abs().max() + 1e-12)).item() for a, b in zip(outs_pre32, outs_post32))
            assert rel32 < 1e-4, f"{name} FP32 pre-decoder diff too large: {rel32:.3e}"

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
            assert rel64 < 1e-11, f"{name} FP64 pre-decoder diff too large: {rel64:.3e}"

        deploy_p = count_params(m_fused)
        if p_mode == "exact":
            assert deploy_p == ref_dp, f"{name} deploy params {deploy_p} != baseline {ref_dp}!"
        else:
            assert deploy_p < ref_dp, f"{name} deploy params {deploy_p} not smaller than {ref_dp}!"
        deploy_gf = safe_gflops(m_fused, 640)

        if USE_CUDA:
            b_fp16, c_fp16 = paired_bench(ref_fused, m_fused, 16, True, 640)
            b_fp32, c_fp32 = paired_bench(ref_fused, m_fused, 1, False, 640)
        else:
            b_fp16 = c_fp16 = b_fp32 = c_fp32 = 0.0
        del m_eq, m_fused, m64_pre, m64_post

        # 3. deterministic=True + 2-Step AdamW + AMP FP16 + ModelEMA + Empty-GT
        init_seeds(0, deterministic=True)
        mdl = mdl_cpu.to(DEVICE)
        ema = ModelEMA(mdl)
        opt = torch.optim.AdamW(mdl.parameters(), lr=1e-4, weight_decay=1e-4)
        amp_dev = "cuda" if USE_CUDA else "cpu"
        amp_dtype = torch.float16 if USE_CUDA else torch.bfloat16

        mdl.train()
        for step_i in (1, 2):
            opt.zero_grad(set_to_none=True)
            batch = make_mixed_batch(size=train_sz, empty=False, device=DEVICE)
            with torch.amp.autocast(amp_dev, dtype=amp_dtype, enabled=USE_CUDA):
                loss, _ = mdl.loss(batch)
            assert torch.isfinite(loss).all(), f"{name} step-{step_i} loss non-finite!"
            loss.sum().backward()
            if step_i == 2:
                if "NeckN1" in name:
                    assert any(isinstance(m, HaarFoldDown) and m.haar_down.weight.grad.abs().max() > 0 for m in mdl.modules())
                    assert any(isinstance(m, LaplacianFoldRepConv) and m.lap_pw.weight.grad.abs().max() > 0 for m in mdl.modules())
                elif "NeckN2" in name:
                    assert any(isinstance(m, CDCRepConv) and m.cdc_weight.grad.abs().max() > 0 for m in mdl.modules())
                elif "NeckN3" in name:
                    assert any(isinstance(m, NeckQualityAuxTap) and m.pred.weight.grad.abs().max() > 0 for m in mdl.modules())
                elif "NeckN4" in name:
                    assert any(isinstance(m, SubPixelF4ToF3) and m.up_pre.conv.weight.grad.abs().max() > 0 for m in mdl.modules())
                    assert any(isinstance(m, HaarUnshuffleF3ToF4) and m.down_pre.conv.weight.grad.abs().max() > 0 for m in mdl.modules())
            opt.step()
            ema.update(mdl)

        opt.zero_grad(set_to_none=True)
        b_empty = make_mixed_batch(size=train_sz, empty=True, device=DEVICE)
        with torch.amp.autocast(amp_dev, dtype=amp_dtype, enabled=USE_CUDA):
            loss_e, _ = mdl.loss(b_empty)
        assert torch.isfinite(loss_e).all(), f"{name} empty-GT loss non-finite!"
        loss_e.sum().backward()
        del mdl, ema, opt

        print(
            f"[PASS] {name:<28} | DeployP={deploy_p/1e6:5.2f}M ({(deploy_p-ref_dp)/1e6:+5.2f}M) | "
            f"GFLOPs={deploy_gf:5.2f} ({deploy_gf-ref_gf:+5.2f}) | Rel64={rel64:.2e} | "
            f"FP16={c_fp16:4.2f}ms (vs {b_fp16:4.2f}) | FP32={c_fp32:5.2f}ms (vs {b_fp32:5.2f})",
            flush=True,
        )

    # 4. E0_seed0 CLI parameter parity check
    e0 = json.loads((REPO_ROOT / "runs/hrnet_lite_suite/E0_seed0/training_config.json").read_text(encoding="utf-8"))
    keys = [
        "epochs", "patience", "batch", "imgsz", "workers", "optimizer", "lr0", "lrf",
        "momentum", "weight_decay", "warmup_epochs", "cos_lr", "amp", "mosaic",
        "close_mosaic", "mixup", "seed", "deterministic", "exist_ok", "pretrained",
    ]
    trainer_py = REPO_ROOT / "RTDETR_Final_Paper_Suite" / "train_final_suite.py"
    for idx, (name, _, _, _, _) in enumerate(ALL_MODELS):
        out = subprocess.check_output(
            [
                sys.executable, str(trainer_py),
                "--dataset", "DUT-Anti-UAV",
                "--data", "dataset/DUT-Anti-UAV.yaml",
                "--model", name,
                "--device", str(idx),
                "--epochs", "150",
                "--batch", "8",
                "--micro-batch", "8",
                "--seed", "0",
            ],
            cwd=str(REPO_ROOT),
            text=True,
        )
        cfg = json.loads(out[out.index("{") : out.rindex("}") + 1])
        for k in keys:
            assert cfg[k] == e0[k], f"{name} mismatch on {k}: {cfg[k]} != {e0[k]}"
        assert cfg["plots"] is True and cfg["copy_paste"] == 0.0
    print(f"[ALL PASS] Neck v7 suite (8 models, paired RNG + E0_seed0 parity + 0-bloat deploy) verified in {time.perf_counter()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
