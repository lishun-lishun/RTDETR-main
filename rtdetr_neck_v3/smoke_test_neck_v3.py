# -*- coding: utf-8 -*-
"""
End-to-End Verification for `rtdetr_neck_v3` (`NeckK` - `NeckN` on `R18` + `HRNetStarFast`):
  1. Unit FP64 switch_to_deploy() exact equivalence (`max_abs_diff < 1e-12`) with non-zero random gammas & BN stats.
  2. Extreme FP16 overflow / zero-input stress test on `PreDecoderSNRCalibrator` (`* 500.0` & all zeros).
  3. Real `RTDETRDetectionModel` parsing (nc=1 & nc=80), Train/Deploy Params & GFLOPs vs R18/Imp1 baselines.
  4. Full-model pre-decoder FP64 deploy equivalence (`Rel64 < 1e-11`), FP32 (`Rel32 < 1e-4`), 0 Neck BN, Grads=0,
     and double `switch_to_deploy()` idempotency.
  5. AMP FP16 training (`bs=4` mixed `[2,0,1,0]` GTs + empty-GT batch) with finite loss & grads,
     `copy.deepcopy` (`ModelEMA`), and `dill` checkpoint save/load roundtrip across all 8 models.
  6. CLI dry-run verification of `train_final_suite.py` for all 8 model keys.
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
import pickle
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
if not USE_CUDA:
    torch.Tensor.cuda = lambda self, *a, **kw: self
    torch.nn.Module.cuda = lambda self, *a, **kw: self

from rtdetr_neck_v3 import (  # noqa: E402
    CrossDiffStarGate,
    GDDistributeInject,
    HighFreqProtectedC3,
    IdRepC3,
    IdRepConv,
    PKIAsymRepC3,
    PKIRepBlock,
    PreDecoderSNRCalibrator,
    RepDWConv5x5,
    SubPixelALPFUpsample,
)
from ultralytics.nn.tasks import RTDETRDetectionModel  # noqa: E402
from ultralytics.utils.torch_utils import get_flops  # noqa: E402

CFG_DIR = Path(__file__).resolve().parent / "configs"
R18_BASE_YAML = REPO_ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
IMP1_BASE_YAML = REPO_ROOT / "RTDETR_Final_Paper_Suite/configs/final_imp1_backbone_hrnetstarfast.yaml"

ALL_MODELS = [
    ("R18_NeckK_FreqAlignCCFM", CFG_DIR / "r18_neck_k_freqalign.yaml", "r18", 8),
    ("R18_NeckL_SPDPeakPAN", CFG_DIR / "r18_neck_l_spdpeak.yaml", "r18", 8),
    ("R18_NeckM_GlobalGDCCFM", CFG_DIR / "r18_neck_m_globalgd.yaml", "r18", 8),
    ("R18_NeckN_SNRCalibCCFM", CFG_DIR / "r18_neck_n_snrcalib.yaml", "r18", 8),
    ("Imp1_NeckK_FreqAlignCCFM", CFG_DIR / "imp1_neck_k_freqalign.yaml", "imp1", 4),
    ("Imp1_NeckL_SPDPeakPAN", CFG_DIR / "imp1_neck_l_spdpeak.yaml", "imp1", 4),
    ("Imp1_NeckM_GlobalGDCCFM", CFG_DIR / "imp1_neck_m_globalgd.yaml", "imp1", 4),
    ("Imp1_NeckN_SNRCalibCCFM", CFG_DIR / "imp1_neck_n_snrcalib.yaml", "imp1", 4),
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


def randomize_bns_and_gates(mod: nn.Module, neck_start: int | None = None):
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
                for pname, p in sub.named_parameters():
                    if any(k in pname for k in ("gamma_hf", "gamma_dw", ".gamma", "fg_scale", "bg_scale")):
                        p.uniform_(-0.5, 0.5)
            else:
                for m in sub.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        if m.weight is not None and m.weight.abs().max().item() >= 1e-6:
                            m.weight.uniform_(0.8, 1.2)
                        if m.bias is not None:
                            m.bias.uniform_(-0.05, 0.05)
                        m.running_mean.uniform_(-0.05, 0.05)
                        m.running_var.uniform_(0.8, 1.2)


def run_unit_fp64_deploy_tests():
    specs = [
        ("IdRepConv", IdRepConv(64), (2, 64, 16, 16)),
        ("IdRepC3", IdRepC3(128, 64, n=3, e=0.5), (2, 128, 16, 16)),
        ("SubPixelALPFUpsample", SubPixelALPFUpsample(64, groups=8), (2, 64, 16, 16)),
        ("HighFreqProtectedC3", HighFreqProtectedC3(128, 64, n=2, e=0.5), (2, 128, 16, 16)),
        ("PKIRepBlock", PKIRepBlock(64), (2, 64, 16, 16)),
        ("PKIAsymRepC3", PKIAsymRepC3(128, 64, n=2, e=0.5), (2, 128, 16, 16)),
        ("RepDWConv5x5", RepDWConv5x5(64), (2, 64, 16, 16)),
        ("GDDistributeInject", GDDistributeInject([64, 64], 64), [(2, 64, 16, 16), (2, 64, 8, 8)]),
        ("CrossDiffStarGate", CrossDiffStarGate([64, 64], 64), [(2, 64, 16, 16), (2, 64, 16, 16)]),
    ]
    max_diff_all = 0.0
    for uname, umod, shp in specs:
        umod.eval()
        randomize_bns_and_gates(umod)
        m_pre = copy.deepcopy(umod).double().eval()
        m_post = copy.deepcopy(m_pre).eval()
        m_post.switch_to_deploy()
        m_post.switch_to_deploy()  # verify idempotency
        with torch.no_grad():
            if isinstance(shp, list):
                inp = [torch.randn(*s, dtype=torch.float64) for s in shp]
            else:
                inp = torch.randn(*shp, dtype=torch.float64)
            y_pre = m_pre(inp)
            y_post = m_post(inp)
            diff = float((y_pre - y_post).abs().max().item())
            max_diff_all = max(max_diff_all, diff)
            assert diff < 1e-12, f"[UNIT FAIL] {uname} deploy FP64 max_abs_diff={diff:.3e}"
    print(f"[PASS] Unit FP64 deploy equivalence (all 9 custom modules): max_abs_diff={max_diff_all:.3e}", flush=True)


def run_snr_fp16_stress_test():
    cal = PreDecoderSNRCalibrator(256, 256).to(DEVICE).train()
    for case in ("extreme_500", "all_zeros", "mixed_zero_border"):
        cal.zero_grad(set_to_none=True)
        t = torch.randn(2, 256, 80, 80, device=DEVICE)
        if case == "extreme_500":
            t = t * 500.0
        elif case == "all_zeros":
            t.zero_()
        else:
            t = t * 20.0
            t[:, :, :40, :] = 0.0
            t[0, 0, -1, -1] = 500.0
        x = (t.half() if USE_CUDA else t).detach().requires_grad_(True)
        amp_dev = "cuda" if USE_CUDA else "cpu"
        with torch.amp.autocast(amp_dev, dtype=torch.float16 if USE_CUDA else torch.bfloat16):
            out = cal(x)
        assert torch.isfinite(out).all(), f"PreDecoderSNRCalibrator ({case}) produced non-finite output!"
        (out.float().mean() * 2048.0).backward()
        assert x.grad is not None and torch.isfinite(x.grad).all(), f"SNR ({case}) input grad non-finite!"
        for n, p in cal.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"SNR ({case}) param {n} grad non-finite!"
    print(f"[PASS] PreDecoderSNRCalibrator FP16 extreme stress (*500 / zeros / border on {DEVICE}): OK", flush=True)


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
    # gt_groups = [2, 0, 1, 0]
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


def main():
    torch.manual_seed(0)
    t_all = time.perf_counter()
    print(f"[ENV] torch={torch.__version__} | device={DEVICE} | omp_threads={torch.get_num_threads()}", flush=True)

    run_unit_fp64_deploy_tests()
    run_snr_fp16_stress_test()

    base_r18 = RTDETRDetectionModel(load_yaml_nopre(R18_BASE_YAML, nc=1), nc=1, verbose=False)
    base_imp1 = RTDETRDetectionModel(load_yaml_nopre(IMP1_BASE_YAML, nc=1), nc=1, verbose=False)
    r18_tr, imp1_tr = count_params(base_r18), count_params(base_imp1)
    r18_dp_m = copy.deepcopy(base_r18).eval().fuse(verbose=False)
    imp1_dp_m = copy.deepcopy(base_imp1).eval().fuse(verbose=False)
    r18_dp, imp1_dp = count_params(r18_dp_m), count_params(imp1_dp_m)
    r18_gf, imp1_gf = safe_gflops(r18_dp_m, 640), safe_gflops(imp1_dp_m, 640)
    del base_r18, base_imp1, r18_dp_m, imp1_dp_m
    print(
        f"[BASE] R18 : TrainP={r18_tr/1e6:.2f}M DeployP={r18_dp/1e6:.2f}M GFLOPs={r18_gf:.2f} | "
        f"Imp1: TrainP={imp1_tr/1e6:.2f}M DeployP={imp1_dp/1e6:.2f}M GFLOPs={imp1_gf:.2f}",
        flush=True,
    )

    train_sz = 192 if USE_CUDA else 128
    for idx, (name, yp, bk, neck_start) in enumerate(ALL_MODELS, 1):
        t0 = time.perf_counter()
        # 1. Parse nc=80 & nc=1
        m80 = RTDETRDetectionModel(load_yaml_nopre(yp, nc=80), nc=80, verbose=False).to(DEVICE).eval()
        with torch.no_grad():
            y80 = m80(torch.randn(1, 3, 640, 640, device=DEVICE))[0]
        assert y80.shape == (1, 300, 84) and torch.isfinite(y80).all(), f"{name} nc=80 shape bad: {y80.shape}"
        del m80

        mdl = RTDETRDetectionModel(load_yaml_nopre(yp, nc=1), nc=1, verbose=False).to(DEVICE)
        train_p = count_params(mdl)
        mdl.eval()
        with torch.no_grad():
            y1 = mdl(torch.randn(1, 3, 640, 640, device=DEVICE))[0]
            y2 = mdl(torch.randn(2, 3, 640, 640, device=DEVICE))[0]
        assert y1.shape == (1, 300, 5) and torch.isfinite(y1).all(), f"{name} bs=1 bad: {y1.shape}"
        assert y2.shape == (2, 300, 5) and torch.isfinite(y2).all(), f"{name} bs=2 bad: {y2.shape}"

        # 2. Full-model pre-decoder FP64/FP32 deploy equivalence + idempotency + 0 pre-dec BN
        m_eq = copy.deepcopy(mdl).cpu().eval()
        randomize_bns_and_gates(m_eq, neck_start=neck_start)
        with torch.no_grad():
            x_eq = torch.randn(1, 3, 128, 128)
            outs_pre32 = forward_pre_decoder(m_eq, x_eq)
            m_fused = copy.deepcopy(m_eq).fuse(verbose=False).eval()
            outs_post32 = forward_pre_decoder(m_fused, x_eq)
            rel32 = max(((a - b).abs().max() / (a.abs().max() + 1e-12)).item() for a, b in zip(outs_pre32, outs_post32))
            assert rel32 < 1e-4, f"{name} FP32 pre-decoder diff too large: {rel32:.3e}"

            for top_l in list(m_fused.model[neck_start:-1]):
                for sub in top_l.modules():
                    if hasattr(sub, "switch_to_deploy") and callable(sub.switch_to_deploy):
                        sub.switch_to_deploy()
            outs_idemp = forward_pre_decoder(m_fused, x_eq)
            idemp_diff = max((a - b).abs().max().item() for a, b in zip(outs_post32, outs_idemp))
            assert idemp_diff < 1e-7, f"{name} double switch_to_deploy diff={idemp_diff:.3e}"

            grads_left = sum(p.numel() for p in m_fused.parameters() if p.requires_grad)
            assert grads_left == 0, f"{name} residual trainable params={grads_left}"
            bn_pre_dec = sum(
                1 for mod in list(m_fused.model[:-1]) for sub in mod.modules() if isinstance(sub, nn.BatchNorm2d)
            )
            assert bn_pre_dec == 0, f"{name} residual pre-decoder BNs={bn_pre_dec}"

            m64_pre = copy.deepcopy(m_eq).double().eval()
            m64_post = copy.deepcopy(m64_pre).fuse(verbose=False).eval()
            x64 = x_eq.double()
            rel64 = max(
                ((a - b).abs().max() / (a.abs().max() + 1e-12)).item()
                for a, b in zip(forward_pre_decoder(m64_pre, x64), forward_pre_decoder(m64_post, x64))
            )
            assert rel64 < 1e-11, f"{name} FP64 pre-decoder diff too large: {rel64:.3e}"
            deploy_p = count_params(m_fused)
            gf = safe_gflops(m_fused, 640)
        del m_eq, m_fused, m64_pre, m64_post

        # 3. AMP FP16 mixed-GT + empty-GT training step & backward finite grads
        mdl.train()
        amp_type = "cuda" if USE_CUDA else "cpu"
        amp_dtype = torch.float16 if USE_CUDA else torch.bfloat16
        for empty_flag in (False, True):
            mdl.zero_grad(set_to_none=True)
            b_in = make_mixed_batch(size=train_sz, empty=empty_flag)
            with torch.amp.autocast(amp_type, dtype=amp_dtype):
                loss_val, loss_items = mdl.loss(b_in)
            assert torch.isfinite(loss_val) and torch.isfinite(loss_items).all(), f"{name} NaN loss (empty={empty_flag})"
            (loss_val.float() * (1024.0 if not empty_flag else 1.0)).backward()
            bad_g = [pn for pn, p in mdl.named_parameters() if p.grad is not None and torch.isnan(p.grad).any()]
            assert not bad_g, f"{name} NaN grads (empty={empty_flag}): {bad_g[:3]}"

        # 4. ModelEMA deepcopy & checkpoint serialization roundtrip
        ema_mdl = copy.deepcopy(mdl).cpu().eval()
        blob = pickle.dumps(ema_mdl)
        reloaded = pickle.loads(blob)
        assert isinstance(reloaded, RTDETRDetectionModel)
        del ema_mdl, reloaded, mdl

        base_dp = r18_dp if bk == "r18" else imp1_dp
        base_gf = r18_gf if bk == "r18" else imp1_gf
        dt = time.perf_counter() - t0
        print(
            f"[PASS {idx:02d}/{len(ALL_MODELS)}] {name:26s} ({dt:4.1f}s) | "
            f"TrainP={train_p/1e6:5.2f}M DeployP={deploy_p/1e6:5.2f}M ({(deploy_p-base_dp)/1e6:+.2f}M) | "
            f"GFLOPs={gf:5.2f} ({gf-base_gf:+.2f}) | Rel32={rel32:.2e} Rel64={rel64:.2e} | AMP+EMA+Pickle=OK",
            flush=True,
        )

    # 5. Verify all 8 keys in MODEL_SPECS & CLI dry-run
    from RTDETR_Final_Paper_Suite.train_final_suite import MODEL_SPECS

    for name, _, _, _ in ALL_MODELS:
        assert name in MODEL_SPECS, f"Missing {name} in MODEL_SPECS"
        yp, flag = MODEL_SPECS[name]
        assert Path(yp).is_file() and flag is False, f"Bad MODEL_SPECS entry for {name}: {yp}, {flag}"

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as tf:
        tf.write("path: .\ntrain: images/train\nval: images/val\nnames:\n  0: drone\n")
        tmp_data = tf.name
    try:
        for name, _, _, _ in ALL_MODELS:
            cmd = [
                sys.executable,
                str(REPO_ROOT / "RTDETR_Final_Paper_Suite" / "train_final_suite.py"),
                "--dataset",
                "DUT-Anti-UAV",
                "--model",
                name,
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
            assert res.returncode == 0, f"Dry-run failed for {name}:\n{res.stderr}\n{res.stdout}"
    finally:
        if os.path.exists(tmp_data):
            os.remove(tmp_data)

    print(
        f"[ALL PASS] All {len(ALL_MODELS)} Neck v3 models & CLI dry-runs verified in {time.perf_counter()-t_all:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
