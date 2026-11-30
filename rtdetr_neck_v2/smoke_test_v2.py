# -*- coding: utf-8 -*-
"""
CPU End-to-End Verification for all 12 Neck v2 YAML configs (R18 + HRNetStarFast):
  1. Real `ultralytics.nn.tasks.RTDETRDetectionModel` parsing & 640x640 forward shape (nc=1 and nc=80)
  2. `copy.deepcopy(model)` (ModelEMA check) + `pickle.dumps`/`loads` (`save_model` std_pickle check)
  3. 1-step training loss (`RTDETRDetectionModel.loss`) + `loss.backward()` finite gradient check
  4. Strict FP64 pre-decoder deploy equivalence (`Rel64 < 1e-12`), FP32 pre-decoder (`Rel32 < 1e-5`),
     sorted end-to-end top-300 score diff (`< 1e-4`), zero Backbone/Neck BN, `Grads=0`,
     and double `switch_to_deploy()` idempotency across all Neck modules.
  5. AMP FP16 extreme stress test (units at +-500 / all-zeros + full-model autocast FP16 with
     +-48 edges & zero letterbox borders under GradScaler-like scaling) checking zero NaN anywhere.
"""

from __future__ import annotations

import copy
import os
import pickle
import sys
from pathlib import Path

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

# Safeguard against MAC.py unconditional .cuda() on import on CPU-only verification
torch.Tensor.cuda = lambda self, *a, **kw: self
torch.nn.Module.cuda = lambda self, *a, **kw: self

from rtdetr_neck_v2 import (  # noqa: E402
    HermiteStarCrossFusion,
    OrthogonalSubspaceFusion,
    RationalL2Downsample,
    SoftSNREnergyCalibrator,
)
from ultralytics.nn.tasks import RTDETRDetectionModel  # noqa: E402


CFG_DIR = Path(__file__).resolve().parent / "configs"
ALL_CONFIGS = [
    ("R18_SlimNative", CFG_DIR / "r18_slim_native.yaml", 8),
    ("R18_NeckF_SPCDAG", CFG_DIR / "r18_neck_f_spc.yaml", 8),
    ("R18_NeckG_COSIPyramid", CFG_DIR / "r18_neck_g_cosi.yaml", 8),
    ("R18_NeckH_PALPPyramid", CFG_DIR / "r18_neck_h_palp.yaml", 8),
    ("R18_NeckI_StarMatchedSNR", CFG_DIR / "r18_neck_i_smec.yaml", 8),
    ("R18_NeckJ_HFRepNeck", CFG_DIR / "r18_neck_j_hfrep.yaml", 8),
    ("Imp1_SlimNative", CFG_DIR / "imp1_slim_native.yaml", 4),
    ("Imp1_NeckF_SPCDAG", CFG_DIR / "imp1_neck_f_spc.yaml", 4),
    ("Imp1_NeckG_COSIPyramid", CFG_DIR / "imp1_neck_g_cosi.yaml", 4),
    ("Imp1_NeckH_PALPPyramid", CFG_DIR / "imp1_neck_h_palp.yaml", 4),
    ("Imp1_NeckI_StarMatchedSNR", CFG_DIR / "imp1_neck_i_smec.yaml", 4),
    ("Imp1_NeckJ_HFRepNeck", CFG_DIR / "imp1_neck_j_hfrep.yaml", 4),
]


def load_yaml_nopre(yp: Path, nc: int = 1) -> dict:
    d = yaml.safe_load(yp.read_text(encoding="utf-8"))
    d["nc"] = nc
    for row in d.get("backbone", []):
        if row[2] == "HRNetStarFast":
            row[3] = [False]
    d["yaml_file"] = str(yp)
    return d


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


def randomize_neck_bns(mdl: RTDETRDetectionModel, neck_start: int):
    torch.manual_seed(42)
    with torch.no_grad():
        for idx_l, top_l in enumerate(mdl.model):
            if idx_l >= neck_start:
                for mod in top_l.modules():
                    if isinstance(mod, nn.BatchNorm2d):
                        mod.weight.uniform_(0.5, 1.5)
                        mod.bias.uniform_(-0.2, 0.2)
                        mod.running_mean.uniform_(-0.2, 0.2)
                        mod.running_var.uniform_(0.5, 1.5)
            else:
                for mod in top_l.modules():
                    if isinstance(mod, nn.BatchNorm2d):
                        if mod.weight.abs().max().item() >= 1e-6:
                            mod.weight.uniform_(0.8, 1.2)
                        mod.bias.uniform_(-0.05, 0.05)
                        mod.running_mean.uniform_(-0.05, 0.05)
                        mod.running_var.uniform_(0.8, 1.2)


def run_unit_fp16_stress():
    """Directly verify critical nonlinear NeckI/NeckG units against FP16 overflow & zero-border NaNs."""
    unit_specs = [
        ("RationalL2Downsample", RationalL2Downsample(128, 128), (2, 128, 40, 40)),
        ("SoftSNREnergyCalibrator", SoftSNREnergyCalibrator(128, 256, 0.15), (2, 128, 40, 40)),
        ("HermiteStarCrossFusion", HermiteStarCrossFusion([128, 128], 128, True, 2), [(2, 128, 40, 40), (2, 128, 20, 20)]),
        ("OrthogonalSubspaceFusion", OrthogonalSubspaceFusion([128, 128], 128, 8, True), [(2, 128, 40, 40), (2, 128, 20, 20)]),
    ]
    for uname, umod, shp in unit_specs:
        for bn in umod.modules():
            if isinstance(bn, nn.BatchNorm2d):
                bn.eps = 1e-3
                bn.momentum = 0.03
        umod.train()
        for case in ("outliers_500", "all_zeros", "zeros_border_500"):
            umod.zero_grad()
            def _mk(s_shape):
                t = torch.randn(*s_shape) * 10.0
                if case == "outliers_500":
                    t[0, 0, 0, 0] = 500.0
                    t[0, 0, 0, 1] = -500.0
                elif case == "all_zeros":
                    t.zero_()
                else:
                    t[:, :, : s_shape[2] // 2, :] = 0.0
                    t[0, 0, -1, -1] = 500.0
                    t[0, 0, -1, -2] = -500.0
                return t.detach().requires_grad_(True)

            if isinstance(shp, list):
                leaves = [_mk(s) for s in shp]
                inp = [l.half() for l in leaves]
            else:
                leaf = _mk(shp)
                leaves = [leaf]
                inp = leaf.half()

            with torch.amp.autocast("cpu", dtype=torch.float16):
                out = umod(inp)
            assert bool(torch.isfinite(out).all()), f"[UNIT FAIL] {uname} ({case}) forward non-finite!"
            for bn in umod.modules():
                if isinstance(bn, nn.BatchNorm2d):
                    assert bool(torch.isfinite(bn.running_mean).all()) and bool(torch.isfinite(bn.running_var).all()), (
                        f"[UNIT FAIL] {uname} ({case}) BN stats corrupted!"
                    )
            loss = (out.float().mean() + out.float().reshape(-1)[0] * 0.1) * 2048.0
            loss.backward()
            for l in leaves:
                assert l.grad is not None and bool(torch.isfinite(l.grad).all()), (
                    f"[UNIT FAIL] {uname} ({case}) input grad non-finite!"
                )
            for p in umod.parameters():
                if p.grad is not None:
                    assert bool(torch.isfinite(p.grad).all()), f"[UNIT FAIL] {uname} ({case}) param grad non-finite!"
    print("[PASS] Extreme FP16 Unit Stress (+-500 outliers / all-zeros / zero-border, scale=2048): OK", flush=True)


def main():
    run_unit_fp16_stress()

    x_640 = torch.randn(1, 3, 640, 640, dtype=torch.float32)
    x_128_eq = torch.randn(1, 3, 128, 128, dtype=torch.float32)
    dummy_batch = {
        "img": torch.randn(2, 3, 128, 128, dtype=torch.float32),
        "cls": torch.tensor([[0], [0]], dtype=torch.float32),
        "bboxes": torch.tensor([[0.5, 0.5, 0.08, 0.08], [0.25, 0.35, 0.05, 0.05]], dtype=torch.float32),
        "batch_idx": torch.tensor([0, 1], dtype=torch.int64),
    }

    # Extreme AMP stress batch: high-contrast +-48 patches alongside zero letterbox borders
    amp_img = torch.randn(2, 3, 128, 128, dtype=torch.float32) * 5.0
    amp_img[:, :, :24, :] = 0.0
    amp_img[0, :, 40:44, 40:44] = 48.0
    amp_img[0, :, 44:48, 40:44] = -48.0
    amp_batch = {
        "img": amp_img,
        "cls": dummy_batch["cls"],
        "bboxes": dummy_batch["bboxes"],
        "batch_idx": dummy_batch["batch_idx"],
    }

    for name, yp, neck_start in ALL_CONFIGS:
        # 1. Build nc=1 & nc=80 and check 640x640 shapes
        m1 = RTDETRDetectionModel(cfg=load_yaml_nopre(yp, nc=1), ch=3, nc=1, verbose=False).eval()
        with torch.no_grad():
            out1 = m1(x_640)
            y1 = out1[0] if isinstance(out1, (tuple, list)) else out1
        assert y1.shape == (1, 300, 5), f"{name} nc=1 bad shape: {y1.shape}"

        m80 = RTDETRDetectionModel(cfg=load_yaml_nopre(yp, nc=80), ch=3, nc=80, verbose=False).eval()
        with torch.no_grad():
            out80 = m80(x_640)
            y80 = out80[0] if isinstance(out80, (tuple, list)) else out80
        assert y80.shape == (1, 300, 84), f"{name} nc=80 bad shape: {y80.shape}"

        # 2. EMA deepcopy + std_pickle half serialization check
        m_copy = copy.deepcopy(m1)
        payload = pickle.dumps(copy.deepcopy(m_copy).half())
        m_unpickled = pickle.loads(payload)
        assert isinstance(m_unpickled, RTDETRDetectionModel)

        # 3. 1-step training loss & backward finite gradient check
        m_tr = copy.deepcopy(m1).train()
        m_tr.args = {"box": 7.5, "cls": 0.5, "dfl": 1.5}
        loss, _ = m_tr.loss(dummy_batch)
        total_loss = loss.sum()
        assert torch.isfinite(total_loss).item(), f"{name} non-finite loss: {total_loss}"
        total_loss.backward()
        grad_params = [p for p in m_tr.parameters() if p.requires_grad and p.grad is not None]
        assert len(grad_params) > 0, f"{name} produced no gradients"
        assert all(torch.isfinite(p.grad).all().item() for p in grad_params), f"{name} non-finite grad!"

        # 4. FP32/FP64 pre-decoder deploy equivalence, sorted top-k score diff, 0 BN in BB/Neck, Neck idempotency
        m_eq = copy.deepcopy(m1).float().eval()
        randomize_neck_bns(m_eq, neck_start)
        with torch.no_grad():
            outs_b32 = forward_pre_decoder(m_eq, x_128_eq)
            fb32 = m_eq(x_128_eq)
            fb32 = fb32[0] if isinstance(fb32, (tuple, list)) else fb32

            m_fused = copy.deepcopy(m_eq).fuse(verbose=False).eval()
            outs_a32 = forward_pre_decoder(m_fused, x_128_eq)
            fa32 = m_fused(x_128_eq)
            fa32 = fa32[0] if isinstance(fa32, (tuple, list)) else fa32

            rel32_neck = max(((a - b).abs().max() / (a.abs().max() + 1e-12)).item() for a, b in zip(outs_b32, outs_a32))
            assert rel32_neck < 1e-5, f"{name} FP32 neck deploy diff too large: {rel32_neck}"
            sb32 = torch.sort(fb32[..., 4:].reshape(-1), descending=True).values
            sa32 = torch.sort(fa32[..., 4:].reshape(-1), descending=True).values
            score_diff32 = (sb32 - sa32).abs().max().item()
            assert score_diff32 < 1e-4, f"{name} end-to-end score diff too large: {score_diff32}"

            # Idempotent switch_to_deploy() across all Neck modules + post-fuse deepcopy/pickle check
            for top_l in list(m_fused.model[neck_start:-1]):
                for sub in top_l.modules():
                    if hasattr(sub, "switch_to_deploy") and callable(sub.switch_to_deploy):
                        sub.switch_to_deploy()
            fa32_2 = m_fused(x_128_eq)
            fa32_2 = fa32_2[0] if isinstance(fa32_2, (tuple, list)) else fa32_2
            idemp = (fa32 - fa32_2).abs().max().item()
            assert idemp < 1e-7, f"{name} double Neck switch_to_deploy not idempotent: {idemp}"
            pickle.loads(pickle.dumps(copy.deepcopy(m_fused)))

            grads_after = sum(p.numel() for p in m_fused.parameters() if p.requires_grad)
            assert grads_after == 0, f"{name} residual requires_grad={grads_after}"
            bb_neck_bns = sum(1 for mod in list(m_fused.model[:-1]) for sub in mod.modules() if isinstance(sub, nn.BatchNorm2d))
            assert bb_neck_bns == 0, f"{name} residual Backbone/Neck BatchNorm2d={bb_neck_bns}"

            m64_pre = copy.deepcopy(m_eq).double().eval()
            m64_post = copy.deepcopy(m64_pre).fuse(verbose=False).eval()
            x64 = x_128_eq.double()
            outs_b = forward_pre_decoder(m64_pre, x64)
            outs_a = forward_pre_decoder(m64_post, x64)
            rel64 = max((a - b).abs().max().item() / (a.abs().max() + 1e-8) for a, b in zip(outs_b, outs_a))
            assert rel64 < 1e-12, f"{name} FP64 rel diff too large: {rel64}"

        # 5. Full-model AMP float16 autocast extreme stress check
        m_amp = copy.deepcopy(m1).train()
        m_amp.args = {"box": 7.5, "cls": 0.5, "dfl": 1.5}
        with torch.amp.autocast("cpu", dtype=torch.float16):
            amp_loss, _ = m_amp.loss(amp_batch)
        amp_tot = amp_loss.sum()
        assert torch.isfinite(amp_tot).item(), f"{name} AMP FP16 stress loss NaN/Inf: {amp_tot}"
        (amp_tot * 2048.0).backward()
        assert all(
            torch.isfinite(bn.running_mean).all().item() and torch.isfinite(bn.running_var).all().item()
            for bn in m_amp.modules() if isinstance(bn, nn.BatchNorm2d)
        ), f"{name} AMP stress corrupted BN running stats!"
        assert all(
            not torch.isnan(p.grad).any().item() for p in m_amp.parameters() if p.grad is not None
        ), f"{name} AMP stress produced NaN grad!"

        p_dp = sum(p.numel() for p in m_fused.parameters()) / 1e6
        print(
            f"[PASS] {name:24s} | nc1={tuple(y1.shape)} nc80={tuple(y80.shape)} "
            f"| P_dp={p_dp:5.2f}M | loss={total_loss.item():6.2f} amp={amp_tot.item():6.2f} "
            f"| Rel32={rel32_neck:.2e} ScoreDiff={score_diff32:.2e} Rel64={rel64:.2e} "
            f"| BN_preDec={bb_neck_bns} Gr={grads_after} | EMA+Pickle+AMP=OK",
            flush=True,
        )


if __name__ == "__main__":
    main()
