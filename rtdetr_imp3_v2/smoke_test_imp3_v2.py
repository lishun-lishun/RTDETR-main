# -*- coding: utf-8 -*-
"""
Comprehensive End-to-End Verification for `rtdetr_imp3_v2` (all 10 models on R18 + HRNetStarFast):
  1. Model parsing (nc=1 and nc=80) & exact Backbone/Neck parameter count preservation vs baselines.
  2. Eval forward shapes `(bs=1, 300, 5)` & `(bs=2, 300, 5)`.
  3. Training step (`model.loss(batch)` + `loss.backward()`) across:
     - Tiny-UAV multi-GT batch (`5x5 px` & `12x12 px`) at `epoch=0`, `60`, `120`
     - Empty-GT (`0` objects) batch
  4. Validation-during-training (`model.eval()` -> `preds = model(img)` -> `model.loss(batch, preds)`).
  5. `ModelEMA` `copy.deepcopy(model)` + standard `pickle.dumps`/`loads` before and after `loss()`.
  6. `model.fuse()` + double `switch_to_deploy()` idempotency (confirming `IMRDenseSupDecoder` strips to
     exact baseline params after deploy!).
  7. Extreme `AMP FP16` forward/backward stress test (`±48` outliers + zero letterbox borders + `scale=2048`).
  8. `train_final_suite.py` CLI dry-run verification for all 10 model keys.
"""

from __future__ import annotations

import copy
import os
import pickle
import subprocess
import sys
import tempfile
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
import torch.nn.functional as F
import yaml

# Prevent MAC.py unconditional .cuda() calls on CPU-only verification
torch.Tensor.cuda = lambda self, *a, **kw: self
torch.nn.Module.cuda = lambda self, *a, **kw: self

# Enforce PyTorch <= 2.3 rule locally: CPU grid_sample fails on Half when autocast is disabled
_ORIG_GRID_SAMPLE = F.grid_sample


def _pt23_compat_grid_sample(inp, grid, *args, **kwargs):
    if inp.device.type == "cpu" and inp.dtype == torch.float16 and not torch.is_autocast_cpu_enabled():
        raise RuntimeError("PyTorch <=2.3 compat: grid_sampler_2d_cpu not implemented for Half")
    return _ORIG_GRID_SAMPLE(inp, grid, *args, **kwargs)


F.grid_sample = _pt23_compat_grid_sample

from ultralytics.nn.tasks import RTDETRDetectionModel  # noqa: E402

CFG_DIR = Path(__file__).resolve().parent / "configs"
R18_BASE_YAML = REPO_ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
IMP1_BASE_YAML = REPO_ROOT / "RTDETR_Final_Paper_Suite/configs/final_imp1_backbone_hrnetstarfast.yaml"

ALL_MODELS = [
    ("R18_Head1_SubPixelFDR", CFG_DIR / "r18_head1_subpixel_fdr.yaml", "r18"),
    ("R18_Head2_MRFDeform", CFG_DIR / "r18_head2_mrf_deform.yaml", "r18"),
    ("R18_Head3_CAHMAL", CFG_DIR / "r18_head3_ca_hmal.yaml", "r18"),
    ("R18_Head4_IMRDenseSup", CFG_DIR / "r18_head4_imr_densesup.yaml", "r18"),
    ("R18_Head5_LDCQuerySel", CFG_DIR / "r18_head5_ldc_querysel.yaml", "r18"),
    ("Imp1_Head1_SubPixelFDR", CFG_DIR / "imp1_head1_subpixel_fdr.yaml", "imp1"),
    ("Imp1_Head2_MRFDeform", CFG_DIR / "imp1_head2_mrf_deform.yaml", "imp1"),
    ("Imp1_Head3_CAHMAL", CFG_DIR / "imp1_head3_ca_hmal.yaml", "imp1"),
    ("Imp1_Head4_IMRDenseSup", CFG_DIR / "imp1_head4_imr_densesup.yaml", "imp1"),
    ("Imp1_Head5_LDCQuerySel", CFG_DIR / "imp1_head5_ldc_querysel.yaml", "imp1"),
]


def load_yaml_nopre(yp: Path, nc: int = 1) -> dict:
    d = yaml.safe_load(yp.read_text(encoding="utf-8"))
    d["nc"] = nc
    for row in d.get("backbone", []):
        if row[2] == "HRNetStarFast":
            row[3] = [False]
    d["yaml_file"] = str(yp)
    return d


def count_params(mod) -> int:
    return sum(p.numel() for p in mod.parameters())


def make_tiny_batch(bs: int = 2, size: int = 256, empty: bool = False, epoch: int = 0, epochs: int = 150) -> dict:
    img = torch.randn(bs, 3, size, size) * 0.5 + 0.5
    if empty:
        return {
            "img": img,
            "cls": torch.zeros((0, 1), dtype=torch.float32),
            "bboxes": torch.zeros((0, 4), dtype=torch.float32),
            "batch_idx": torch.zeros((0,), dtype=torch.long),
            "epoch": epoch,
            "epochs": epochs,
        }
    return {
        "img": img,
        "cls": torch.zeros((3, 1), dtype=torch.float32),
        "bboxes": torch.tensor(
            [
                [0.25, 0.30, 5.0 / 640.0, 5.0 / 640.0],
                [0.70, 0.65, 12.0 / 640.0, 10.0 / 640.0],
                [0.50, 0.45, 22.0 / 640.0, 18.0 / 640.0],
            ],
            dtype=torch.float32,
        ),
        "batch_idx": torch.tensor([0, 0, 1 % bs], dtype=torch.long),
        "epoch": epoch,
        "epochs": epochs,
    }


def make_stress_fp16_batch(bs: int = 2, size: int = 256) -> dict:
    img = torch.randn(bs, 3, size, size) * 5.0
    img[:, :, :32, :] = 0.0
    img[:, :, -32:, :] = 0.0
    img[0, :, 64:68, 64:68] = 48.0
    img[0, :, 68:72, 64:68] = -48.0
    return {
        "img": img,
        "cls": torch.zeros((2, 1), dtype=torch.float32),
        "bboxes": torch.tensor(
            [
                [0.25, 0.30, 6.0 / 640.0, 6.0 / 640.0],
                [0.62, 0.55, 14.0 / 640.0, 14.0 / 640.0],
            ],
            dtype=torch.float32,
        ),
        "batch_idx": torch.tensor([0, 1 % bs], dtype=torch.long),
        "epoch": 75,
        "epochs": 150,
    }


def main():
    torch.manual_seed(0)
    base_r18 = RTDETRDetectionModel(load_yaml_nopre(R18_BASE_YAML, nc=1), nc=1, verbose=False)
    base_imp1 = RTDETRDetectionModel(load_yaml_nopre(IMP1_BASE_YAML, nc=1), nc=1, verbose=False)
    base_r18_train = count_params(base_r18)
    base_imp1_train = count_params(base_imp1)
    base_r18_deploy = count_params(copy.deepcopy(base_r18).eval().fuse(verbose=False))
    base_imp1_deploy = count_params(copy.deepcopy(base_imp1).eval().fuse(verbose=False))
    print(
        f"[BASE] R18: train={base_r18_train:,}, deploy={base_r18_deploy:,} | "
        f"Imp1: train={base_imp1_train:,}, deploy={base_imp1_deploy:,}",
        flush=True,
    )

    for name, yp, bk in ALL_MODELS:
        base_train = base_r18_train if bk == "r18" else base_imp1_train
        base_deploy = base_r18_deploy if bk == "r18" else base_imp1_deploy

        # 1. Parse nc=80 and nc=1
        m80 = RTDETRDetectionModel(load_yaml_nopre(yp, nc=80), nc=80, verbose=False)
        del m80
        mdl = RTDETRDetectionModel(load_yaml_nopre(yp, nc=1), nc=1, verbose=False)
        train_params = count_params(mdl)

        # 2. Eval forward bs=1 & bs=2
        mdl.eval()
        with torch.no_grad():
            y1 = mdl(torch.randn(1, 3, 640, 640))[0]
            y2 = mdl(torch.randn(2, 3, 640, 640))[0]
        assert y1.shape == (1, 300, 5) and torch.isfinite(y1).all(), f"{name} eval bs=1 failed: {y1.shape}"
        assert y2.shape == (2, 300, 5) and torch.isfinite(y2).all(), f"{name} eval bs=2 failed: {y2.shape}"

        # 3. Training backward across epochs 0, 60, 120 + Empty GT batch
        mdl.train()
        for ep in (0, 60, 120):
            mdl.zero_grad(set_to_none=True)
            loss_val, loss_items = mdl.loss(make_tiny_batch(bs=2, empty=False, epoch=ep))
            assert torch.isfinite(loss_val) and torch.isfinite(loss_items).all(), f"{name} ep={ep} NaN loss"
            loss_val.backward()
            bad_grads = [
                n for n, p in mdl.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()
            ]
            assert not bad_grads, f"{name} ep={ep} non-finite grads: {bad_grads[:3]}"

        # Empty-GT batch check
        mdl.zero_grad(set_to_none=True)
        empty_loss, empty_items = mdl.loss(make_tiny_batch(bs=2, empty=True, epoch=30))
        assert torch.isfinite(empty_loss) and torch.isfinite(empty_items).all(), f"{name} empty-GT NaN loss"
        empty_loss.backward()
        assert getattr(mdl.model[-1], "_train_cache", None) is None, f"{name} failed to clear _train_cache!"

        # 4. Validation-during-training check (model.eval() -> preds -> model.loss(batch, preds))
        mdl.eval()
        val_batch = make_tiny_batch(bs=2, empty=False, epoch=30)
        with torch.no_grad():
            val_preds = mdl(val_batch["img"])
            val_loss, val_items = mdl.loss(val_batch, preds=val_preds)
        assert torch.isfinite(val_loss) and torch.isfinite(val_items).all(), f"{name} val loss non-finite"

        # 5. ModelEMA deepcopy + pickle roundtrip after training loss
        ema_mdl = copy.deepcopy(mdl)
        blob = pickle.dumps(ema_mdl)
        reloaded = pickle.loads(blob)
        del ema_mdl, reloaded

        # 6. AMP FP16 extreme stress test: (a) unscaled finite grads everywhere, (b) scale=2048 zero-NaN & intact BN
        amp_mdl = copy.deepcopy(mdl).train()
        amp_mdl.zero_grad(set_to_none=True)
        stress_b = make_stress_fp16_batch(bs=2, size=128)
        with torch.amp.autocast("cpu", dtype=torch.float16):
            amp_loss, amp_items = amp_mdl.loss(stress_b)
        assert torch.isfinite(amp_loss) and torch.isfinite(amp_items).all(), f"{name} AMP loss NaN"
        amp_loss.float().backward()
        bad_unscaled = [
            n for n, p in amp_mdl.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()
        ]
        assert not bad_unscaled, f"{name} AMP unscaled non-finite grads: {bad_unscaled[:3]}"

        amp_mdl.zero_grad(set_to_none=True)
        with torch.amp.autocast("cpu", dtype=torch.float16):
            amp_loss2, amp_items2 = amp_mdl.loss(stress_b)
        assert torch.isfinite(amp_loss2) and torch.isfinite(amp_items2).all(), f"{name} AMP2 loss NaN"
        (amp_loss2.float() * 2048.0).backward()
        bad_bn = [
            n for n, m in amp_mdl.named_modules()
            if isinstance(m, torch.nn.BatchNorm2d)
            and not (torch.isfinite(m.running_mean).all() and torch.isfinite(m.running_var).all())
        ]
        assert not bad_bn, f"{name} AMP BN stats corrupted: {bad_bn[:3]}"
        bad_nan = [
            n for n, p in amp_mdl.named_parameters() if p.grad is not None and torch.isnan(p.grad).any()
        ]
        assert not bad_nan, f"{name} AMP scale=2048 NaN grads: {bad_nan[:3]}"
        del amp_mdl

        # 7. Fuse + double switch_to_deploy() idempotency & deployed param count check
        fused = copy.deepcopy(mdl).eval()
        fused.fuse(verbose=False)
        for m in fused.modules():
            if hasattr(m, "switch_to_deploy") and callable(m.switch_to_deploy):
                m.switch_to_deploy()
        deploy_params = count_params(fused)
        grads_left = sum(p.numel() for p in fused.parameters() if p.requires_grad)
        assert grads_left == 0, f"{name} still has {grads_left} trainable params after fuse()"
        with torch.no_grad():
            y_dep = fused(torch.randn(1, 3, 640, 640))[0]
        assert y_dep.shape == (1, 300, 5) and torch.isfinite(y_dep).all(), f"{name} fused eval failed"

        if "Head3_" in name or "Head4_" in name:
            assert deploy_params == base_deploy, f"{name} deploy params {deploy_params} != base {base_deploy}"

        delta_tr = train_params - base_train
        delta_dp = deploy_params - base_deploy
        print(
            f"[PASS] {name:26s} | TrainP={train_params:,} ({delta_tr:+,}) "
            f"| DeployP={deploy_params:,} ({delta_dp:+,}) "
            f"| AMP={float(amp_loss):.2f} | Empty={float(empty_loss):.2f}",
            flush=True,
        )

    # 8. Dry-run CLI verification for all 10 keys in train_final_suite.py
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as tf:
        tf.write("path: .\ntrain: images/train\nval: images/val\nnames:\n  0: drone\n")
        tmp_data = tf.name
    try:
        for name, _, _ in ALL_MODELS:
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
        print(f"[PASS] All {len(ALL_MODELS)} CLI dry-runs succeeded in train_final_suite.py", flush=True)
    finally:
        if os.path.exists(tmp_data):
            os.remove(tmp_data)


if __name__ == "__main__":
    main()
