# -*- coding: utf-8 -*-
"""
Fast Device-Aware End-to-End Verification for `rtdetr_imp3_v2` (all 10 models on R18 + HRNetStarFast):
  - Automatically runs on GPU when CUDA is available (pass `--cpu` to force CPU verification).
  - Caps OpenMP/MKL threads to 4 to avoid multi-socket CPU thread contention on busy servers.
  - Verifies:
    1. Model parsing (nc=1 & nc=80) and Backbone/Neck param count vs baselines.
    2. 640x640 eval shapes `(bs=1, 300, 5)` & `(bs=2, 300, 5)`.
    3. Multi-epoch training backward (`epoch=0, 60, 120` + empty-GT `0` objects) with finite grads.
    4. Validation-during-training (`model.eval()` -> `preds = model(img)` -> `model.loss(batch, preds)`).
    5. `ModelEMA` `copy.deepcopy` + standard `pickle.dumps`/`loads` roundtrip.
    6. Extreme AMP stress test (`cuda float16` full-model + `fused.half()` on GPU; or fast `cpu bfloat16`
       full-model + direct Decoder `cpu float16` + PyTorch 2.3 `grid_sample` Half guard on CPU).
    7. `fuse()` + double `switch_to_deploy()` idempotency (`Head3`/`Head4` zero deploy delta).
    8. `train_final_suite.py` `MODEL_SPECS` & CLI dry-run verification.
"""

from __future__ import annotations

import os
import sys

# Cap CPU thread pools BEFORE importing torch to prevent OpenMP spinlock contention on busy multi-socket servers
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
import torch.nn.functional as F
import yaml

torch.set_num_threads(4)
USE_CUDA = torch.cuda.is_available() and ("--cpu" not in sys.argv)
DEVICE = torch.device("cuda:0" if USE_CUDA else "cpu")

if not USE_CUDA:
    # Prevent MAC.py unconditional .cuda() calls on CPU-only verification
    torch.Tensor.cuda = lambda self, *a, **kw: self
    torch.nn.Module.cuda = lambda self, *a, **kw: self

# Enforce PyTorch <= 2.3 rule locally: CPU grid_sample fails on Half when autocast is disabled
_ORIG_GRID_SAMPLE = F.grid_sample


def _pt23_compat_grid_sample(inp, grid, *args, **kwargs):
    if inp.device.type == "cpu" and inp.dtype == torch.float16:
        is_cpu_ac = (
            torch.is_autocast_enabled("cpu")
            if hasattr(torch, "is_autocast_enabled")
            else torch.is_autocast_cpu_enabled()
        )
        if not is_cpu_ac:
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


def make_tiny_batch(
    bs: int = 2, size: int = 128, empty: bool = False, epoch: int = 0, epochs: int = 150, device=DEVICE
) -> dict:
    img = (torch.randn(bs, 3, size, size, device=device) * 0.5 + 0.5).contiguous()
    if empty:
        return {
            "img": img,
            "cls": torch.zeros((0, 1), dtype=torch.float32, device=device),
            "bboxes": torch.zeros((0, 4), dtype=torch.float32, device=device),
            "batch_idx": torch.zeros((0,), dtype=torch.long, device=device),
            "epoch": epoch,
            "epochs": epochs,
        }
    return {
        "img": img,
        "cls": torch.zeros((3, 1), dtype=torch.float32, device=device),
        "bboxes": torch.tensor(
            [
                [0.25, 0.30, 5.0 / 640.0, 5.0 / 640.0],
                [0.70, 0.65, 12.0 / 640.0, 10.0 / 640.0],
                [0.50, 0.45, 22.0 / 640.0, 18.0 / 640.0],
            ],
            dtype=torch.float32,
            device=device,
        ),
        "batch_idx": torch.tensor([0, 0, 1 % bs], dtype=torch.long, device=device),
        "epoch": epoch,
        "epochs": epochs,
    }


def make_mixed_batch(size: int = 128, single_gt: bool = False, epoch: int = 40, device=DEVICE) -> dict:
    """Create a bs=4 batch mixing non-empty UAV frames and pure empty background frames."""
    img = (torch.randn(4, 3, size, size, device=device) * 0.5 + 0.5).contiguous()
    if single_gt:
        # gt_groups = [0, 1, 0, 0]: exercises single-GT squeeze safety + mixed empty images
        return {
            "img": img,
            "cls": torch.zeros((1, 1), dtype=torch.float32, device=device),
            "bboxes": torch.tensor([[0.42, 0.58, 7.0 / 640.0, 7.0 / 640.0]], dtype=torch.float32, device=device),
            "batch_idx": torch.tensor([1], dtype=torch.long, device=device),
            "epoch": epoch,
            "epochs": 150,
        }
    # gt_groups = [2, 0, 1, 0]: exercises mixed empty & non-empty images on CUDA
    return {
        "img": img,
        "cls": torch.zeros((3, 1), dtype=torch.float32, device=device),
        "bboxes": torch.tensor(
            [
                [0.22, 0.31, 6.0 / 640.0, 6.0 / 640.0],
                [0.74, 0.68, 12.0 / 640.0, 11.0 / 640.0],
                [0.51, 0.44, 18.0 / 640.0, 16.0 / 640.0],
            ],
            dtype=torch.float32,
            device=device,
        ),
        "batch_idx": torch.tensor([0, 0, 2], dtype=torch.long, device=device),
        "epoch": epoch,
        "epochs": 150,
    }


def make_stress_batch(bs: int = 2, size: int = 128, device=DEVICE) -> dict:
    img = torch.randn(bs, 3, size, size, device=device) * 5.0
    img[:, :, : size // 6, :] = 0.0
    img[:, :, -size // 6 :, :] = 0.0
    img[0, :, size // 3 : size // 3 + 4, size // 3 : size // 3 + 4] = 48.0
    img[0, :, size // 3 + 4 : size // 3 + 8, size // 3 : size // 3 + 4] = -48.0
    return {
        "img": img.contiguous(),
        "cls": torch.zeros((2, 1), dtype=torch.float32, device=device),
        "bboxes": torch.tensor(
            [
                [0.25, 0.30, 6.0 / 640.0, 6.0 / 640.0],
                [0.62, 0.55, 14.0 / 640.0, 14.0 / 640.0],
            ],
            dtype=torch.float32,
            device=device,
        ),
        "batch_idx": torch.tensor([0, 1 % bs], dtype=torch.long, device=device),
        "epoch": 75,
        "epochs": 150,
    }


def check_decoder_cpu_fp16_direct(mdl: RTDETRDetectionModel, stress_b: dict, name: str):
    """Exercise all custom Decoder & Criterion logic under CPU float16 without slow Conv2d software emulation."""
    dec = mdl.model[-1]
    in_chs = [proj[0].in_channels for proj in dec.input_proj]
    hw_list = [(16, 16), (8, 8), (4, 4)]
    feats = []
    for ch, (h, w) in zip(in_chs, hw_list):
        f = torch.randn(2, ch, h, w) * 4.0
        f[:, :, :2, :] = 0.0
        f[0, :, h // 2, w // 2] = 48.0
        f[0, :, h // 2, max(w // 2 - 1, 0)] = -48.0
        feats.append(f)

    targets = {
        "cls": stress_b["cls"].long().view(-1),
        "bboxes": stress_b["bboxes"],
        "batch_idx": stress_b["batch_idx"].long().view(-1),
        "gt_groups": [1, 1],
        "epoch": 75,
        "epochs": 150,
    }
    mdl.zero_grad(set_to_none=True)
    with torch.amp.autocast("cpu", dtype=torch.float16):
        preds = dec(feats, batch=targets)
    dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta = preds
    if dn_meta is not None:
        dn_bboxes, dec_bboxes = torch.split(dec_bboxes, dn_meta["dn_num_split"], dim=2)
        dn_scores, dec_scores = torch.split(dec_scores, dn_meta["dn_num_split"], dim=2)
    else:
        dn_bboxes, dn_scores = None, None
    dec_bboxes = torch.cat([enc_bboxes.unsqueeze(0), dec_bboxes])
    dec_scores = torch.cat([enc_scores.unsqueeze(0), dec_scores])
    extra = {"train_cache": getattr(dec, "_train_cache", None)} if hasattr(dec, "_train_cache") else {}
    try:
        if extra.get("train_cache") is not None:
            loss_d = mdl.criterion((dec_bboxes, dec_scores), targets, dn_bboxes=dn_bboxes, dn_scores=dn_scores, dn_meta=dn_meta, **extra)
        else:
            loss_d = mdl.criterion((dec_bboxes, dec_scores), targets, dn_bboxes=dn_bboxes, dn_scores=dn_scores, dn_meta=dn_meta)
    finally:
        if hasattr(dec, "_train_cache"):
            dec._train_cache = None

    tot = sum(loss_d.values()).float()
    assert torch.isfinite(tot), f"{name} decoder CPU FP16 non-finite loss: {tot}"
    (tot * 2048.0).backward()
    bad_nan = [n for n, p in dec.named_parameters() if p.grad is not None and torch.isnan(p.grad).any()]
    assert not bad_nan, f"{name} decoder CPU FP16 NaN grads: {bad_nan[:3]}"


def main():
    torch.manual_seed(0)
    t_all = time.perf_counter()
    print(f"[ENV] torch={torch.__version__} | device={DEVICE} | omp_threads={torch.get_num_threads()}", flush=True)

    base_r18 = RTDETRDetectionModel(load_yaml_nopre(R18_BASE_YAML, nc=1), nc=1, verbose=False)
    base_imp1 = RTDETRDetectionModel(load_yaml_nopre(IMP1_BASE_YAML, nc=1), nc=1, verbose=False)
    base_r18_train = count_params(base_r18)
    base_imp1_train = count_params(base_imp1)
    base_r18_deploy = count_params(copy.deepcopy(base_r18).eval().fuse(verbose=False))
    base_imp1_deploy = count_params(copy.deepcopy(base_imp1).eval().fuse(verbose=False))
    del base_r18, base_imp1
    print(
        f"[BASE] R18: train={base_r18_train:,}, deploy={base_r18_deploy:,} | "
        f"Imp1: train={base_imp1_train:,}, deploy={base_imp1_deploy:,}",
        flush=True,
    )

    train_batch_size = 128 if not USE_CUDA else 256
    for idx, (name, yp, bk) in enumerate(ALL_MODELS, 1):
        t0 = time.perf_counter()
        print(f"[{idx:02d}/{len(ALL_MODELS)}] Testing {name} ... ", end="", flush=True)
        base_train = base_r18_train if bk == "r18" else base_imp1_train
        base_deploy = base_r18_deploy if bk == "r18" else base_imp1_deploy

        # 1. Parse nc=80 and nc=1
        m80 = RTDETRDetectionModel(load_yaml_nopre(yp, nc=80), nc=80, verbose=False)
        del m80
        mdl = RTDETRDetectionModel(load_yaml_nopre(yp, nc=1), nc=1, verbose=False).to(DEVICE)
        train_params = count_params(mdl)

        # 2. Eval forward 640x640 bs=1 & bs=2
        mdl.eval()
        with torch.no_grad():
            y1 = mdl(torch.randn(1, 3, 640, 640, device=DEVICE))[0]
            y2 = mdl(torch.randn(2, 3, 640, 640, device=DEVICE))[0]
        assert y1.shape == (1, 300, 5) and torch.isfinite(y1).all(), f"{name} eval bs=1 failed: {y1.shape}"
        assert y2.shape == (2, 300, 5) and torch.isfinite(y2).all(), f"{name} eval bs=2 failed: {y2.shape}"

        # 3. Training backward across epochs 0, 60, 120 + Empty GT batch
        mdl.train()
        for ep in (0, 60, 120):
            mdl.zero_grad(set_to_none=True)
            loss_val, loss_items = mdl.loss(make_tiny_batch(bs=2, size=train_batch_size, empty=False, epoch=ep))
            assert torch.isfinite(loss_val) and torch.isfinite(loss_items).all(), f"{name} ep={ep} NaN loss"
            loss_val.backward()
            bad_grads = [
                n for n, p in mdl.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()
            ]
            assert not bad_grads, f"{name} ep={ep} non-finite grads: {bad_grads[:3]}"

        mdl.zero_grad(set_to_none=True)
        empty_loss, empty_items = mdl.loss(make_tiny_batch(bs=2, size=train_batch_size, empty=True, epoch=30))
        assert torch.isfinite(empty_loss) and torch.isfinite(empty_items).all(), f"{name} empty-GT NaN loss"
        empty_loss.backward()
        assert getattr(mdl.model[-1], "_train_cache", None) is None, f"{name} failed to clear _train_cache!"

        # Mixed empty + non-empty batches (gt_groups=[2,0,1,0] and single-GT [0,1,0,0])
        for is_single in (False, True):
            mdl.zero_grad(set_to_none=True)
            mix_loss, mix_items = mdl.loss(make_mixed_batch(size=128, single_gt=is_single, epoch=40))
            assert torch.isfinite(mix_loss) and torch.isfinite(mix_items).all(), (
                f"{name} mixed batch (single={is_single}) non-finite loss"
            )
            mix_loss.backward()
            bad_mix = [
                n for n, p in mdl.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()
            ]
            assert not bad_mix, f"{name} mixed batch non-finite grads: {bad_mix[:3]}"
            assert getattr(mdl.model[-1], "_train_cache", None) is None, f"{name} failed to clear _train_cache!"

        # 4. Validation-during-training check
        mdl.eval()
        val_batch = make_tiny_batch(bs=2, size=train_batch_size, empty=False, epoch=30)
        with torch.no_grad():
            val_preds = mdl(val_batch["img"])
            val_loss, val_items = mdl.loss(val_batch, preds=val_preds)
        assert torch.isfinite(val_loss) and torch.isfinite(val_items).all(), f"{name} val loss non-finite"

        # 5. ModelEMA deepcopy + pickle roundtrip on CPU copy
        ema_mdl = copy.deepcopy(mdl).cpu()
        blob = pickle.dumps(ema_mdl)
        reloaded = pickle.loads(blob)
        del ema_mdl, reloaded

        # 6. AMP extreme stress test
        amp_mdl = copy.deepcopy(mdl).to(DEVICE).train()
        amp_mdl.zero_grad(set_to_none=True)
        stress_b = make_stress_batch(bs=2, size=128)
        amp_type = "cuda" if USE_CUDA else "cpu"
        amp_dtype = torch.float16 if USE_CUDA else torch.bfloat16
        with torch.amp.autocast(amp_type, dtype=amp_dtype):
            amp_loss, amp_items = amp_mdl.loss(stress_b)
        assert torch.isfinite(amp_loss) and torch.isfinite(amp_items).all(), f"{name} AMP loss NaN"
        amp_loss.float().backward()
        bad_unscaled = [
            n for n, p in amp_mdl.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()
        ]
        assert not bad_unscaled, f"{name} AMP unscaled non-finite grads: {bad_unscaled[:3]}"

        amp_mdl.zero_grad(set_to_none=True)
        with torch.amp.autocast(amp_type, dtype=amp_dtype):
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
        if not USE_CUDA:
            check_decoder_cpu_fp16_direct(copy.deepcopy(mdl).train(), stress_b, name)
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
            y_dep = fused(torch.randn(1, 3, 640, 640, device=DEVICE))[0]
            assert y_dep.shape == (1, 300, 5) and torch.isfinite(y_dep).all(), f"{name} fused eval failed"
            if USE_CUDA:
                y_fp16 = copy.deepcopy(fused).half()(torch.randn(1, 3, 640, 640, device=DEVICE, dtype=torch.float16))[0]
                assert y_fp16.shape == (1, 300, 5) and torch.isfinite(y_fp16).all(), f"{name} FP16 eval failed"

        if "Head3_" in name or "Head4_" in name:
            assert deploy_params == base_deploy, f"{name} deploy params {deploy_params} != base {base_deploy}"

        delta_tr = train_params - base_train
        delta_dp = deploy_params - base_deploy
        dt = time.perf_counter() - t0
        print(
            f"PASS ({dt:.1f}s) | TrainP={train_params:,} ({delta_tr:+,}) "
            f"| DeployP={deploy_params:,} ({delta_dp:+,}) | AMP={float(amp_loss):.2f} | Empty={float(empty_loss):.2f}",
            flush=True,
        )

    # 8. In-process verification of all 10 keys + 1 subprocess CLI dry-run in train_final_suite.py
    from RTDETR_Final_Paper_Suite.train_final_suite import MODEL_SPECS

    for name, _, _ in ALL_MODELS:
        assert name in MODEL_SPECS, f"Missing {name} in MODEL_SPECS"
        yp, flag = MODEL_SPECS[name]
        assert Path(yp).is_file() and flag is False, f"Invalid spec for {name}: {yp}, {flag}"

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as tf:
        tf.write("path: .\ntrain: images/train\nval: images/val\nnames:\n  0: drone\n")
        tmp_data = tf.name
    try:
        cmd = [
            sys.executable,
            str(REPO_ROOT / "RTDETR_Final_Paper_Suite" / "train_final_suite.py"),
            "--dataset",
            "DUT-Anti-UAV",
            "--model",
            ALL_MODELS[0][0],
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
        assert res.returncode == 0, f"Dry-run failed:\n{res.stderr}\n{res.stdout}"
        print(
            f"[PASS] All {len(ALL_MODELS)} MODEL_SPECS + CLI dry-run verified in {time.perf_counter() - t_all:.1f}s",
            flush=True,
        )
    finally:
        if os.path.exists(tmp_data):
            os.remove(tmp_data)


if __name__ == "__main__":
    main()
