#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Strictly Fair 8-Experiment Reproduction & Single-Factor Ablation Trainer (`RTDETR_Exp31_32_Ablation`):
  Output root: `runs/repro_exp31_32_8exp/<DATASET>/<EXP_NAME>/`

8 Controlled Experiments (100% Locked Hyperparameters, Seed, & Dataset Split):
  01_Baseline_R18               : ResNet-18 + Native CCFM + Standard GIoU Loss
  02_Baseline_HRNet             : HRNetV2-W18 + Native CCFM + Standard GIoU Loss
  03_Imp1_Exp31_HRNetStarFast   : HRNetStarFast + Native CCFM + Standard GIoU Loss
  04_Imp1_Exp32_HRNetRepStarFast: HRNetRepStarFast (RepStarFastBlock) + Native CCFM + Standard GIoU Loss
  05_Imp2_Neck_HiLoHaar         : ResNet-18 + HiLoLinearAIFI/HaarDownsample PAN + Standard GIoU Loss
  06_Imp3_Loss_InnerNWD         : ResNet-18 + Native CCFM + ScaleAwareInnerNWDLoss (1.25, 0.05, 0.25)
  07_Exp31_Full                 : HRNetStarFast + HiLoLinearAIFI/Haar PAN + ScaleAwareInnerNWDLoss
  08_Exp32_Full                 : HRNetRepStarFast + HiLoLinearAIFI/Haar PAN + ScaleAwareInnerNWDLoss

Default `--recipe exp31_legacy` follows train_exp28_plus.py.
Use `--recipe base_r18` for the separate E0_seed0 training recipe.
"""

from __future__ import annotations

import sys

if sys.version_info < (3, 8):
    sys.exit(
        f"[ERROR] train_8exp.py requires Python 3.8+ (detected: {sys.version}).\n"
        f"Please activate your Conda environment first."
    )

import argparse
import copy
import csv
import json
import os
import subprocess
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SUITE_DIR = Path(__file__).resolve().parent
CFG_DIR = SUITE_DIR / "configs"
REPO_ROOT = SUITE_DIR.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
if (REPO_ROOT / "ultralytics").is_dir():
    sys.path.insert(0, str(REPO_ROOT))
if (REPO_ROOT / ".pypkg").is_dir():
    sys.path.insert(0, str(REPO_ROOT / ".pypkg"))
for fallback_env in [
    r"E:\envs\my_env\Lib\site-packages",
    r"E:\envs\isaaclab\Lib\site-packages",
    r"E:\envs\RareCLIP\Lib\site-packages",
]:
    if os.path.isdir(fallback_env):
        sys.path.append(fallback_env)

DATASETS = ("DUT-Anti-UAV", "Det-Fly", "TIB-Net", "NPS-Drones")
DEFAULT_OUT_ROOT = "runs/repro_exp31_32_8exp"

# Ordered 8-experiment matrix: exp_key -> (yaml_filename, use_inner_nwd_loss)
EXP_SPECS: "OrderedDict[str, Tuple[str, bool]]" = OrderedDict(
    [
        ("01_Baseline_R18", ("01_baseline_r18.yaml", False)),
        ("02_Baseline_HRNet", ("02_baseline_hrnet.yaml", False)),
        ("03_Imp1_Exp31_HRNetStarFast", ("03_imp1_exp31_hrnetstarfast.yaml", False)),
        ("04_Imp1_Exp32_HRNetRepStarFast", ("04_imp1_exp32_hrnetrepstarfast.yaml", False)),
        ("05_Imp2_Neck_HiLoHaar", ("05_imp2_neck_hilohaar.yaml", False)),
        ("06_Imp3_Loss_InnerNWD", ("06_imp3_loss_innernwd.yaml", True)),
        ("07_Exp31_Full", ("07_exp31_full.yaml", True)),
        ("08_Exp32_Full", ("08_exp32_full.yaml", True)),
    ]
)

INNER_NWD_CFG = {"ratio": 1.25, "nwd_c": 0.05, "nwd_max_weight": 0.25}


def resolve_abs_dataset_yaml(dataset: str, custom_data: str = "", out_root: Optional[Path] = None) -> Path:
    """
    Resolves dataset paths into an explicit absolute-path YAML under `<out_root>/_yamls/<dataset>.yaml`
    so Ultralytics never encounters relative-path resolution errors during training or evaluation.
    """
    import yaml

    base_out = out_root if out_root is not None else REPO_ROOT / DEFAULT_OUT_ROOT
    yaml_dir = base_out / "_yamls"
    yaml_dir.mkdir(parents=True, exist_ok=True)
    out_yaml = yaml_dir / f"{dataset}.yaml"

    candidates = {
        "DUT-Anti-UAV": [
            Path("/home/aigc/disk1/LiShun/muchuan/DUT-Anti-UAV"),
            Path("/home/aigc/disk1/LiShun/muchuan/DUT-Anti-UAV/DUT-Anti-UAV"),
            Path("/home/sict/Documents/AILAB/Dataset/lishun/rtdetr_uav/DUT-Anti-UAV"),
            Path("/home/sict/Documents/AILAB/Dataset/lishun/rtdetr_uav/DUT-Anti-UAV/DUT-Anti-UAV"),
            REPO_ROOT.parent / "DUT-Anti-UAV",
            REPO_ROOT.parent / "DUT-Anti-UAV" / "DUT-Anti-UAV",
        ],
        "Det-Fly": [
            Path("/home/aigc/disk1/LiShun/muchuan/Det-Fly/Det-Fly-1080P"),
            Path("/home/aigc/disk1/LiShun/muchuan/Det-Fly/Det-Fly_yolo_std"),
            Path("/home/aigc/disk1/LiShun/muchuan/Det-Fly/Det-Fly"),
            Path("/home/sict/Documents/AILAB/Dataset/lishun/rtdetr_uav/Det-Fly/Det-Fly-1080P"),
            Path("/home/sict/Documents/AILAB/Dataset/lishun/rtdetr_uav/Det-Fly/Det-Fly_yolo_std"),
            Path("/home/sict/Documents/AILAB/Dataset/lishun/rtdetr_uav/Det-Fly/Det-Fly"),
        ],
        "TIB-Net": [
            Path("/home/aigc/disk1/LiShun/muchuan/TIB-Net"),
            Path("/home/aigc/disk1/LiShun/muchuan/TIB-Net_yolo_std"),
            Path("/home/sict/Documents/AILAB/Dataset/lishun/rtdetr_uav/TIB-Net"),
            Path("/home/sict/Documents/AILAB/Dataset/lishun/rtdetr_uav/TIB-Net_yolo_std"),
        ],
        "NPS-Drones": [
            Path("/dev/shm/NPS-Drones-720P"),
            Path("/home/aigc/disk1/LiShun/muchuan/NPS-Drones/NPS-Drones-1080P"),
            Path("/home/aigc/disk1/LiShun/muchuan/NPS-Drones/NPS-Drones_yolo_std"),
            Path("/home/aigc/disk1/LiShun/muchuan/NPS-Drones/NPS-Drones"),
            Path("/home/sict/Documents/AILAB/Dataset/lishun/rtdetr_uav/NPS-Drones/NPS-Drones-1080P"),
            Path("/home/sict/Documents/AILAB/Dataset/lishun/rtdetr_uav/NPS-Drones/NPS-Drones_yolo_std"),
            Path("/home/sict/Documents/AILAB/Dataset/lishun/rtdetr_uav/NPS-Drones/NPS-Drones"),
        ],
    }

    def _expand_split(root_dir: Path, rel_or_abs: str) -> str:
        p = Path(rel_or_abs)
        if p.is_absolute():
            return p.as_posix()
        return (root_dir / p).as_posix()

    def _write_resolved(cfg: dict) -> Path:
        missing = [f"{split}={cfg[split]}" for split in ("train", "val", "test") if not Path(cfg[split]).exists()]
        if missing:
            raise FileNotFoundError(f"Invalid {dataset} split paths: {', '.join(missing)}. Check --data.")
        contents = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
        # Queue workers receive the already-resolved YAML. Do not rewrite it concurrently.
        if not out_yaml.is_file() or out_yaml.read_text(encoding="utf-8") != contents:
            out_yaml.write_text(contents, encoding="utf-8")
        return out_yaml

    if custom_data:
        src_yaml = Path(custom_data)
        if not src_yaml.is_absolute():
            src_yaml = (REPO_ROOT / src_yaml).resolve()
        if not src_yaml.is_file():
            raise FileNotFoundError(f"Custom data YAML not found: {src_yaml}")
        raw = yaml.safe_load(src_yaml.read_text(encoding="utf-8")) or {}
        raw_path = str(raw.get("path", "")).strip()
        if raw_path:
            p_obj = Path(raw_path)
            if not p_obj.is_absolute():
                cand_a = (src_yaml.parent / p_obj).resolve()
                cand_b = (REPO_ROOT / p_obj).resolve()
                root_dir = cand_a if cand_a.exists() else cand_b
            else:
                root_dir = p_obj
        else:
            root_dir = src_yaml.parent.resolve()

        # If the hardcoded server path inside `dataset/*.yaml` is not mounted on this host,
        # automatically fall back to a discovered root for the same dataset if available.
        if not (root_dir / "images").is_dir() and dataset in candidates:
            discovered = next((p for p in candidates[dataset] if (p / "images" / "train").is_dir()), None)
            if discovered is not None:
                root_dir = discovered

        train_sp = _expand_split(root_dir, str(raw.get("train", "images/train")))
        val_sp = _expand_split(root_dir, str(raw.get("val", "images/val")))
        test_sp = _expand_split(root_dir, str(raw.get("test", raw.get("val", "images/test"))))
        names = raw.get("names", {0: "drone" if dataset == "DUT-Anti-UAV" else "UAV"})
        if isinstance(names, list):
            names = {i: n for i, n in enumerate(names)}
        clean_cfg = {
            "path": root_dir.as_posix(),
            "train": train_sp,
            "val": val_sp,
            "test": test_sp,
            "nc": int(raw.get("nc", len(names))),
            "names": names,
        }
        return _write_resolved(clean_cfg)

    root = next((p for p in candidates.get(dataset, []) if (p / "images" / "train").is_dir()), None)
    if root is None:
        fallback_yaml = REPO_ROOT / "dataset" / f"{dataset}.yaml"
        if fallback_yaml.is_file():
            return resolve_abs_dataset_yaml(dataset, str(fallback_yaml), out_root=base_out)
        raise FileNotFoundError(
            f"Could not locate dataset '{dataset}'. Pass `--data <path/to/dataset.yaml>`."
        )

    val_rel = (
        "images/val"
        if (root / "images" / "val").is_dir()
        else ("images/valid" if (root / "images" / "valid").is_dir() else "images/test")
    )
    test_rel = "images/test" if (root / "images" / "test").is_dir() else val_rel
    cls_name = "drone" if dataset == "DUT-Anti-UAV" else "UAV"
    clean_cfg = {
        "path": root.as_posix(),
        "train": (root / "images/train").as_posix(),
        "val": (root / val_rel).as_posix(),
        "test": (root / test_rel).as_posix(),
        "nc": 1,
        "names": {0: cls_name},
    }
    return _write_resolved(clean_cfg)


def build_train_kwargs(
    model_yaml: Path,
    data_yaml: Path,
    project_dir: Path,
    run_name: str,
    args: argparse.Namespace,
) -> Dict[str, object]:
    actual_batch = int(args.micro_batch) if args.micro_batch is not None else int(args.batch)
    if actual_batch != 8 and not args.allow_custom_batch:
        raise ValueError(
            f"[SAFETY LOCK] Detected batch={actual_batch}, but batch=8 is strictly locked to prevent "
            f"step-halving under-convergence on unpretrained Neck/Loss! (Pass --allow-custom-batch only for tiny debug tests.)"
        )

    if args.recipe == "exp31_legacy":
        default_warmup = 5.0
        default_mosaic = 0.0
        default_close_mosaic = 0
        default_det = False
    else:
        # `base_r18` (`E0_seed0`) accuracy-boosting recipe
        default_warmup = 3.0
        default_mosaic = 1.0
        default_close_mosaic = 15
        default_det = True

    warmup_epochs = float(args.warmup_epochs) if args.warmup_epochs is not None else default_warmup
    mosaic = float(args.mosaic) if args.mosaic is not None else default_mosaic
    close_mosaic = int(args.close_mosaic) if args.close_mosaic is not None else default_close_mosaic
    deterministic = bool(args.deterministic) if args.deterministic is not None else default_det

    kwargs = {
        "model": str(model_yaml.resolve()),
        "data": str(data_yaml.resolve()),
        "epochs": int(args.epochs),
        "patience": 0,
        "batch": int(actual_batch),
        "imgsz": int(args.imgsz),
        "device": str(args.device),
        "workers": int(args.workers),
        "optimizer": "AdamW",
        "lr0": float(args.lr0),
        "lrf": float(args.lrf),
        "momentum": 0.9,
        "weight_decay": float(args.weight_decay),
        "warmup_epochs": warmup_epochs,
        "cos_lr": True,
        "amp": True,
        "mosaic": mosaic,
        "close_mosaic": close_mosaic,
        "mixup": 0.0,
        "seed": int(args.seed),
        "deterministic": deterministic,
        "project": str(project_dir.resolve()),
        "name": run_name,
        "exist_ok": True,
        "pretrained": False,
    }
    if args.recipe == "base_r18":
        kwargs.update(copy_paste=0.0, plots=True)
    return kwargs


def is_exp_completed(exp_dir: Path, target_epochs: int) -> bool:
    best_pt = exp_dir / "weights" / "best.pt"
    csv_file = exp_dir / "results.csv"
    if not best_pt.is_file() or not csv_file.is_file():
        return False
    try:
        with open(csv_file, "r", encoding="utf-8") as f:
            rows = [r for r in csv.reader(f) if any(cell.strip() for cell in r)]
        if len(rows) < 2:
            return False
        last_epoch = int(float(rows[-1][0].strip()))
        return last_epoch >= int(target_epochs)
    except Exception:
        return False


def check_recipe_consistency(exp_dir: Path, recipe: str, train_kwargs: dict, force: bool) -> None:
    """Check both explicit recipe metadata and older runs that only have args.yaml."""
    cfg_file = exp_dir / "training_config.json"
    if force or not exp_dir.is_dir():
        return
    old_cfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.is_file() else {}
    actual_args = exp_dir / "args.yaml"
    if actual_args.is_file():
        import yaml

        old_cfg.update(yaml.safe_load(actual_args.read_text(encoding="utf-8")) or {})
    keys = ("mosaic", "close_mosaic", "warmup_epochs", "deterministic")
    mismatches = [k for k in keys if k in old_cfg and old_cfg[k] != train_kwargs[k]]
    if old_cfg.get("recipe", recipe) != recipe or mismatches:
        raise SystemExit(
            f"[RECIPE MISMATCH] `{exp_dir}` has recipe={old_cfg.get('recipe', 'unknown')}, "
            f"requested={recipe}, differing settings={mismatches}. Back up the directory or use a new --out-root."
        )


def pin_hrnet_pretrained() -> Path:
    """Resolve the HRNetV2-W18 path once and pass the same file to each worker."""
    from ultralytics.nn.modules.hrnet_lite_suite import _locate_or_download_hrnet_w18

    requested = os.environ.get("RTHRNET_PRETRAINED", "").strip()
    if requested:
        path = Path(requested).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"RTHRNET_PRETRAINED points to a missing file: {path}")
    else:
        path = _locate_or_download_hrnet_w18().resolve()
    os.environ["RTHRNET_PRETRAINED"] = str(path)
    print(f"[PRETRAINED] RTHRNET_PRETRAINED={path}", flush=True)
    return path


def preflight_build(selected_exps: List[str]) -> None:
    """Build every queued model once on CPU before launching, so YAML / pretrained-weight errors fail fast."""
    from ultralytics.nn.tasks import RTDETRDetectionModel

    for exp_key in selected_exps:
        yaml_path = CFG_DIR / EXP_SPECS[exp_key][0]
        try:
            m = RTDETRDetectionModel(str(yaml_path), nc=1, verbose=False)
        except Exception as exc:
            raise SystemExit(
                f"[PREFLIGHT FAILED] {exp_key} ({yaml_path.name}): {type(exc).__name__}: {exc}\n"
                f"  RTHRNET_PRETRAINED={os.environ.get('RTHRNET_PRETRAINED', '<unset>')}"
            ) from exc
        n = sum(p.numel() for p in m.parameters())
        del m
        print(f"  [PREFLIGHT OK] {exp_key:<32} params={n}", flush=True)


def compute_gflops(model, imgsz: int = 640) -> float:
    """Computes GFLOPs via Ultralytics `get_flops` with automatic PyTorch `FlopCounterMode` fallback."""
    import torch
    from ultralytics.utils.torch_utils import get_flops

    try:
        m_cpu = copy.deepcopy(model).cpu().float().eval()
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


def run_smoke_verify(device_str: str = "0", imgsz: int = 256) -> None:
    """
    Runs full dry-run verification across all 8 configs:
      1. Direct `RepStarFastBlock` perturbed-BN FP64 fusion check (`max_abs_diff < 1e-12`)
      2. Full-model forward shape check `[2, 300, nc+4]` (`nc=1`)
      3. Full-model perturbed-BN FP64 fusion equivalence check (`max_abs_diff < 1e-4`) across `model.fuse()`
      4. Structural equivalence checks (`04 == 03`, `08 == 07`, `06 == 01`, `grads == 0`)
      5. `ScaleAwareInnerNWDLoss` single-step forward + backward gradient check on `06`, `07`, `08`
    """
    import torch
    from ultralytics.nn.modules.exp28_plus import RepStarFastBlock, patch_rtdetr_inner_nwd_loss
    from ultralytics.nn.tasks import RTDETRDetectionModel

    use_cuda = torch.cuda.is_available() and device_str.lower() != "cpu"
    device = torch.device(f"cuda:{device_str.split(',')[0]}" if use_cuda else "cpu")
    print("=" * 100, flush=True)
    print(f"[SMOKE VERIFY] Device={device} | Checking RepStarFastBlock + all 8 models in `{CFG_DIR}`", flush=True)
    print("=" * 100, flush=True)

    # 0. Unit FP64 check on RepStarFastBlock under strong BN perturbation
    blk = RepStarFastBlock(72, groups=4, expand=1.25).to(device).double().eval()
    with torch.no_grad():
        for mod in blk.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.weight.uniform_(0.5, 1.5)
                mod.bias.uniform_(-0.3, 0.3)
                mod.running_mean.uniform_(-0.3, 0.3)
                mod.running_var.uniform_(0.5, 1.5)
        xb = torch.randn(2, 72, 16, 16, device=device, dtype=torch.float64)
        yb_before = blk(xb)
        blk.switch_to_deploy()
        yb_after = blk(xb)
        blk_err = (yb_before - yb_after).abs().max().item()
        assert blk_err < 1e-10, f"RepStarFastBlock FP64 fusion error {blk_err:.2e}"
    print(f"[UNIT PASS] RepStarFastBlock (3x3+1x1+id -> 3x3) FP64 max_abs_diff = {blk_err:.2e} (< 1e-4)", flush=True)

    fused_stats: Dict[str, Tuple[int, int, float]] = {}

    for exp_key, (yaml_name, use_nwd) in EXP_SPECS.items():
        yaml_path = CFG_DIR / yaml_name
        assert yaml_path.is_file(), f"Missing YAML: {yaml_path}"

        det_model = RTDETRDetectionModel(str(yaml_path), nc=1, verbose=False)
        train_params = sum(p.numel() for p in det_model.parameters())

        # 1. FP32 forward shape check
        det_eval = copy.deepcopy(det_model).to(device).eval()
        with torch.no_grad():
            x = torch.randn(2, 3, imgsz, imgsz, device=device)
            y = det_eval(x)
            pred = y[0] if isinstance(y, (tuple, list)) else y
            assert pred.shape == (2, 300, 5), f"{exp_key}: unexpected pred shape {pred.shape}"

        # 2. Perturbed-BN FP64 pre-decoder fusion mathematical equivalence (`< 1e-4`)
        m64 = copy.deepcopy(det_model).to(device).double().eval()
        with torch.no_grad():
            for mod in m64.modules():
                if isinstance(mod, torch.nn.BatchNorm2d):
                    if mod.weight.abs().max().item() < 1e-6:
                        # Zero-initialized residual gate BN: perturb around 0 so deep HRNet norms stay O(1)
                        mod.weight.uniform_(-0.05, 0.05)
                        mod.bias.uniform_(-0.02, 0.02)
                    else:
                        mod.weight.uniform_(0.8, 1.2)
                        mod.bias.uniform_(-0.1, 0.1)
                    mod.running_mean.uniform_(-0.1, 0.1)
                    mod.running_var.uniform_(0.7, 1.3)
            x64 = torch.randn(1, 3, 128, 128, device=device, dtype=torch.float64)

            def _forward_pyramid(net, inp):
                feats = []
                cur = inp
                for layer in net.model[:-1]:
                    if layer.f != -1:
                        cur = feats[layer.f] if isinstance(layer.f, int) else [cur if j == -1 else feats[j] for j in layer.f]
                    cur = layer(cur)
                    feats.append(cur)
                f_idx = net.model[-1].f
                return [feats[j] for j in f_idx]

            pyr_before = _forward_pyramid(m64, x64)
            m64.fuse(verbose=False)
            pyr_after = _forward_pyramid(m64, x64)
            fp64_diff = max((a - b).abs().max().item() for a, b in zip(pyr_before, pyr_after))
            assert fp64_diff < 1e-4, f"{exp_key}: FP64 fusion error {fp64_diff:.2e} >= 1e-4"

        # 3. Full fused model (`nc=1`) profile & zero-grad verification
        fused_net = copy.deepcopy(det_model).eval()
        fused_net.fuse(verbose=False)
        n_layers = len(list(fused_net.modules()))
        n_params = sum(p.numel() for p in fused_net.parameters())
        n_grads = sum(p.numel() for p in fused_net.parameters() if p.requires_grad)
        assert n_grads == 0, f"{exp_key}: expected 0 grads after fuse(), got {n_grads}"
        gflops = compute_gflops(fused_net, imgsz=640)
        fused_stats[exp_key] = (n_layers, n_params, gflops)

        print(
            f"[PASS] {exp_key:<32} | train={train_params/1e6:6.2f}M -> deploy={n_params/1e6:6.2f}M "
            f"({n_params:>8d}) | GFLOPs={gflops:5.2f} | FP64_fuse_err={fp64_diff:.2e} | InnerNWD={use_nwd}",
            flush=True,
        )

    # Assert exact structural deploy equivalence between RepStarFast and StarFast pairs
    assert fused_stats["01_Baseline_R18"][:2] == fused_stats["06_Imp3_Loss_InnerNWD"][:2]
    assert fused_stats["03_Imp1_Exp31_HRNetStarFast"][:2] == fused_stats["04_Imp1_Exp32_HRNetRepStarFast"][:2]
    assert fused_stats["07_Exp31_Full"][:2] == fused_stats["08_Exp32_Full"][:2]

    # 4. Single-step forward + InnerNWD loss backward check on 06, 07, 08
    patch_rtdetr_inner_nwd_loss(**INNER_NWD_CFG)
    from types import SimpleNamespace

    for exp_key in ("06_Imp3_Loss_InnerNWD", "07_Exp31_Full", "08_Exp32_Full"):
        yaml_path = CFG_DIR / EXP_SPECS[exp_key][0]
        m_train = RTDETRDetectionModel(str(yaml_path), nc=1, verbose=False).to(device).train()
        m_train.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
        batch = {
            "img": torch.rand(2, 3, 192, 192, device=device),
            "batch_idx": torch.tensor([0, 0, 1], dtype=torch.long, device=device),
            "cls": torch.zeros((3, 1), dtype=torch.float32, device=device),
            "bboxes": torch.tensor(
                [[0.50, 0.50, 0.015, 0.015], [0.25, 0.30, 0.025, 0.022], [0.70, 0.65, 0.040, 0.035]],
                dtype=torch.float32,
                device=device,
            ),
        }
        m_train.zero_grad(set_to_none=True)
        loss, loss_items = m_train(batch)
        total_loss = loss.sum()
        assert torch.isfinite(total_loss), f"{exp_key}: non-finite loss {total_loss}"
        total_loss.backward()
        grad_norms = [p.grad.abs().max().item() for p in m_train.parameters() if p.grad is not None]
        assert grad_norms and all(np_val < float("inf") for np_val in grad_norms)
        if exp_key == "08_Exp32_Full":
            rep_blocks = [m for m in m_train.modules() if m.__class__.__name__ == "RepStarFastBlock"]
            assert rep_blocks, "Expected RepStarFastBlock instances in 08_Exp32_Full"
            for rb in rep_blocks[:2]:
                assert rb.sconv.weight.grad is not None and rb.sconv1x1.weight.grad is not None
        print(f"[BACKWARD OK] {exp_key:<32} | InnerNWD total_loss={total_loss.item():.4f}", flush=True)

    print("=" * 96, flush=True)
    print("ALL 8 MODELS PASSED FORWARD + FP64 FUSE (<1e-4) + INNERNWD BACKWARD SMOKE TESTS!", flush=True)
    print("=" * 96, flush=True)


def run_single_experiment(exp_key: str, args: argparse.Namespace, out_root: Path, data_yaml: Path) -> None:
    yaml_name, use_inner_nwd = EXP_SPECS[exp_key]
    model_yaml = CFG_DIR / yaml_name
    project_dir = out_root / args.dataset
    run_name = exp_key if int(args.seed) == 0 else f"{exp_key}_seed{args.seed}"
    exp_dir = project_dir / run_name
    last_pt = exp_dir / "weights" / "last.pt"

    train_kwargs = build_train_kwargs(model_yaml, data_yaml, project_dir, run_name, args)
    check_recipe_consistency(exp_dir, args.recipe, train_kwargs, args.force)
    if not args.force and is_exp_completed(exp_dir, args.epochs):
        print(f"[SKIP] {exp_key} already completed {args.epochs} epochs at `{exp_dir}`.", flush=True)
        return

    print("=" * 92, flush=True)
    print(
        f"[Exp31/32 8-Exp Suite] Dataset={args.dataset} | Exp={exp_key} | Recipe={args.recipe} | InnerNWD={use_inner_nwd}",
        flush=True,
    )
    print(f"[Output Dir] {exp_dir}", flush=True)
    print(f"[Data YAML]  {data_yaml}", flush=True)
    print(json.dumps(train_kwargs, indent=2, ensure_ascii=False), flush=True)
    print("=" * 92, flush=True)

    if not args.execute:
        print("[DRY-RUN] Verified locked hyperparameters. Add `--execute` to start GPU training.", flush=True)
        return

    os.environ["PYTHONHASHSEED"] = str(args.seed)
    dev_str = str(args.device).strip().lower()
    if dev_str and dev_str not in ("cpu", "mps", "mps:0") and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device).strip()

    if exp_key[:2] in {"02", "03", "04", "07", "08"}:
        pin_hrnet_pretrained()

    if use_inner_nwd:
        from ultralytics.nn.modules.exp28_plus import patch_rtdetr_inner_nwd_loss

        patch_rtdetr_inner_nwd_loss(**INNER_NWD_CFG)

    from ultralytics import RTDETR

    exp_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(train_kwargs, dataset=args.dataset, exp_key=exp_key, recipe=args.recipe, use_inner_nwd=use_inner_nwd, inner_nwd_cfg=INNER_NWD_CFG if use_inner_nwd else None)
    (exp_dir / "training_config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.resume and not args.force and last_pt.is_file():
        print(f"[RESUME] Resuming {exp_key} from `{last_pt}`...", flush=True)
        model = RTDETR(str(last_pt))
        # Pass the exact checkpoint path: Ultralytics 8.0.201 maps `resume=True` to `get_latest_run()`,
        # which picks the newest last.pt anywhere under runs/ (possibly another experiment's run).
        model.train(resume=str(last_pt))
    else:
        model = RTDETR(str(model_yaml))
        model.train(**train_kwargs)


def run_multi_gpu_queue(selected_exps: List[str], gpus: List[str], args: argparse.Namespace, out_root: Path, data_yaml: Path) -> None:
    project_dir = out_root / args.dataset
    log_dir = project_dir / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Preview all 8 configs first
    pending: List[str] = []
    print("=" * 96, flush=True)
    print(f"[QUEUE SCHEDULER] Dataset={args.dataset} | GPUs={gpus} | Recipe={args.recipe} | Total Requested={len(selected_exps)}", flush=True)
    print(f"[Resolved Data]   {data_yaml}", flush=True)
    print(f"[Output Root]     {project_dir}", flush=True)
    print("=" * 96, flush=True)

    for exp_key in selected_exps:
        run_name = exp_key if int(args.seed) == 0 else f"{exp_key}_seed{args.seed}"
        exp_dir = project_dir / run_name
        train_kwargs = build_train_kwargs(CFG_DIR / EXP_SPECS[exp_key][0], data_yaml, project_dir, run_name, args)
        check_recipe_consistency(exp_dir, args.recipe, train_kwargs, args.force)
        if not args.force and is_exp_completed(exp_dir, args.epochs):
            print(f"  [DONE - SKIP] {exp_key} (`{exp_dir}`)", flush=True)
            continue
        pending.append(exp_key)
        print(f"  [QUEUED]      {exp_key} -> `{exp_dir}` (InnerNWD={EXP_SPECS[exp_key][1]})", flush=True)

    if not args.execute:
        print("-" * 96, flush=True)
        print(f"[DRY-RUN] {len(pending)} experiment(s) ready. Add `--execute` to launch across GPUs {gpus}.", flush=True)
        return

    if not pending:
        print("[ALL COMPLETED] Nothing left to run.", flush=True)
        return

    if any(key[:2] in {"02", "03", "04", "07", "08"} for key in pending):
        pin_hrnet_pretrained()
    preflight_build(pending)

    free_gpus = list(gpus)
    running: Dict[str, Tuple[str, subprocess.Popen, object, float]] = {}
    failed: List[Tuple[str, int]] = []
    queue = list(pending)

    try:
        while queue or running:
            while queue and free_gpus:
                gpu = free_gpus.pop(0)
                exp_key = queue.pop(0)
                log_path = log_dir / f"{exp_key}.log"
                log_fh = open(log_path, "a", encoding="utf-8")
                cmd = [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    "--dataset",
                    args.dataset,
                    "--data",
                    str(data_yaml),
                    "--out-root",
                    str(out_root),
                    "--model",
                    exp_key,
                    "--device",
                    gpu,
                    "--recipe",
                    args.recipe,
                    "--epochs",
                    str(args.epochs),
                    "--batch",
                    str(args.batch),
                    "--imgsz",
                    str(args.imgsz),
                    "--lr0",
                    str(args.lr0),
                    "--lrf",
                    str(args.lrf),
                    "--weight-decay",
                    str(args.weight_decay),
                    "--workers",
                    str(args.workers),
                    "--seed",
                    str(args.seed),
                    "--execute",
                ]
                if args.micro_batch is not None:
                    cmd.extend(["--micro-batch", str(args.micro_batch)])
                if args.warmup_epochs is not None:
                    cmd.extend(["--warmup-epochs", str(args.warmup_epochs)])
                if args.mosaic is not None:
                    cmd.extend(["--mosaic", str(args.mosaic)])
                if args.close_mosaic is not None:
                    cmd.extend(["--close-mosaic", str(args.close_mosaic)])
                if args.deterministic is True:
                    cmd.append("--deterministic")
                elif args.deterministic is False:
                    cmd.append("--no-deterministic")
                if args.resume:
                    cmd.append("--resume")
                if args.force:
                    cmd.append("--force")
                if args.allow_custom_batch:
                    cmd.append("--allow-custom-batch")

                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                env.setdefault("OMP_NUM_THREADS", "4")
                env.setdefault("MKL_NUM_THREADS", "4")
                env["PYTHONUNBUFFERED"] = "1"

                print(f"[LAUNCH] GPU {gpu} -> {exp_key} | Log: `{log_path}`", flush=True)
                proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=log_fh, stderr=subprocess.STDOUT)
                running[gpu] = (exp_key, proc, log_fh, time.time())

            time.sleep(3.0)
            for gpu in list(running.keys()):
                exp_key, proc, log_fh, t0 = running[gpu]
                ret = proc.poll()
                if ret is not None:
                    log_fh.close()
                    elapsed_min = (time.time() - t0) / 60.0
                    del running[gpu]
                    free_gpus.append(gpu)
                    if ret == 0:
                        print(f"[FINISHED] GPU {gpu} <- {exp_key} ({elapsed_min:.1f} min)", flush=True)
                    else:
                        print(f"[FAILED]   GPU {gpu} <- {exp_key} (exit={ret}, {elapsed_min:.1f} min) | Check `{log_dir / (exp_key + '.log')}`", flush=True)
                        failed.append((exp_key, ret))
    except KeyboardInterrupt:
        print("\n[INTERRUPTED] Terminating active training subprocesses...", flush=True)
        for gpu, (exp_key, proc, log_fh, _) in running.items():
            proc.terminate()
            log_fh.close()
        sys.exit(130)

    if failed:
        sys.exit(f"[ERROR] {len(failed)} experiment(s) failed: {failed}")
    print("[ALL 8 EXPERIMENTS COMPLETED SUCCESSFULLY]", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="8-Experiment Fair Reproduction & Single-Factor Ablation Trainer")
    parser.add_argument("--verify", action="store_true", help="Run forward + FP64 fuse + InnerNWD backward smoke test on all 8 models")
    parser.add_argument("--dataset", type=str, default="DUT-Anti-UAV", choices=DATASETS)
    parser.add_argument("--data", type=str, default="", help="Optional custom dataset YAML override")
    parser.add_argument("--out-root", type=str, default=DEFAULT_OUT_ROOT, help="Output root directory")
    parser.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7", help="Comma-separated GPU IDs for dynamic queue scheduling")
    parser.add_argument("--model", type=str, default="", choices=["", *EXP_SPECS.keys()], help="Run a single experiment directly (worker mode)")
    parser.add_argument("--models", type=str, default="", help="Optional comma-separated subset of experiment names for queue mode")
    parser.add_argument("--device", type=str, default="0", help="Device ID when running single `--model`")
    parser.add_argument(
        "--recipe",
        type=str,
        default="exp31_legacy",
        choices=["base_r18", "exp31_legacy"],
        help="`exp31_legacy` (default): train_exp28_plus.py recipe; `base_r18`: E0_seed0 recipe",
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--micro-batch", type=int, default=None)
    parser.add_argument("--allow-custom-batch", action="store_true", help="Internal debug override for batch!=8 smoke tests")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr0", type=float, default=1e-4)
    parser.add_argument("--lrf", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=float, default=None)
    parser.add_argument("--mosaic", type=float, default=None)
    parser.add_argument("--close-mosaic", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deterministic", dest="deterministic", action="store_true", default=None)
    parser.add_argument("--no-deterministic", dest="deterministic", action="store_false")
    parser.add_argument("--resume", dest="resume", action="store_true", default=True, help="Auto-resume from last.pt if interrupted (default: True)")
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--force", action="store_true", help="Force re-training even if completed")
    parser.add_argument("--backup-mosaic1", action="store_true",
                        help="Rename the existing output root to <out-root>_mosaic1_bak before starting a fresh legacy run")
    parser.add_argument("--execute", action="store_true", help="Launch actual training (otherwise dry-run)")
    args = parser.parse_args()

    if args.verify:
        run_smoke_verify(device_str=args.device)
        return

    out_root = Path(args.out_root)
    if not out_root.is_absolute():
        out_root = (REPO_ROOT / out_root).resolve()

    if args.backup_mosaic1:
        if not args.execute or args.resume or args.recipe != "exp31_legacy":
            parser.error("--backup-mosaic1 requires --execute --no-resume --recipe exp31_legacy")
        backup = out_root.with_name(f"{out_root.name}_mosaic1_bak")
        if out_root.exists():
            if backup.exists():
                parser.error(f"Backup already exists: {backup}. Choose an empty --out-root to avoid overwriting it.")
            out_root.rename(backup)
            print(f"[BACKUP] {out_root} -> {backup}", flush=True)

    data_yaml = resolve_abs_dataset_yaml(args.dataset, args.data, out_root=out_root)

    if args.model:
        run_single_experiment(args.model, args, out_root, data_yaml)
        return

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpus:
        parser.error("--gpus must specify at least one GPU ID")

    if args.models:
        selected = [m.strip() for m in args.models.split(",") if m.strip()]
        unknown = [m for m in selected if m not in EXP_SPECS]
        if unknown:
            parser.error(f"Unknown model key(s): {unknown}. Valid choices: {list(EXP_SPECS.keys())}")
    else:
        selected = list(EXP_SPECS.keys())

    run_multi_gpu_queue(selected, gpus, args, out_root, data_yaml)


if __name__ == "__main__":
    main()
