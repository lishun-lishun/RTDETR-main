#!/usr/bin/env python3
"""Single-experiment trainer for R18_IDRealloc_Suite under 100% locked exp31_legacy recipe."""
import argparse
import copy
import os
import sys
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

import torch
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import get_flops, get_num_params

from R18_IDRealloc_Suite import register_id_realloc_r18

VALID_EXPS = (
    "00_Baseline_R18",
    "P1a_StemOnly",
    "P1b_S2TrimOnly",
    "P2a_S5_256_Only",
    "P2b_S5_384_Only",
    "P3a_S3Deep3_Only",
    "P3b_PolyP23_Only",
    "P5_IsoCSLC_Only",
    "C1_IDRealloc_IsoCSLC_256",
    "C2_IDRealloc_IsoCSLC_384",
    "01_H1_CompactStemS2",
    "02_H2a_S5_256",
    "03_H2b_S5_384",
    "04_H3a_P3Deep3_PolyDown",
    "05_H3b_P3Deep4_PolyDown",
    "06_H4a_Full_RF_S5_256",
    "07_H4b_Full_RF_S5_384",
)

LEGACY_RECIPE = dict(
    epochs=150,
    patience=0,
    batch=8,
    imgsz=640,
    optimizer="AdamW",
    lr0=0.0001,
    lrf=0.1,
    momentum=0.9,
    weight_decay=0.0001,
    warmup_epochs=5.0,
    cos_lr=True,
    amp=True,
    mosaic=0.0,
    close_mosaic=0,
    mixup=0.0,
    copy_paste=0.0,
    deterministic=False,
    seed=0,
    workers=8,
    plots=True,
    pretrained=False,
)


def resolve_effective_device(device_arg: str) -> str:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        vis = [x.strip() for x in cvd.split(",") if x.strip()]
        if len(vis) == 1:
            return ""
    return str(device_arg)


@torch.no_grad()
def verify_config(cfg_path: Path) -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = False
    m = RTDETRDetectionModel(str(cfg_path), nc=1, ch=3, verbose=False).to(dev)
    x = torch.randn(2, 3, 640, 640, device=dev)
    m.train()
    # Warm up backbone BN running stats (full RT-DETR train forward requires GT batch dict)
    _ = m.model[0](x)
    m.eval()
    _ = m(x)

    y_before = m(x)
    y_before = y_before[0] if isinstance(y_before, (list, tuple)) else y_before
    m_fused = copy.deepcopy(m).fuse(verbose=False).eval()
    y_after = m_fused(x)
    y_after = y_after[0] if isinstance(y_after, (list, tuple)) else y_after
    max_diff = (y_before - y_after).abs().max().item()

    bb_p = get_num_params(m_fused.model[0]) / 1e6 if cfg_path.stem != "00_Baseline_R18" else sum(get_num_params(m_fused.model[i]) for i in range(8)) / 1e6
    full_p = get_num_params(m_fused) / 1e6
    full_f = float(get_flops(copy.deepcopy(m_fused).cpu().float(), imgsz=640))
    if full_f <= 0.0:
        try:
            from torch.utils.flop_counter import FlopCounterMode

            m_cpu = copy.deepcopy(m_fused).cpu().float().eval()
            with FlopCounterMode(display=False) as fc:
                _ = m_cpu(torch.zeros((1, 3, 640, 640), dtype=torch.float32))
            full_f = float(fc.get_total_flops()) / 1e9
        except Exception:
            pass
    LOGGER.info(
        f"[CHECK] {cfg_path.stem:26s} | BB={bb_p:5.2f}M | Full={full_p:5.2f}M / {full_f:5.2f}G | "
        f"fuse_diff={max_diff:.2e} ({'PASS' if max_diff < 1e-3 else 'WARN'})"
    )
    if max_diff >= 1e-3:
        raise RuntimeError(f"Fuse check failed for {cfg_path.stem}: max_diff={max_diff:.2e}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=VALID_EXPS)
    ap.add_argument("--check-all", action="store_true")
    ap.add_argument("--data", default="dataset/DUT-Anti-UAV.yaml")
    ap.add_argument("--project", default="Final_R18_IDRealloc_Ablation/DUT-Anti-UAV")
    ap.add_argument("--device", default="0")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    register_id_realloc_r18()

    if args.check_all:
        for name in VALID_EXPS:
            verify_config(SUITE_DIR / "configs" / f"{name}.yaml")
        return

    if not args.exp:
        ap.error("--exp is required unless --check-all is set.")

    cfg_path = SUITE_DIR / "configs" / f"{args.exp}.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing {cfg_path}. Run `python R18_IDRealloc_Suite/prepare_configs.py` first.")

    if args.smoke:
        verify_config(cfg_path)

    data_arg = args.data
    proj_dir = Path(args.project if not args.smoke else f"{args.project}_smoke")
    save_dir = (REPO_ROOT / proj_dir / args.exp).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    try:
        from RTDETR_Exp31_32_Ablation.train_8exp import resolve_abs_dataset_yaml

        dp = Path(data_arg)
        if not dp.is_absolute():
            dp = (REPO_ROOT / dp).resolve()
        ds_name = dp.stem if dp.suffix in (".yaml", ".yml") else "DUT-Anti-UAV"
        data_arg = str(resolve_abs_dataset_yaml(ds_name, custom_data=str(dp) if dp.is_file() else "", out_root=save_dir))
    except Exception:
        pass

    overrides = dict(LEGACY_RECIPE)
    overrides.update(
        model=str(cfg_path),
        data=data_arg,
        project=str((REPO_ROOT / proj_dir).resolve()),
        name=args.exp,
        exist_ok=True,
        device=resolve_effective_device(args.device),
    )
    if args.smoke:
        overrides["epochs"] = 2
        overrides["plots"] = False
    if args.resume:
        last_pt = Path(overrides["project"]) / args.exp / "weights" / "last.pt"
        if not last_pt.is_file():
            raise FileNotFoundError(f"Cannot resume; missing {last_pt}")
        overrides["model"] = str(last_pt)
        overrides["resume"] = True

    trainer = RTDETRTrainer(overrides=overrides)
    trainer.train()


if __name__ == "__main__":
    main()
