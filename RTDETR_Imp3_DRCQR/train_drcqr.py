#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Launcher & Dynamic Multi-GPU Queue Scheduler for Innovation 3 (`DR-CQR`):
  Default output root: `Final_Lishun_muchuan_model/<Dataset>/<ModelName>/`

Covers all requested experiment groups:
  1. Single R18 + Innovation 3:
     - `01_R18_DRCQR_BaseR18` : R18 + DR-CQR with `base_r18` accuracy-boosting recipe
                                (`mosaic=1.0, close_mosaic=15, warmup_epochs=3.0, deterministic=True`)
     - `01b_R18_DRCQR_Legacy` : R18 + DR-CQR with `exp31_legacy` recipe
                                (`mosaic=0.0, close_mosaic=0, warmup_epochs=5.0, deterministic=False`)
                                for 1:1 same-recipe comparison with Table-1 `01_Baseline_R18`
  2. Single HRNet + Innovation 3:
     - `02_HRNet_DRCQR`       : `02_baseline_hrnet.yaml` + DR-CQR (`exp31_legacy`)
  3. 31 & 32 + Innovation 3:
     - `03_Exp31_DRCQR`       : `03_imp1_exp31_hrnetstarfast.yaml` + DR-CQR (`exp31_legacy`)
     - `04_Exp32_DRCQR`       : `04_imp1_exp32_hrnetrepstarfast.yaml` + DR-CQR (`exp31_legacy`)
  4. 31 & 32 + Top Performing Necks (`N51`, `N55`, `N57`, `N53`, `N52`) + Innovation 3:
     - `05_Exp31_N51_DRCQR`, `06_Exp32_N51_DRCQR` (10.28M highest-accuracy NFPCF neck)
     - `07_Exp32_N55_DRCQR`, `08_Exp31_N55_DRCQR` (7.04M highest-FPS LCP neck)
     - `09_Exp31_N57_DRCQR`, `10_Exp32_N57_DRCQR` (7.05M ONNX-clean Lifting neck)
     - `11_Exp31_N53_DRCQR`, `12_Exp32_N53_DRCQR` (10.43M highest-Recall PRCF neck)
     - `13_Exp32_N52_DRCQR`, `14_Exp31_N52_DRCQR` (10.52M conflict-projection CBGF neck)
"""

from __future__ import annotations

import sys

if sys.version_info < (3, 8):
    sys.exit(f"[ERROR] train_drcqr.py requires Python 3.8+ (detected: {sys.version}).")

import argparse
import csv
import json
import os
import subprocess
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
if (REPO_ROOT / "ultralytics").is_dir():
    sys.path.insert(0, str(REPO_ROOT))
if (REPO_ROOT / ".pypkg").is_dir():
    sys.path.insert(0, str(REPO_ROOT / ".pypkg"))
for _fb in (
    r"E:\envs\my_env\Lib\site-packages",
    r"E:\envs\isaaclab\Lib\site-packages",
    r"E:\envs\RareCLIP\Lib\site-packages",
):
    if os.path.isdir(_fb) and _fb not in sys.path:
        sys.path.append(_fb)

from RTDETR_Exp31_32_Ablation.train_8exp import resolve_abs_dataset_yaml

ABL_CFG = REPO_ROOT / "RTDETR_Exp31_32_Ablation" / "configs"
NECK_CFG = REPO_ROOT / "RTDETR_Neck_Rebuild" / "configs"

DATASETS = ("DUT-Anti-UAV", "Det-Fly", "TIB-Net", "NPS-Drones")

CFG_FULL = {"m1_box": True, "m2_match": True, "m3_rescue": True}
CFG_M1_ONLY = {"m1_box": True, "m2_match": False, "m3_rescue": False}
CFG_M2_ONLY = {"m1_box": False, "m2_match": True, "m3_rescue": False}
CFG_M3_ONLY = {"m1_box": False, "m2_match": False, "m3_rescue": True}
CFG_M1M2 = {"m1_box": True, "m2_match": True, "m3_rescue": False}

# Registry: model_key -> (yaml_path, recommended_default_recipe, drcqr_cfg_dict)
MODEL_REGISTRY: "OrderedDict[str, Tuple[Path, str, Dict[str, Any]]]" = OrderedDict(
    [
        # 1. Single R18 + Innovation 3 (both accuracy-boosted Base_R18 recipe and same-table legacy control)
        ("01_R18_DRCQR_BaseR18", (ABL_CFG / "01_baseline_r18.yaml", "base_r18", CFG_FULL)),
        ("01b_R18_DRCQR_Legacy", (ABL_CFG / "01_baseline_r18.yaml", "exp31_legacy", CFG_FULL)),
        # 2. Single HRNet + Innovation 3
        ("02_HRNet_DRCQR", (ABL_CFG / "02_baseline_hrnet.yaml", "exp31_legacy", CFG_FULL)),
        # 3. Exp31 & Exp32 + Innovation 3
        ("03_Exp31_DRCQR", (ABL_CFG / "03_imp1_exp31_hrnetstarfast.yaml", "exp31_legacy", CFG_FULL)),
        ("04_Exp32_DRCQR", (ABL_CFG / "04_imp1_exp32_hrnetrepstarfast.yaml", "exp31_legacy", CFG_FULL)),
        # 4. Exp31 & Exp32 + Winning Necks + Innovation 3
        ("05_Exp31_N51_DRCQR", (NECK_CFG / "exp31_n51.yaml", "exp31_legacy", CFG_FULL)),
        ("06_Exp32_N51_DRCQR", (NECK_CFG / "exp32_n51.yaml", "exp31_legacy", CFG_FULL)),
        ("07_Exp32_N55_DRCQR", (NECK_CFG / "exp32_n55.yaml", "exp31_legacy", CFG_FULL)),
        ("08_Exp31_N55_DRCQR", (NECK_CFG / "exp31_n55.yaml", "exp31_legacy", CFG_FULL)),
        ("09_Exp31_N57_DRCQR", (NECK_CFG / "exp31_n57.yaml", "exp31_legacy", CFG_FULL)),
        ("10_Exp32_N57_DRCQR", (NECK_CFG / "exp32_n57.yaml", "exp31_legacy", CFG_FULL)),
        ("11_Exp31_N53_DRCQR", (NECK_CFG / "exp31_n53.yaml", "exp31_legacy", CFG_FULL)),
        ("12_Exp32_N53_DRCQR", (NECK_CFG / "exp32_n53.yaml", "exp31_legacy", CFG_FULL)),
        ("13_Exp32_N52_DRCQR", (NECK_CFG / "exp32_n52.yaml", "exp31_legacy", CFG_FULL)),
        ("14_Exp31_N52_DRCQR", (NECK_CFG / "exp31_n52.yaml", "exp31_legacy", CFG_FULL)),
        # Optional internal component decomposition ablations (on-demand via --models)
        ("Abl_R18_M1Only_BaseR18", (ABL_CFG / "01_baseline_r18.yaml", "base_r18", CFG_M1_ONLY)),
        ("Abl_R18_M2Only_BaseR18", (ABL_CFG / "01_baseline_r18.yaml", "base_r18", CFG_M2_ONLY)),
        ("Abl_R18_M3Only_BaseR18", (ABL_CFG / "01_baseline_r18.yaml", "base_r18", CFG_M3_ONLY)),
        ("Abl_R18_M1M2_BaseR18", (ABL_CFG / "01_baseline_r18.yaml", "base_r18", CFG_M1M2)),
        ("Abl_Exp32_N51_M1M2", (NECK_CFG / "exp32_n51.yaml", "exp31_legacy", CFG_M1M2)),
        ("Abl_Exp31_N51_M1M2", (NECK_CFG / "exp31_n51.yaml", "exp31_legacy", CFG_M1M2)),
    ]
)

PRESETS: Dict[str, List[str]] = {
    "main_all": [
        "01_R18_DRCQR_BaseR18",
        "01b_R18_DRCQR_Legacy",
        "02_HRNet_DRCQR",
        "03_Exp31_DRCQR",
        "04_Exp32_DRCQR",
        "05_Exp31_N51_DRCQR",
        "06_Exp32_N51_DRCQR",
        "07_Exp32_N55_DRCQR",
        "08_Exp31_N55_DRCQR",
        "09_Exp31_N57_DRCQR",
        "10_Exp32_N57_DRCQR",
        "11_Exp31_N53_DRCQR",
        "12_Exp32_N53_DRCQR",
        "13_Exp32_N52_DRCQR",
        "14_Exp31_N52_DRCQR",
    ],
    "core8": [
        "01_R18_DRCQR_BaseR18",
        "01b_R18_DRCQR_Legacy",
        "02_HRNet_DRCQR",
        "03_Exp31_DRCQR",
        "04_Exp32_DRCQR",
        "05_Exp31_N51_DRCQR",
        "06_Exp32_N51_DRCQR",
        "07_Exp32_N55_DRCQR",
    ],
}


def resolve_effective_device(device_arg: str) -> str:
    """
    Safely align `--device` with `CUDA_VISIBLE_DEVICES` so `ultralytics.utils.torch_utils.select_device`
    (line 116: `os.environ['CUDA_VISIBLE_DEVICES'] = device`) never overwrites an isolated physical GPU
    back onto physical GPU 0.
    """
    dev = str(device_arg).strip()
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis and "," not in vis and dev == "0" and vis not in ("0", "-1"):
        return vis
    return dev


def pin_hrnet_pretrained() -> Optional[Path]:
    env_p = os.environ.get("RTHRNET_PRETRAINED", "").strip()
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    cand = REPO_ROOT / "weights" / "hrnetv2_w18-8cb57bb9.pth"
    if cand.is_file():
        os.environ["RTHRNET_PRETRAINED"] = str(cand)
        return cand
    return None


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


def build_train_kwargs(
    model_yaml: Path,
    data_yaml: Path,
    project_dir: Path,
    run_name: str,
    effective_recipe: str,
    effective_device: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    actual_batch = int(args.micro_batch) if args.micro_batch is not None else int(args.batch)
    if actual_batch != 8 and not args.allow_custom_batch:
        raise ValueError(
            f"[SAFETY LOCK] batch={actual_batch} detected, but batch=8 is locked for fair Base_R18 / Exp31_32 reproduction. "
            f"(Pass --allow-custom-batch only for smoke tests.)"
        )

    if effective_recipe == "exp31_legacy":
        def_warmup = 5.0
        def_mosaic = 0.0
        def_close_mosaic = 0
        def_det = False
    elif effective_recipe == "base_r18":
        def_warmup = 3.0
        def_mosaic = 1.0
        def_close_mosaic = 15
        def_det = True
    else:
        raise ValueError(f"Unknown recipe: {effective_recipe}")

    warmup_epochs = float(args.warmup_epochs) if args.warmup_epochs is not None else def_warmup
    mosaic = float(args.mosaic) if args.mosaic is not None else def_mosaic
    close_mosaic = int(args.close_mosaic) if args.close_mosaic is not None else def_close_mosaic
    deterministic = bool(args.deterministic) if args.deterministic is not None else def_det

    return {
        "data": str(data_yaml.resolve()),
        "epochs": int(args.epochs),
        "patience": 0,
        "batch": int(actual_batch),
        "imgsz": int(args.imgsz),
        "device": str(effective_device),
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
        "copy_paste": 0.0,
        "seed": int(args.seed),
        "deterministic": deterministic,
        "plots": True,
        "pretrained": False,
        "project": str(project_dir.resolve()),
        "name": run_name,
        "exist_ok": True,
    }


def resolve_recipe(model_key: str, recipe_arg: str) -> str:
    _, default_recipe, _ = MODEL_REGISTRY[model_key]
    if recipe_arg == "auto":
        return default_recipe
    return recipe_arg


def preflight_build(selected_models: List[str]) -> None:
    """Verify every queued model YAML + HRNet pretrained weight builds cleanly on CPU before GPU launch."""
    from RTDETR_Imp3_DRCQR.trainer import build_drcqr_model

    for m_key in selected_models:
        yaml_path, _, dcfg = MODEL_REGISTRY[m_key]
        if not yaml_path.is_file():
            raise SystemExit(f"[PREFLIGHT MISSING YAML] {m_key}: {yaml_path}")
        try:
            m = build_drcqr_model(str(yaml_path), nc=1, verbose=False, drcqr_cfg=dcfg)
            n_train = sum(p.numel() for p in m.parameters())
            m.eval().fuse(verbose=False)
            n_deploy = sum(p.numel() for p in m.parameters())
            del m
            print(f"  [PREFLIGHT OK] {m_key:<24} train_params={n_train:>9d} -> fused_deploy_params={n_deploy:>9d}", flush=True)
        except Exception as exc:
            raise SystemExit(f"[PREFLIGHT FAILED] {m_key}: {type(exc).__name__}: {exc}") from exc


def run_single_worker(model_key: str, args: argparse.Namespace, save_root: Path, data_yaml: Path) -> None:
    model_yaml, _, dcfg = MODEL_REGISTRY[model_key]
    effective_recipe = resolve_recipe(model_key, args.recipe)
    effective_device = resolve_effective_device(args.device)

    project_dir = save_root / args.dataset
    run_name = model_key if int(args.seed) == 0 else f"{model_key}_seed{args.seed}"
    out_dir = project_dir / run_name
    last_pt = out_dir / "weights" / "last.pt"

    if not args.force and is_exp_completed(out_dir, args.epochs):
        print(f"[SKIP] {model_key} already completed {args.epochs} epochs at `{out_dir}`.", flush=True)
        return

    kwargs = build_train_kwargs(
        model_yaml=model_yaml,
        data_yaml=data_yaml,
        project_dir=project_dir,
        run_name=run_name,
        effective_recipe=effective_recipe,
        effective_device=effective_device,
        args=args,
    )

    print("=" * 94, flush=True)
    print(f"[DR-CQR Worker] Dataset={args.dataset} | Model={model_key} | Recipe={effective_recipe}", flush=True)
    print(f"[Model YAML]    {model_yaml}", flush=True)
    print(f"[DRCQR Config]  {json.dumps(dcfg)}", flush=True)
    print(f"[Output Dir]    {out_dir}", flush=True)
    print(json.dumps(kwargs, indent=2, ensure_ascii=False), flush=True)
    print("=" * 94, flush=True)

    if not args.execute:
        print("[DRY-RUN] Verified configuration. Add `--execute` to start GPU training.", flush=True)
        return

    os.environ["PYTHONHASHSEED"] = str(args.seed)
    hr_w = pin_hrnet_pretrained()
    if hr_w is not None:
        print(f"[PRETRAINED] RTHRNET_PRETRAINED={hr_w}", flush=True)

    from ultralytics import RTDETR
    from RTDETR_Imp3_DRCQR.trainer import DRCQRTrainer

    DRCQRTrainer._drcqr_cfg = dict(dcfg)
    DRCQRTrainer._nr_aux_weight = args.aux_weight
    DRCQRTrainer._nr_diag_n52 = bool(args.diag_n52)

    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(
        model_key=model_key,
        model_yaml=str(model_yaml),
        dataset=args.dataset,
        recipe=effective_recipe,
        drcqr_cfg=dcfg,
        CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
        **kwargs,
    )
    (out_dir / "training_config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.resume and not args.force and last_pt.is_file():
        print(f"[RESUME] Resuming {model_key} in-place from `{last_pt}`...", flush=True)
        RTDETR(str(last_pt)).train(trainer=DRCQRTrainer, resume=str(last_pt), device=str(effective_device))
    else:
        RTDETR(str(model_yaml)).train(trainer=DRCQRTrainer, **kwargs)


def run_multi_gpu_queue(
    selected_models: List[str],
    gpus: List[str],
    args: argparse.Namespace,
    save_root: Path,
    data_yaml: Path,
) -> None:
    project_dir = save_root / args.dataset
    log_dir = project_dir / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 98, flush=True)
    print(
        f"[DR-CQR DYNAMIC QUEUE] Dataset={args.dataset} | GPUs={gpus} | RecipeMode={args.recipe} | Total={len(selected_models)}",
        flush=True,
    )
    print(f"[Resolved Data YAML]   {data_yaml}", flush=True)
    print(f"[Save Directory]       {project_dir}", flush=True)
    print("=" * 98, flush=True)

    pending: List[str] = []
    for m_key in selected_models:
        run_name = m_key if int(args.seed) == 0 else f"{m_key}_seed{args.seed}"
        out_dir = project_dir / run_name
        eff_recipe = resolve_recipe(m_key, args.recipe)
        yaml_path, _, dcfg = MODEL_REGISTRY[m_key]
        if not args.force and is_exp_completed(out_dir, args.epochs):
            print(f"  [DONE - SKIP] {m_key:<24} ({eff_recipe}) -> `{out_dir}`", flush=True)
            continue
        _ = build_train_kwargs(yaml_path, data_yaml, project_dir, run_name, eff_recipe, gpus[0], args)
        pending.append(m_key)
        flags = "+".join([k.split("_")[0].upper() for k, v in dcfg.items() if k.startswith("m") and v])
        print(f"  [QUEUED]      {m_key:<24} | recipe={eff_recipe:<12} | {flags} | yaml={yaml_path.name}", flush=True)

    if not args.execute:
        print("-" * 98, flush=True)
        print(f"[DRY-RUN] {len(pending)} experiment(s) verified. Add `--execute` to launch across GPUs {gpus}.", flush=True)
        return

    if not pending:
        print("[ALL COMPLETED] All requested models already reached target epochs.", flush=True)
        return

    pin_hrnet_pretrained()
    print("[PREFLIGHT] Verifying CPU build & zero-overhead fuse() across queued models...", flush=True)
    preflight_build(pending)

    free_gpus = list(gpus)
    running: Dict[str, Tuple[str, subprocess.Popen, Any, float]] = {}
    failed: List[Tuple[str, int]] = []
    queue = list(pending)

    try:
        while queue or running:
            while queue and free_gpus:
                gpu = free_gpus.pop(0)
                m_key = queue.pop(0)
                eff_recipe = resolve_recipe(m_key, args.recipe)
                log_path = log_dir / f"{m_key}.log"
                log_fh = open(log_path, "a", encoding="utf-8")

                cmd = [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    "--dataset",
                    args.dataset,
                    "--data",
                    str(data_yaml),
                    "--save-root",
                    str(save_root),
                    "--model",
                    m_key,
                    "--device",
                    str(gpu),
                    "--recipe",
                    eff_recipe,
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
                else:
                    cmd.append("--no-resume")
                if args.force:
                    cmd.append("--force")
                if args.allow_custom_batch:
                    cmd.append("--allow-custom-batch")
                if args.aux_weight is not None:
                    cmd.extend(["--aux-weight", str(args.aux_weight)])
                if args.diag_n52:
                    cmd.append("--diag-n52")

                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                env.setdefault("OMP_NUM_THREADS", "4")
                env.setdefault("MKL_NUM_THREADS", "4")
                env["PYTHONUNBUFFERED"] = "1"

                print(f"[LAUNCH]   GPU {gpu} -> {m_key} (recipe={eff_recipe}) | Log: `{log_path}`", flush=True)
                proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=log_fh, stderr=subprocess.STDOUT)
                running[gpu] = (m_key, proc, log_fh, time.time())

            time.sleep(3.0)
            for gpu in list(running.keys()):
                m_key, proc, log_fh, t0 = running[gpu]
                ret = proc.poll()
                if ret is not None:
                    log_fh.close()
                    mins = (time.time() - t0) / 60.0
                    del running[gpu]
                    free_gpus.append(gpu)
                    if ret == 0:
                        print(f"[FINISHED] GPU {gpu} <- {m_key} ({mins:.1f} min)", flush=True)
                    else:
                        print(
                            f"[FAILED]   GPU {gpu} <- {m_key} (exit={ret}, {mins:.1f} min) | See `{log_dir / (m_key + '.log')}`",
                            flush=True,
                        )
                        failed.append((m_key, ret))
    except KeyboardInterrupt:
        print("\n[INTERRUPTED] Terminating active training subprocesses...", flush=True)
        for _, (_, proc, log_fh, _) in running.items():
            proc.terminate()
            log_fh.close()
        sys.exit(130)

    if failed:
        sys.exit(f"[ERROR] {len(failed)} experiment(s) failed: {failed}")
    print("[ALL REQUESTED DR-CQR EXPERIMENTS COMPLETED SUCCESSFULLY]", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="DR-CQR Innovation 3 Single-GPU & Multi-GPU Dynamic Queue Trainer")
    p.add_argument("--dataset", type=str, default="DUT-Anti-UAV", choices=DATASETS)
    p.add_argument("--data", type=str, default="", help="Dataset YAML path (auto-resolved to absolute paths)")
    p.add_argument("--save-root", type=str, default="Final_Lishun_muchuan_model", help="Top-level output folder")
    p.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7", help="Comma-separated GPU IDs for dynamic queue")
    p.add_argument("--preset", type=str, default="main_all", choices=list(PRESETS.keys()))
    p.add_argument("--model", type=str, default="", choices=["", *MODEL_REGISTRY.keys()], help="Single worker model")
    p.add_argument("--models", type=str, default="", help="Comma-separated subset of model keys for queue mode")
    p.add_argument("--device", type=str, default="0", help="GPU ID for single `--model` mode")
    p.add_argument(
        "--recipe",
        type=str,
        default="auto",
        choices=["auto", "base_r18", "exp31_legacy"],
        help="`auto` (recommended): uses `base_r18` (mosaic=1.0, warmup=3.0) for R18 accuracy-boosted entry and `exp31_legacy` (mosaic=0.0, warmup=5.0) for HRNet/Exp31/Exp32/Necks",
    )
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--micro-batch", type=int, default=None)
    p.add_argument("--allow-custom-batch", action="store_true")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--lr0", type=float, default=1e-4)
    p.add_argument("--lrf", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=float, default=None)
    p.add_argument("--mosaic", type=float, default=None)
    p.add_argument("--close-mosaic", type=int, default=None)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--deterministic", dest="deterministic", action="store_true", default=None)
    p.add_argument("--no-deterministic", dest="deterministic", action="store_false")
    p.add_argument("--aux-weight", type=float, default=None, help="Optional N53 aux_weight override")
    p.add_argument("--diag-n52", action="store_true", help="Enable N52 conflict cosine logging")
    p.add_argument("--resume", dest="resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--force", action="store_true")
    p.add_argument("--execute", action="store_true", help="Required flag to launch actual GPU training")
    args = p.parse_args()

    save_root = Path(args.save_root)
    if not save_root.is_absolute():
        save_root = (REPO_ROOT / save_root).resolve()

    data_yaml = resolve_abs_dataset_yaml(args.dataset, args.data, out_root=save_root)

    if args.model:
        run_single_worker(args.model, args, save_root, data_yaml)
        return

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpus:
        p.error("--gpus must specify at least one GPU ID")

    if args.models:
        selected = [m.strip() for m in args.models.split(",") if m.strip()]
        unknown = [m for m in selected if m not in MODEL_REGISTRY]
        if unknown:
            p.error(f"Unknown model key(s): {unknown}. Valid keys: {list(MODEL_REGISTRY.keys())}")
    else:
        selected = list(PRESETS[args.preset])

    run_multi_gpu_queue(selected, gpus, args, save_root, data_yaml)


if __name__ == "__main__":
    main()
