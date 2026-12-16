"""Single-GPU launcher using the selected backbone's reproduction recipe."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

try:
    from RTDETR_Neck_Rebuild._env import bootstrap_env
except ImportError:
    from _env import bootstrap_env

ROOT = bootstrap_env()

from RTDETR_Neck_Rebuild.generate_configs import PARENTS, VARIANTS, variants_for

LEGACY_RECIPE = {"warmup_epochs": 5.0, "mosaic": 0.0, "close_mosaic": 0, "deterministic": False}
LEGACY_SAVE_ROOT = "runs/neck_rebuild_exp31_legacy"


def main():
    p = argparse.ArgumentParser(description="RTDETR_Neck_Rebuild single-GPU trainer")
    p.add_argument("--backbone", choices=PARENTS, required=True)
    p.add_argument("--variant", choices=(*VARIANTS, "n51_160"), required=True)
    p.add_argument("--dataset", default="DUT-Anti-UAV", choices=["DUT-Anti-UAV", "Det-Fly", "TIB-Net", "NPS-Drones"])
    p.add_argument("--data", default="", help="Dataset YAML path (default: auto-resolve via train_final_suite)")
    p.add_argument("--save-root", help="Top-level output directory (Exp31/Exp32 default: runs/neck_rebuild_exp31_legacy)")
    p.add_argument("--device", default="0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--micro-batch", type=int, default=None, help="Alias for --batch")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--lr0", type=float, default=1e-4)
    p.add_argument("--lrf", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=float)
    p.add_argument("--mosaic", type=float)
    p.add_argument("--close-mosaic", type=int)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--deterministic", dest="deterministic", action="store_true", default=None)
    p.add_argument("--no-deterministic", dest="deterministic", action="store_false")
    p.add_argument("--aux-weight", type=float, default=None, help="Optional N53 aux_weight override (e.g. 0.0 for aux=0 control)")
    p.add_argument("--diag-n52", action="store_true", help="Log detached N52 cosine/conflict diagnostics per epoch")
    p.add_argument("--resume", action="store_true", help="Resume from <save_root>/<dataset>/<run_name>/weights/last.pt")
    p.add_argument("--execute", action="store_true", help="Required flag to launch actual training")
    a = p.parse_args()
    if a.variant not in variants_for(a.backbone):
        p.error(f"--backbone {a.backbone} supports {', '.join(variants_for(a.backbone))}")
    if a.backbone == "r18":
        recipe = {"warmup_epochs": 3.0, "mosaic": 1.0, "close_mosaic": 15, "deterministic": True}
        default_save_root = "runs/neck_rebuild"
    else:
        recipe = LEGACY_RECIPE
        default_save_root = LEGACY_SAVE_ROOT
    a.save_root = a.save_root or default_save_root
    for key, default in recipe.items():
        if getattr(a, key) is None:
            setattr(a, key, default)

    cfg = ROOT / "RTDETR_Neck_Rebuild/configs" / f"{a.backbone}_{a.variant}.yaml"
    if not cfg.is_file():
        raise SystemExit(f"Missing model YAML: {cfg}")

    if a.data:
        data_yaml = Path(a.data)
        if not data_yaml.is_file():
            raise SystemExit(f"Missing data YAML: {data_yaml}")
        data_str = str(data_yaml.resolve())
    else:
        from RTDETR_Final_Paper_Suite.train_final_suite import resolve_dataset_yaml

        data_str = str(resolve_dataset_yaml(a.dataset, save_root=str(a.save_root)))

    save_root = Path(a.save_root)
    base_dir = save_root if save_root.is_absolute() else (ROOT / save_root)
    project_dir = base_dir / a.dataset
    run_name = f"{a.backbone}_{a.variant}_seed{a.seed}"
    if a.aux_weight is not None and a.variant.startswith("n53"):
        run_name = f"{run_name}_aux{str(a.aux_weight).replace('.', 'p')}"
    out_dir = project_dir / run_name
    last_pt = out_dir / "weights" / "last.pt"

    actual_batch = int(a.micro_batch) if a.micro_batch is not None else int(a.batch)
    kwargs = dict(
        data=data_str,
        epochs=int(a.epochs),
        patience=0,
        batch=actual_batch,
        imgsz=int(a.imgsz),
        device=str(a.device),
        workers=int(a.workers),
        optimizer="AdamW",
        lr0=float(a.lr0),
        lrf=float(a.lrf),
        momentum=0.9,
        weight_decay=float(a.weight_decay),
        warmup_epochs=float(a.warmup_epochs),
        cos_lr=True,
        amp=True,
        mosaic=float(a.mosaic),
        close_mosaic=int(a.close_mosaic),
        mixup=0.0,
        copy_paste=0.0,
        seed=int(a.seed),
        deterministic=bool(a.deterministic),
        plots=True,
        pretrained=False,
        project=str(project_dir),
        name=run_name,
        exist_ok=bool(a.resume),
    )

    print(
        json.dumps(
            dict(
                model=str(cfg),
                resume=bool(a.resume),
                aux_weight=a.aux_weight,
                diag_n52=bool(a.diag_n52),
                CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                **kwargs,
            ),
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )
    if not a.execute:
        print("[DRY-RUN] Add `--execute` to start training.", flush=True)
        return

    os.environ["PYTHONHASHSEED"] = str(a.seed)
    dev_str = str(a.device).strip().lower()
    if dev_str and dev_str not in ("cpu", "mps", "mps:0") and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.device).strip()

    import torch
    from ultralytics import RTDETR
    from RTDETR_Neck_Rebuild.trainer import RebuildTrainer

    if torch.cuda.is_available():
        print(f"[GPU] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} -> {torch.cuda.get_device_name(0)}", flush=True)

    RebuildTrainer._nr_aux_weight = a.aux_weight
    RebuildTrainer._nr_diag_n52 = bool(a.diag_n52)

    if a.resume:
        if not last_pt.is_file():
            raise SystemExit(f"--resume requested but missing checkpoint: {last_pt}")
        model = RTDETR(str(last_pt))
        saved_args = model.ckpt.get("train_args") or {}
        mismatches = [
            f"{key}: checkpoint={saved_args.get(key)!r}, requested={kwargs[key]!r}"
            for key in recipe if saved_args.get(key) != kwargs[key]
        ]
        if mismatches:
            raise SystemExit(
                f"Checkpoint recipe differs at {last_pt}: {'; '.join(mismatches)}. "
                "Use a fresh output directory or explicitly match the checkpoint's recipe."
            )
        print(f"[RESUME] Resuming training from {last_pt}", flush=True)
        model.train(trainer=RebuildTrainer, resume=str(last_pt), device=str(a.device))
    else:
        if out_dir.exists():
            raise SystemExit(f"Output exists ({out_dir}); pass --resume or pick another --save-root / --seed.")
        RTDETR(str(cfg)).train(trainer=RebuildTrainer, **kwargs)


if __name__ == "__main__":
    main()
