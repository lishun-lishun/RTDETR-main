"""One isolated RT-DETR training run. All ten experiments use exactly the same recipe."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_Geometry_8Backbones_Suite.runtime import DATASETS, bind_gpu, cuda_fp32, dataset_config, write_data
from UAV_Geometry_8Backbones_Suite.specs import DEFAULT_PROJECT, EXPERIMENTS, ROOT, canonical, model_file, model_yaml

# The requested AdamW beta1 is 0.937. The shared YAML's 0.9 is deliberately not inherited.
ANTI_DETR_RECIPE = dict(
    epochs=150,
    patience=0,
    batch=8,
    imgsz=640,
    workers=4,
    pretrained=False,
    optimizer="AdamW",
    lr0=0.0001,
    lrf=1.0,
    momentum=0.937,
    weight_decay=0.0001,
    warmup_epochs=2000,
    warmup_momentum=0.8,
    warmup_bias_lr=0.0,
    cos_lr=False,
    amp=False,
    mosaic=0.0,
    close_mosaic=0,
    mixup=0.0,
    copy_paste=0.0,
    max_det=300,
    deterministic=True,
    seed=0,
    plots=True,
)


def recipe(smoke=False):
    locked = dict(ANTI_DETR_RECIPE, cache=False, gradient_accumulation=1, half=False, resume=False)
    if smoke:
        locked["epochs"] = 2
    return locked


def verify_args(run, smoke=False):
    actual = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
    changes = {k: (actual.get(k), v) for k, v in recipe(smoke).items()
               if actual.get(k) != v or isinstance(actual.get(k), bool) != isinstance(v, bool)}
    if changes:
        raise RuntimeError(f"args.yaml differs from locked recipe (actual, expected): {changes}")
    if Path(actual["model"]).stem != run.name:
        raise RuntimeError(f"Wrong model for {run.name}: {actual['model']}")
    return {k: actual[k] for k in recipe(smoke)}


def verify_results(run, smoke=False):
    verified = verify_args(run, smoke)
    with (run / "results.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, skipinitialspace=True))
    epochs = [int(row["epoch"]) for row in rows]
    if epochs != list(range(1, verified["epochs"] + 1)):
        raise RuntimeError(f"Non-contiguous or incomplete results.csv in {run}: {epochs}")
    for row in rows:
        if not all(math.isfinite(float(v)) for k, v in row.items() if k.startswith(("train/", "val/"))):
            raise RuntimeError(f"Non-finite loss in {run} at epoch {row['epoch']}")
    for weight in ("last.pt", "best.pt"):
        if not (run / "weights" / weight).is_file():
            raise RuntimeError(f"Missing {weight} under {run}")
    return verified


def check_runtime(trainer):
    import torch
    if (trainer.amp or trainer.scaler.is_enabled() or trainer.accumulate != 1 or trainer.batch_size != 8
            or trainer.train_loader.batch_size != 8 or trainer.args.workers != 4
            or torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32
            or not torch.are_deterministic_algorithms_enabled()
            or any(p.dtype != torch.float32 for p in trainer.model.parameters())):
        raise RuntimeError("Actual trainer violates FP32, determinism, batch or accumulation requirements")
    if not isinstance(trainer.optimizer, torch.optim.AdamW) or any(
            group["betas"][0] != ANTI_DETR_RECIPE["momentum"] for group in trainer.optimizer.param_groups):
        raise RuntimeError("Expected AdamW with beta1=0.937")
    print("[LOCK] FP32, TF32 off, AMP off, batch=8, accumulation=1, AdamW beta1=0.937", flush=True)


@contextmanager
def run_lock(parent, name, *, wait=False):
    """An OS lock outside the output dir also protects against overlapping force-restarts."""
    parent.mkdir(parents=True, exist_ok=True)
    with (parent / f".{name}.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                while True:
                    try:
                        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except PermissionError:
                        if not wait:
                            raise
                        time.sleep(0.25)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"{name} is already running in {parent}") from exc
        yield


def prepare_run(parent, name, force=False, smoke=False):
    """Only a named direct experiment child is ever removed. No recursive project cleanup."""
    if name not in EXPERIMENTS:
        raise ValueError(f"Invalid experiment directory {name}")
    parent = parent.resolve()
    run = parent / name
    if run.is_symlink() or run.resolve() != run or run == ROOT or run in ROOT.parents:
        raise RuntimeError(f"Unsafe output path {run}")
    if run.exists() and force:
        shutil.rmtree(run)
    if run.exists() and any(run.iterdir()):
        try:
            verify_results(run, smoke)
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            raise RuntimeError(f"Refusing to append to {run}. Inspect it or use --force-restart.") from exc
        print(f"[SKIP] Verified completed run {run}")
        return None
    run.mkdir(parents=True, exist_ok=True)
    return run


def run_parent(project, dataset, smoke):
    if dataset not in DATASETS:
        raise ValueError(dataset)
    root = Path(project).resolve()
    folder = (root / "_smoke" if smoke else root) / dataset
    if folder.resolve() != folder:
        raise RuntimeError(f"Unexpected linked dataset directory {folder}")
    return folder


def train(args):
    name = canonical(args.exp)
    parent = run_parent(args.project, args.dataset, args.smoke)
    cfg = model_file(name)
    if yaml.safe_load(cfg.read_text(encoding="utf-8")) != yaml.safe_load(model_yaml(name)):
        raise RuntimeError(f"{cfg} no longer matches the locked model template")
    locked = recipe(args.smoke)
    print(f"[PLAN] {parent / name} device={args.device} {locked}", flush=True)
    if not args.execute:
        return
    bind_gpu(args.device)
    from ultralytics.models.rtdetr.train import RTDETRTrainer
    from UAV_Geometry_8Backbones_Suite.install import install

    install(check=True)
    cuda_fp32()
    data = dataset_config(args.dataset, args.data)
    with run_lock(parent, name):
        run = prepare_run(parent, name, args.force_restart, args.smoke)
        if run is None:
            return
        resolved = write_data(data, run / "_data", args.smoke)
        class GeometryTrainer(RTDETRTrainer):
            def build_dataset(self, img_path, mode="val", batch=None):
                # This fork writes shared labels/*.cache.npy even with cache=False.
                # Serialize only scanning/cache creation, never the training loop.
                with run_lock(parent, f"labels-{mode}", wait=True):
                    return super().build_dataset(img_path, mode, batch)

        trainer = GeometryTrainer(overrides=dict(
            model=str(cfg), data=str(resolved), project=str(parent), name=name,
            device="", exist_ok=True, **locked,
        ))
        if trainer.save_dir.resolve() != run:
            raise RuntimeError(f"Unexpected training directory: {trainer.save_dir}")
        verify_args(run, args.smoke)
        trainer.add_callback("on_pretrain_routine_end", check_runtime)
        trainer.train()
        verified = verify_results(run, args.smoke)
        report = dict(experiment=name, smoke=args.smoke, args=verified,
                      device=os.environ["CUDA_VISIBLE_DEVICES"], tf32=False,
                      train_images=len(trainer.train_loader.dataset), val_images=len(trainer.test_loader.dataset))
        (run / "recipe_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[VERIFIED] {run / 'args.yaml'} {verified}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--exp", required=True, type=canonical)
    parser.add_argument("--device", default="0")
    parser.add_argument("--dataset", choices=DATASETS, default=DATASETS[0])
    parser.add_argument("--data")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--smoke", action="store_true", help="2 epochs on 24 train + 2 val images under _smoke/")
    parser.add_argument("--force-restart", action="store_true", help="Remove only this experiment before training")
    parser.add_argument("--execute", action="store_true", help="Without this flag only print a plan")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
