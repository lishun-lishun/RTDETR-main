"""One independent FP32 training job. YAML-only construction, never resume or transfer weights."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_Geometry_8Backbones_Suite.runtime import DATASETS, bind_gpu, cuda_fp32, dataset_config, write_data
from UAV_Geometry_8Backbones_Suite.train_single_exp import run_lock, run_parent
from UAV_Scratch_8_Suite import specs
from UAV_Scratch_8_Suite.specs import ROOT

RECIPE_FILE = ROOT / "ultralytics/cfg/anti_detr_default.yaml"
ANTI_DETR_RECIPE = dict(
    epochs=150, patience=0, batch=8, imgsz=640, cache=False, workers=4,
    pretrained=False, optimizer="AdamW", seed=0, deterministic=True, cos_lr=False,
    close_mosaic=0, amp=False, lr0=0.0001, lrf=1.0, momentum=0.9, weight_decay=0.0001,
    warmup_epochs=2000, warmup_momentum=0.8, warmup_bias_lr=0.0,
    max_det=300, mosaic=0.0, mixup=0.0, copy_paste=0.0,
)


def recipe(smoke=False):
    raw = yaml.safe_load(RECIPE_FILE.read_text(encoding="utf-8"))
    # Like the original 10Backbones R18 launcher, train on a real batch of eight.
    # micro_batch and test_batch belong to the separate accumulation wrapper.
    expected = dict(ANTI_DETR_RECIPE, micro_batch=2, test_batch=16)
    if raw != expected:
        raise ValueError(f"Unexpected anti_detr_default.yaml: {raw}")
    return dict(ANTI_DETR_RECIPE, epochs=2 if smoke else 150, half=False, resume=False,
                gradient_accumulation=1, plots=True)


def verify_args(run, smoke):
    actual = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
    locked = recipe(smoke)
    diff = {k: (actual.get(k), v) for k, v in locked.items()
            if actual.get(k) != v or isinstance(actual.get(k), bool) != isinstance(v, bool)}
    if diff or Path(actual["model"]).name != run.name + ".yaml":
        raise RuntimeError(f"{run.name}: model={actual['model']}, recipe mismatch (actual, expected) {diff}")
    return {k: actual[k] for k in locked}


def verify_results(run, smoke):
    args = verify_args(run, smoke)
    with (run / "results.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, skipinitialspace=True))
    if [int(r["epoch"]) for r in rows] != list(range(1, args["epochs"] + 1)):
        raise RuntimeError(f"Wrong epoch sequence: {run}")
    if not all(math.isfinite(float(x)) for row in rows for x in row.values()):
        raise RuntimeError(f"Non-finite results: {run}")
    for file in ("best.pt", "last.pt"):
        if not (run / "weights" / file).stat().st_size:
            raise RuntimeError(f"Empty {file} in {run}")
    return args


def prepare(parent, name, force, experiments=specs.EXPERIMENTS):
    run = parent / name
    if (name not in experiments or run.resolve() != run or run.is_symlink()
            or run == ROOT or run in ROOT.parents):
        raise ValueError(f"Unsafe run directory: {run}")
    if run.exists() and any(run.iterdir()):
        if not force:
            raise FileExistsError(f"{run}: scratch runs never resume or append. Use a new --project or --force-restart.")
        archive = parent / "_previous"
        if archive.resolve() != archive:
            raise ValueError(f"Invalid backup path: {archive}")
        archive.mkdir(exist_ok=True)
        backup = archive / f"{name}_{time.time_ns()}"
        run.rename(backup)
        print(f"[ARCHIVE] {backup}", flush=True)
    run.mkdir(exist_ok=True, parents=True)
    return run


def train(args, suite=specs):
    name = args.exp
    cfg = suite.model_file(name)
    parent = run_parent(args.project, args.dataset, args.smoke)
    locked = recipe(args.smoke)
    data = dataset_config(args.dataset, args.data)
    if len(data["names"]) != 1:
        raise ValueError("This suite compares single-class detectors")
    print(f"[PLAN] {cfg.name} -> {parent / name} {locked}", flush=True)
    if not args.execute:
        return
    gpu = bind_gpu(args.device)
    import torch
    from ultralytics.models.rtdetr.train import RTDETRTrainer
    from UAV_Scratch_8_Suite.model import build, digest, validate_graph

    cuda_fp32()
    with run_lock(parent, name):
        run = prepare(parent, name, args.force_restart, suite.EXPERIMENTS)
        resolved = write_data(data, run / "_data", args.smoke)

        class ScratchTrainer(RTDETRTrainer):
            def setup_model(self):
                # Do not enter the generic .pt / resume path, even if an old checkpoint exists.
                if self.args.pretrained or self.args.resume or self.resume or Path(self.model).resolve() != cfg:
                    raise RuntimeError("Only a new model built from this experiment's YAML is allowed")
                self.model = build(name, suite)
                self.head_hash = digest(validate_graph(self.model, name, suite))
                return None

            def build_dataset(self, img_path, mode="val", batch=None):
                # The label scanner may create common cache files even with cache=False.
                with run_lock(parent, f"labels-{mode}", wait=True):
                    return super().build_dataset(img_path, mode, batch)

        trainer = ScratchTrainer(overrides=dict(locked, model=str(cfg), data=str(resolved),
                                               project=str(parent), name=name, device="", exist_ok=True))
        if trainer.save_dir.resolve() != run:
            raise RuntimeError(f"Unexpected output directory: {trainer.save_dir}")
        audit = dict(experiment=name, smoke=args.smoke, dataset=data, gpu=gpu,
                     device=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                     recipe=verify_args(run, args.smoke), source="random", completed=False)

        def check(t):
            if (t.start_epoch != 0 or t.amp or t.scaler.is_enabled() or t.accumulate != 1 or t.batch_size != 8
                    or t.train_loader.batch_size != 8 or t.args.workers != 4 or t.args.resume or t.args.pretrained
                    or torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32
                    or not torch.are_deterministic_algorithms_enabled()
                    or any(p.dtype != torch.float32 for p in t.model.parameters())
                    or not isinstance(t.optimizer, torch.optim.AdamW)
                    or any(g["betas"] != (0.9, 0.999) for g in t.optimizer.param_groups)
                    or max(g["weight_decay"] for g in t.optimizer.param_groups) != locked["weight_decay"]):
                raise RuntimeError("Runtime violates the scratch FP32 protocol")
            audit.update(initial_head_sha256=t.head_hash, tf32=False, amp=False, accumulation=t.accumulate,
                         train_params=sum(p.numel() for p in t.model.parameters()), start_epoch=t.start_epoch,
                         train_images=len(t.train_loader.dataset), val_images=len(t.test_loader.dataset))
            (run / "recipe_check.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
            print(f"[LOCK] scratch, FP32, TF32 off, batch=8, AdamW beta1=0.9, head={t.head_hash}", flush=True)

        trainer.add_callback("on_pretrain_routine_end", check)
        trainer.train()
        verify_results(run, args.smoke)
        audit["completed"] = True
        (run / "recipe_check.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print(f"[VERIFIED] {run}", flush=True)


def main(suite=specs):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--exp", required=True, type=suite.canonical)
    p.add_argument("--device", default="0")
    p.add_argument("--project", type=Path, default=suite.PROJECT)
    p.add_argument("--dataset", choices=DATASETS, default=DATASETS[0])
    p.add_argument("--data", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--force-restart", action="store_true", help="Archive only this run, then start clean")
    p.add_argument("--execute", action="store_true")
    train(p.parse_args(), suite)


if __name__ == "__main__":
    main()
