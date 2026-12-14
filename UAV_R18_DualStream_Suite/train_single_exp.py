"""One independent FP32 scratch job for the dual-stream 2x2x2 factorial suite (default: 200 epochs).

Locks all optimization/augmentation fields of ultralytics/cfg/anti_detr_default.yaml while running
for 200 full epochs (patience=0, FP32, TF32 off, batch=8, accumulate=1, AdamW lr0=1e-4, lrf=1.0,
warmup=2000 iters, deterministic=True, seed=0).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_Geometry_8Backbones_Suite.runtime import DATASETS, bind_gpu, cuda_fp32, dataset_config, write_data
from UAV_Geometry_8Backbones_Suite.train_single_exp import run_lock, run_parent
from UAV_R18_DualStream_Suite import specs
from UAV_Scratch_8_Suite.train_single_exp import ANTI_DETR_RECIPE, RECIPE_FILE, prepare

DEFAULT_EPOCHS = 200


def recipe(smoke: bool = False, epochs: int = DEFAULT_EPOCHS) -> dict:
    if epochs < 1:
        raise ValueError(f"epochs must be positive, got {epochs}")
    raw = yaml.safe_load(RECIPE_FILE.read_text(encoding="utf-8"))
    expected = dict(ANTI_DETR_RECIPE, micro_batch=2, test_batch=16)
    if raw != expected:
        raise ValueError(f"Unexpected anti_detr_default.yaml: {raw}")
    target_epochs = 2 if smoke else int(epochs)
    return dict(
        ANTI_DETR_RECIPE,
        epochs=target_epochs,
        half=False,
        resume=False,
        gradient_accumulation=1,
        plots=True,
    )


def verify_args(run: Path, smoke: bool, epochs: int = DEFAULT_EPOCHS) -> dict:
    actual = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
    locked = recipe(smoke, epochs=epochs)
    diff = {
        k: (actual.get(k), v)
        for k, v in locked.items()
        if actual.get(k) != v or isinstance(actual.get(k), bool) != isinstance(v, bool)
    }
    if diff or Path(actual["model"]).name != run.name + ".yaml":
        raise RuntimeError(f"{run.name}: model={actual['model']}, recipe mismatch (actual, expected) {diff}")
    return {k: actual[k] for k in locked}


def verify_results(run: Path, smoke: bool, epochs: int = DEFAULT_EPOCHS) -> dict:
    args = verify_args(run, smoke, epochs=epochs)
    with (run / "results.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, skipinitialspace=True))
    if [int(r["epoch"]) for r in rows] != list(range(1, args["epochs"] + 1)):
        raise RuntimeError(f"Wrong epoch sequence in {run}: expected 1..{args['epochs']}, got {len(rows)} rows")
    if not all(math.isfinite(float(x)) for row in rows for x in row.values()):
        raise RuntimeError(f"Non-finite results in {run}")
    for file in ("best.pt", "last.pt"):
        if not (run / "weights" / file).stat().st_size:
            raise RuntimeError(f"Empty {file} in {run}")
    return args


def train(args):
    name = args.exp
    cfg = specs.model_file(name)
    parent = run_parent(args.project, args.dataset, args.smoke)
    locked = recipe(args.smoke, epochs=args.epochs)
    data = dataset_config(args.dataset, args.data)
    if len(data["names"]) != 1:
        raise ValueError("This suite compares single-class detectors")
    print(f"[PLAN] {cfg.name} aux={specs.uses_aux(name)} -> {parent / name} {locked}", flush=True)
    if not args.execute:
        return
    gpu = bind_gpu(args.device)
    import torch
    from ultralytics.models.rtdetr.train import RTDETRTrainer
    from UAV_R18_DualStream_Suite.model import AUX_WEIGHT, build, digest, validate_graph

    cuda_fp32()
    with run_lock(parent, name):
        run = prepare(parent, name, args.force_restart, specs.EXPERIMENTS)
        resolved = write_data(data, run / "_data", args.smoke)

        class DualStreamTrainer(RTDETRTrainer):
            def setup_model(self):
                if self.args.pretrained or self.args.resume or self.resume or Path(self.model).resolve() != cfg:
                    raise RuntimeError("Only a new model built from this experiment's YAML is allowed")
                self.model = build(name)
                self.head_hash = digest(validate_graph(self.model, name, specs))
                return None

            def build_dataset(self, img_path, mode="val", batch=None):
                with run_lock(parent, f"labels-{mode}", wait=True):
                    return super().build_dataset(img_path, mode, batch)

        trainer = DualStreamTrainer(overrides=dict(
            locked, model=str(cfg), data=str(resolved),
            project=str(parent), name=name, device="", exist_ok=True,
        ))
        if trainer.save_dir.resolve() != run:
            raise RuntimeError(f"Unexpected output directory: {trainer.save_dir}")
        audit = dict(
            experiment=name,
            smoke=args.smoke,
            dataset=data,
            gpu=gpu,
            device=torch.cuda.get_device_name(0),
            torch=str(torch.__version__),
            recipe=verify_args(run, args.smoke, epochs=args.epochs),
            source="random",
            completed=False,
            factors=dict(zip(("phase", "dual", "aux"), specs.FACTORS[name])),
            aux_weight=AUX_WEIGHT if specs.uses_aux(name) else 0.0,
        )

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
            n_opt = sum(p.numel() for g in t.optimizer.param_groups for p in g["params"])
            n_model = sum(p.numel() for p in t.model.parameters() if p.requires_grad)
            if n_opt != n_model:
                raise RuntimeError(f"Optimizer covers {n_opt} of {n_model} trainable parameters")
            audit.update(
                initial_head_sha256=t.head_hash,
                tf32=False,
                amp=False,
                accumulation=t.accumulate,
                train_params=sum(p.numel() for p in t.model.parameters()),
                start_epoch=t.start_epoch,
                train_images=len(t.train_loader.dataset),
                val_images=len(t.test_loader.dataset),
            )
            (run / "recipe_check.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
            print(
                f"[LOCK] scratch FP32 | epochs={locked['epochs']} | TF32 off | batch=8 | "
                f"aux={specs.uses_aux(name)} | head={t.head_hash}",
                flush=True,
            )

        trainer.add_callback("on_pretrain_routine_end", check)
        trainer.train()
        verify_results(run, args.smoke, epochs=args.epochs)
        audit["completed"] = True
        (run / "recipe_check.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print(f"[VERIFIED] {run}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--exp", required=True, type=specs.canonical)
    p.add_argument("--device", default="0")
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    p.add_argument("--project", type=Path, default=specs.PROJECT)
    p.add_argument("--dataset", choices=DATASETS, default=DATASETS[0])
    p.add_argument("--data", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--force-restart", action="store_true", help="Archive only this run, then start clean")
    p.add_argument("--execute", action="store_true")
    train(p.parse_args())


if __name__ == "__main__":
    main()
