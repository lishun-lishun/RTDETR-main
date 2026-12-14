"""One independent FP32 scratch job for the dual-stream 2x2x2 factorial suite.

Locks ultralytics/cfg/anti_detr_default.yaml (100% pure scratch, FP32, TF32 off, batch=8,
accumulate=1, AdamW lr0=1e-4, lrf=1.0, warmup=2000 iters, deterministic=True, seed=0).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_Geometry_8Backbones_Suite.runtime import DATASETS, bind_gpu, cuda_fp32, dataset_config, write_data
from UAV_Geometry_8Backbones_Suite.train_single_exp import run_lock, run_parent
from UAV_R18_DualStream_Suite import specs
from UAV_Scratch_8_Suite.train_single_exp import prepare, recipe, verify_args, verify_results


def train(args):
    name = args.exp
    cfg = specs.model_file(name)
    parent = run_parent(args.project, args.dataset, args.smoke)
    locked = recipe(args.smoke)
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
            recipe=verify_args(run, args.smoke),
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
            print(f"[LOCK] scratch FP32 | TF32 off | batch=8 | aux={specs.uses_aux(name)} | head={t.head_hash}",
                  flush=True)

        trainer.add_callback("on_pretrain_routine_end", check)
        trainer.train()
        verify_results(run, args.smoke)
        audit["completed"] = True
        (run / "recipe_check.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print(f"[VERIFIED] {run}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--exp", required=True, type=specs.canonical)
    p.add_argument("--device", default="0")
    p.add_argument("--project", type=Path, default=specs.PROJECT)
    p.add_argument("--dataset", choices=DATASETS, default=DATASETS[0])
    p.add_argument("--data", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--force-restart", action="store_true", help="Archive only this run, then start clean")
    p.add_argument("--execute", action="store_true")
    train(p.parse_args())


if __name__ == "__main__":
    main()
