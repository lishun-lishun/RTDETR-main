"""Train one audited scratch experiment in a dedicated, non-overwriting directory."""

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from SURE_HNP_Suite.tools.generate import materialize
from SURE_HNP_Suite.training import attach_metrics, config_path, paired_model
from UAV_Geometry_8Backbones_Suite.runtime import (
    bind_gpu,
    cuda_fp32,
    dataset_config,
    write_data,
)
from UAV_Geometry_8Backbones_Suite.train_single_exp import run_lock
from UAV_Scratch_8_Suite.train_single_exp import recipe


def arguments():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--repo", type=Path, default=ROOT)
    exp = p.add_mutually_exclusive_group(required=True)
    exp.add_argument("--exp", help="E0 to E13 or full experiment name")
    exp.add_argument("--model", type=Path, help="Audited generated YAML only")
    p.add_argument("--data", type=Path, default=ROOT / "dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--project", type=Path, default=ROOT / "runs/SURE_HNP")
    p.add_argument("--device", default="0", help="Physical GPU when CUDA_VISIBLE_DEVICES is unset")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, choices=[8], default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke", action="store_true", help="Two epochs, isolated 24 train / 2 val images")
    p.add_argument(
        "--execute", action="store_true", help="Run training. Default validates and prints the plan."
    )
    return p.parse_args()


def check_runtime(t, locked, run, cfg):
    import torch

    actual = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
    diff = {
        k: (actual.get(k), v)
        for k, v in locked.items()
        if actual.get(k) != v or isinstance(actual.get(k), bool) != isinstance(v, bool)
    }
    if diff or Path(actual["model"]).resolve() != cfg:
        raise RuntimeError(f"args.yaml mismatch {diff}, model={actual['model']}")
    if (
        t.start_epoch != 0
        or t.amp
        or t.scaler.is_enabled()
        or t.accumulate != 1
        or t.train_loader.batch_size != 8
        or t.ema is None
        or t.device.index != 0
        or torch.backends.cudnn.allow_tf32
        or torch.backends.cuda.matmul.allow_tf32
        or not torch.are_deterministic_algorithms_enabled()
        or any(p.dtype != torch.float32 for p in t.model.parameters())
    ):
        raise RuntimeError("Expected scratch single-device FP32, deterministic, EMA, batch=8")
    groups = t.optimizer.param_groups
    if (
        not isinstance(t.optimizer, torch.optim.AdamW)
        or any(g["betas"] != (locked["momentum"], 0.999) for g in groups)
        or max(g["weight_decay"] for g in groups) != locked["weight_decay"]
    ):
        raise RuntimeError("Optimizer mismatch")
    opt = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
    params = [p for p in t.model.parameters() if p.requires_grad]
    if {id(p) for p in params} != set(opt) or len(opt) != sum(len(g["params"]) for g in groups):
        raise RuntimeError("Unexpected frozen, missing or repeated parameters")
    return dict(
        initial_native_sha256=t.native_hash,
        recipe=locked,
        model=cfg.name,
        train_images=len(t.train_loader.dataset),
        val_images=len(t.test_loader.dataset),
        train_params=sum(p.numel() for p in params),
        tf32=False,
        ema=True,
        gpu=os.environ["CUDA_VISIBLE_DEVICES"],
        device=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        sure_weight_decay={n: opt[id(p)] for n, p in t.model.model[6].named_parameters()}
        if t.model.yaml.get("sure_hnp")
        else {},
    )


def main():
    a = arguments()
    if a.repo.resolve() != ROOT or a.epochs < 1 or a.seed < 0 or (a.workers != 4 and not a.smoke):
        raise ValueError("Expected local repo, a positive training duration, seed >= 0 and 4 workers")
    materialize(check=True)
    cfg = config_path(a.exp or a.model.stem)
    if a.model and a.model.resolve() != cfg:
        raise ValueError(f"Only generated models are accepted: {cfg}")
    locked = dict(recipe(a.smoke), epochs=2 if a.smoke else a.epochs, seed=a.seed, workers=a.workers)
    project = a.project.resolve()
    if a.smoke:
        project = project / "_smoke"
    name = f"{cfg.stem}_seed{a.seed}_e{locked['epochs']}"
    run = project / name
    data = dataset_config(a.data.stem, a.data)
    if data["nc"] != 1:
        raise ValueError("This suite requires a single class")
    if run.exists():
        raise FileExistsError(f"Output exists. Choose a new project: {run}")
    print(f"[PLAN] {cfg.name} -> {run} | train={data['train']} | {locked}", flush=True)
    if not a.execute:
        return
    gpu = bind_gpu(a.device)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    from ultralytics.models.rtdetr.train import RTDETRTrainer

    cuda_fp32()
    with run_lock(project, name):
        run.mkdir(exist_ok=False)
        resolved = write_data(data, run / "_data", a.smoke)

        class SureTrainer(RTDETRTrainer):
            def setup_model(self):
                if (
                    self.args.resume
                    or self.resume
                    or self.args.pretrained
                    or Path(self.model).resolve() != cfg
                ):
                    raise RuntimeError("This entry point only accepts a fresh configuration")
                self.model, self.native_hash = paired_model(cfg, a.seed)
                return None

            def build_dataset(self, img_path, mode="val", batch=None):
                with run_lock(project, f"labels-{mode}", wait=True):
                    return super().build_dataset(img_path, mode, batch)

        trainer = SureTrainer(
            overrides=dict(
                locked,
                model=str(cfg),
                project=str(project),
                name=name,
                exist_ok=True,
                data=str(resolved),
                device="",
            )
        )
        if trainer.save_dir.resolve() != run:
            raise RuntimeError(trainer.save_dir)
        attach_metrics(trainer)
        audit = run / "recipe_check.json"
        state = dict(completed=False, smoke=a.smoke)

        def verify(t):
            state.update(check_runtime(t, locked, run, cfg))
            audit.write_text(json.dumps(state, indent=2), encoding="utf-8")
            print(f"[SURE] GPU={gpu}, R18 SHA256={t.native_hash}, fresh FP32", flush=True)

        trainer.add_callback("on_pretrain_routine_end", verify)
        trainer.train()
        with (run / "results.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f, skipinitialspace=True))
        if [int(r["epoch"]) for r in rows] != list(range(1, locked["epochs"] + 1)) or any(
            not math.isfinite(float(v)) for row in rows for v in row.values()
        ):
            raise RuntimeError("Invalid results.csv")
        for key in ("best", "last"):
            if not (run / "weights" / f"{key}.pt").stat().st_size:
                raise RuntimeError(key)
        if cfg != config_path("E0"):
            history = [json.loads(s) for s in (run / "sure_metrics.jsonl").read_text().splitlines()]
            if [r["epoch"] for r in history] != list(range(1, len(rows) + 1)) or any(
                r["batches"] != len(trainer.train_loader) for r in history
            ):
                raise RuntimeError("Incomplete SURE epoch diagnostics")
        state.update(completed=True)
        audit.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(f"[VERIFIED] {run}", flush=True)


if __name__ == "__main__":
    main()
