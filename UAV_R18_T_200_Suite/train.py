"""A single worker for the fixed R18/T1/T8 experiment. Default is plan only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import shutil
import time
from pathlib import Path

from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, cuda_fp32, write_data
from UAV_Geometry_8Backbones_Suite.train_single_exp import run_lock
from UAV_R18_T_Suite import specs

from .protocol import (NAMES, SOURCES, SPLITS, WEIGHTS, check_args, check_sources, dataset,
                       history, json_file, selected, settings, sha)


def split_signature(ds, expected):
    if len(ds) != expected:
        raise ValueError(f"Wrong split size: {len(ds)} != {expected}")
    digest = hashlib.sha256()
    for file, labels in zip(ds.im_files, ds.labels, strict=True):
        digest.update(Path(file).name.encode("utf-8") + b"\0")
        for k in ("cls", "bboxes"):
            digest.update(labels[k].tobytes())
    return {"images": len(ds), "ordered_files_and_labels_sha256": digest.hexdigest()}


class ValidationLog:
    """Reads the exact trainer fitness, after saving. Never reselect using rounded CSV metrics."""
    def __init__(self, run, smoke):
        self.run = run
        self.cut = 1 if smoke else 150
        self.best_epoch = self.cut_epoch = None

    def begin(self, trainer):
        self.started = time.monotonic()

    def record(self, trainer):
        epoch = trainer.epoch + 1
        if trainer.stop and epoch < trainer.epochs:
            raise RuntimeError("Unexpected early stop")
        box = trainer.validator.metrics.box
        row = dict(epoch=epoch, Precision=float(box.mp), Recall=float(box.mr),
                   AP50=float(box.map50), AP75=float(box.map75), AP50_95=float(box.map),
                   fitness=float(trainer.fitness), seconds=time.monotonic() - self.started)
        if not all(math.isfinite(x) for x in row.values()):
            raise ValueError(f"Non-finite validation at epoch {epoch}")
        if abs(0.1 * row["AP50"] + 0.9 * row["AP50_95"] - row["fitness"]) > 1e-5:
            raise ValueError("Host selection rule changed")
        if trainer.best_fitness == trainer.fitness:
            self.best_epoch = epoch
        if epoch == self.cut:
            # The native save has already finished, including a possible new best at this epoch.
            self.cut_epoch = self.best_epoch
            snapshot = self.run / "weights" / WEIGHTS[0]
            with trainer.best.open("rb") as src, snapshot.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            print(f"[SNAPSHOT] best through {epoch} = epoch {self.best_epoch}", flush=True)
        with (self.run / "validation.csv").open("a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if epoch == 1:
                w.writeheader()
            w.writerow(row)


def train(args, data, locked):
    gpu = bind_gpu(args.device)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import torch
    from ultralytics.models.rtdetr.train import RTDETRTrainer
    from ultralytics.utils.torch_utils import strip_optimizer
    from UAV_Scratch_8_Suite.model import build, digest, validate_graph

    cuda_fp32()
    key = args.model
    name = NAMES[key]
    cfg = specs.model_file(name)
    root = args.run.resolve()
    run = root / name
    run.mkdir(parents=True, exist_ok=False)
    resolved = write_data(data, run / "_data", args.smoke)

    class ComparisonTrainer(RTDETRTrainer):
        def setup_model(self):
            if self.args.pretrained or self.args.resume or self.resume or Path(self.model).resolve() != cfg:
                raise ValueError("Only random initialization of the original YAML is permitted")
            self.model = build(name, specs)
            self.head_hash = digest(validate_graph(self.model, name, specs))
            return None

        def build_dataset(self, img_path, mode="val", batch=None):
            with run_lock(root, "labels-" + mode, wait=True):
                return super().build_dataset(img_path, mode, batch)

    trainer = ComparisonTrainer(overrides=dict(locked, model=str(cfg), data=str(resolved),
                                              project=str(root), name=name, exist_ok=True, device=""))
    if trainer.save_dir.resolve() != run:
        raise RuntimeError(f"Unexpected output directory: {trainer.save_dir}")
    check_args(run, args.smoke)
    log = ValidationLog(run, args.smoke)
    audit = dict(model=key, source="random", recipe=locked, smoke=args.smoke, completed=False,
                 dataset=data, gpu=gpu, torch=str(torch.__version__), device=torch.cuda.get_device_name(0),
                 sources=SOURCES, selection="native validation fitness, latest tie")
    audit_path = run / "recipe_check.json"

    def verify(t):
        groups = t.optimizer.param_groups
        if (t.start_epoch != 0 or t.epochs != locked["epochs"] or t.amp or t.scaler.is_enabled()
                or t.args.resume or t.args.pretrained or not math.isinf(t.stopper.patience)
                or t.accumulate != 1 or t.train_loader.batch_size != 8 or t.args.workers != 4
                or t.ema is None or t.device.index != 0 or not torch.are_deterministic_algorithms_enabled()
                or torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32
                or any(p.dtype != torch.float32 for p in t.model.parameters())
                or not isinstance(t.optimizer, torch.optim.AdamW)
                or any(g["betas"] != (0.9, 0.999) or g["initial_lr"] != 0.0001 for g in groups)
                or max(g["weight_decay"] for g in groups) != 0.0001):
            raise RuntimeError("Training does not match the FP32 scratch protocol")
        criterion = t.model.init_criterion()
        gain = {k: criterion.loss_gain[k] for k in ("class", "bbox", "giou")}
        if (type(criterion).__name__ != "RTDETRDetectionLoss" or criterion.vfl is None
                or gain != {"class": 1, "bbox": 5, "giou": 2}
                or criterion.matcher.cost_gain != {"class": 2, "bbox": 5, "giou": 2}):
            raise RuntimeError("Unexpected loss or matching protocol")
        splits = dict(train=split_signature(t.train_loader.dataset, 24 if args.smoke else SPLITS["train"]),
                      val=split_signature(t.test_loader.dataset, 2 if args.smoke else SPLITS["val"]))
        audit.update(initial_head_sha256=t.head_hash, splits=splits, tf32=False, ema=True, start_epoch=0,
                     criterion=dict(name="RTDETRDetectionLoss", vfl=True, gains=gain, cost=criterion.matcher.cost_gain))
        json_file(audit_path, audit)
        print(f"[START] {key} GPU={gpu} head={t.head_hash} batch=8 FP32 warmup=2000 steps", flush=True)

    trainer.add_callback("on_pretrain_routine_end", verify)
    trainer.add_callback("on_train_epoch_start", log.begin)
    trainer.add_callback("on_model_save", log.record)
    trainer.train()
    rows = history(run, args.smoke)
    chosen = selected(rows, args.smoke)
    if (log.cut_epoch, log.best_epoch) != (chosen[WEIGHTS[0]], chosen[WEIGHTS[1]]):
        raise ValueError("Saved epochs do not match the validation-only selection")
    # Match the native final_eval processing of last.pt and best.pt (FP32 EMA, no optimizer).
    strip_optimizer(run / "weights" / WEIGHTS[0])
    audit.update(completed=True, weights={k: dict(epoch=v, sha256=sha(run / "weights" / k))
                                         for k, v in chosen.items()})
    json_file(audit_path, audit)
    print(f"[VERIFIED] {run} {chosen}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--model", choices=NAMES)
    p.add_argument("--run", type=Path)
    p.add_argument("--data", type=Path, default=Path("dataset/DUT-Anti-UAV.yaml"))
    p.add_argument("--device", default="0")
    p.add_argument("--check-gpus", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Isolated 2 epochs, 24 train + 2 val, no test")
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    check_sources()
    locked, data = settings(args.smoke), dataset(args.data, args.smoke)
    print(f"[PLAN] {args.model or list(NAMES)} {data} {locked}", flush=True)
    if args.check_gpus:
        import torch
        from pycocotools.cocoeval import COCOeval  # noqa: F401
        import matplotlib  # noqa: F401
        import ultralytics
        if not torch.cuda.is_available() or torch.cuda.device_count() != 3:
            raise RuntimeError("Expected three visible CUDA GPUs for 0,1,2")
        print("[CUDA]", [torch.cuda.get_device_name(i) for i in range(3)], ultralytics.__file__)
    if args.execute:
        if not args.model or not args.run:
            p.error("--execute requires --model and --run")
        train(args, data, locked)


if __name__ == "__main__":
    main()
