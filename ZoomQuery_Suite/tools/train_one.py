"""Train one ZoomQuery experiment (Z0-Z7) from scratch in a dedicated, non-overwriting directory.

Default is a dry run that validates the config and the dataset and prints the plan. Add --execute to train.
Native runs (Z0, Z5, Z6) use the unmodified RT-DETR trainer path; only the 150-epoch snapshot is added.
"""

import argparse
import csv
import json
import math
import os
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, cuda_fp32, dataset_config, write_data  # noqa: E402
from UAV_Geometry_8Backbones_Suite.train_single_exp import run_lock  # noqa: E402
from UAV_Scratch_8_Suite.train_single_exp import recipe  # noqa: E402
from ZoomQuery_Suite.specs import BASE, EPOCHS, EXPERIMENTS, GENERATED, SNAPSHOT, resolve  # noqa: E402
from ZoomQuery_Suite.tools.generate import materialize  # noqa: E402


def arguments():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--exp", required=True, help="Z0 to Z7 or the full experiment name")
    p.add_argument("--data", type=Path, default=ROOT / "dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--project", type=Path, default=ROOT / "runs/ZoomQuery")
    p.add_argument("--device", default="0", help="Physical GPU when CUDA_VISIBLE_DEVICES is unset")
    p.add_argument("--seed", type=int, default=0, help="Base seed; Z6/Z7 add their seed offset of 1")
    p.add_argument("--batch", type=int, choices=[8], default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke", action="store_true", help="Two epochs on 24 train / 2 val images")
    p.add_argument("--execute", action="store_true", help="Train. Without it only validate and print the plan.")
    return p.parse_args()


def paired_model(cfg_path, block, seed):
    """Build E0 with `seed`, then the experiment from the same seed; native parameters must be identical."""
    import torch

    from UAV_Scratch_8_Suite.model import digest
    from ultralytics.nn.tasks import RTDETRDetectionModel
    from ZoomQuery_Suite.core import attach

    torch.random.default_generator.manual_seed(seed)
    ref = RTDETRDetectionModel(str(BASE), nc=1, verbose=False)
    native_hash = digest(ref)
    if block is None:
        if yaml.safe_load(cfg_path.read_text(encoding="utf-8")).get("zoomquery") is not None:
            raise RuntimeError("Native experiment must not carry a zoomquery block")
        return ref, native_hash, None
    with torch.random.fork_rng(devices=[]):  # keep the global RNG exactly where E0 leaves it
        torch.random.default_generator.manual_seed(seed)
        model = RTDETRDetectionModel(str(cfg_path), nc=1, verbose=False)
    if digest(model) != native_hash:
        raise RuntimeError("ZoomQuery native initialization differs from E0")
    applied = attach(model, model.yaml["zoomquery"], seed)  # verifies that native parameters are untouched
    return model, native_hash, applied


def check_runtime(t, locked, run, cfg_path, zoom):
    import torch

    from ultralytics.nn.modules.head import RTDETRDecoder
    from ZoomQuery_Suite.core import ZoomDecoder

    actual = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
    diff = {k: (actual.get(k), v) for k, v in locked.items()
            if actual.get(k) != v or isinstance(actual.get(k), bool) != isinstance(v, bool)}
    if diff or Path(actual["model"]).resolve() != cfg_path:
        raise RuntimeError(f"args.yaml mismatch {diff}, model={actual['model']}")
    if (t.start_epoch != 0 or t.amp or t.scaler.is_enabled() or t.accumulate != 1
            or t.train_loader.batch_size != 8 or t.ema is None or t.device.index != 0
            or torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32
            or not torch.are_deterministic_algorithms_enabled()
            or any(p.dtype != torch.float32 for p in t.model.parameters())):
        raise RuntimeError("Expected scratch single-device FP32, deterministic, EMA, batch=8")
    groups = t.optimizer.param_groups
    if (not isinstance(t.optimizer, torch.optim.AdamW)
            or any(g["betas"] != (locked["momentum"], 0.999) for g in groups)
            or max(g["weight_decay"] for g in groups) != locked["weight_decay"]):
        raise RuntimeError("Optimizer mismatch")
    opt = {id(p) for g in groups for p in g["params"]}
    params = [p for p in t.model.parameters() if p.requires_grad]
    if {id(p) for p in params} != opt or len(opt) != sum(len(g["params"]) for g in groups):
        raise RuntimeError("Unexpected frozen, missing or repeated parameters")
    head = t.model.model[-1]
    if zoom is None and type(head) is not RTDETRDecoder or zoom is not None and type(head) is not ZoomDecoder:
        raise RuntimeError(f"Head wiring mismatch: {type(head).__name__}")
    zoom_params = sum(p.numel() for p in head.zoom.parameters()) if zoom is not None else 0
    return dict(initial_native_sha256=t.native_hash, recipe=locked, model=cfg_path.name, zoomquery=t.zoom_settings,
                train_images=len(t.train_loader.dataset), val_images=len(t.test_loader.dataset),
                train_params=sum(p.numel() for p in params), zoom_params=zoom_params, tf32=False, ema=True,
                gpu=os.environ["CUDA_VISIBLE_DEVICES"], device=torch.cuda.get_device_name(0),
                torch=str(torch.__version__))


def main():
    a = arguments()
    if a.seed < 0 or (a.workers != 4 and not a.smoke):
        raise ValueError("Expected seed >= 0 and 4 workers")
    materialize(check=True)
    name_exp = resolve(a.exp)
    spec = EXPERIMENTS[name_exp]
    block = spec["zoom"]
    seed = a.seed + int(spec.get("seed", 0))
    snapshot = 1 if a.smoke else SNAPSHOT
    cfg_path = (GENERATED / f"{name_exp}.yaml").resolve()
    locked = dict(recipe(a.smoke), epochs=2 if a.smoke else EPOCHS, seed=seed, workers=a.workers,
                  imgsz=int(spec.get("imgsz", 640)))
    project = a.project.resolve() / ("_smoke" if a.smoke else "")
    name = f"{name_exp}_seed{seed}_e{locked['epochs']}"
    run = project / name
    data = dataset_config(a.data.stem, a.data)
    if data["nc"] != 1:
        raise ValueError("This suite requires a single class")
    if run.exists():
        raise FileExistsError(f"Output exists. Choose a new project: {run}")
    print(f"[PLAN] {name_exp} -> {run} | train={data['train']} | zoomquery={block} | {locked}", flush=True)
    if not a.execute:
        return
    gpu = bind_gpu(a.device)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    from ultralytics.models.rtdetr.train import RTDETRTrainer
    from ultralytics.utils.torch_utils import strip_optimizer
    from ZoomQuery_Suite.core import CTX, summarize_stats, take_stats
    from ZoomQuery_Suite.data import ZoomDataset, ZoomValidator, set_context

    cuda_fp32()
    source = None if block is None else block["source"]
    with run_lock(project, name):
        run.mkdir(exist_ok=False)
        resolved = write_data(data, run / "_data", a.smoke)

        class ZoomTrainer(RTDETRTrainer):
            def setup_model(self):
                if self.args.resume or self.resume or self.args.pretrained or Path(self.model).resolve() != cfg_path:
                    raise RuntimeError("This entry point only accepts a fresh generated configuration")
                self.model, self.native_hash, self.zoom_settings = paired_model(cfg_path, block, seed)
                return None

            def build_dataset(self, img_path, mode="val", batch=None):
                with run_lock(project, f"labels-{mode}", wait=True):
                    if source != "native":
                        return super().build_dataset(img_path, mode, batch)
                    return ZoomDataset(img_path=img_path, imgsz=self.args.imgsz, batch_size=batch,
                                       augment=mode == "train", hyp=self.args, rect=False,
                                       cache=self.args.cache or None, prefix=f"{mode}: ", data=self.data)

            def get_validator(self):
                if source is None:
                    return super().get_validator()
                from copy import copy

                self.loss_names = ("giou_loss", "cls_loss", "l1_loss")
                v = ZoomValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args))
                v.zoom_source = source
                return v

            def preprocess_batch(self, batch):
                CTX.clear()
                batch = super().preprocess_batch(batch)
                if source is not None:
                    set_context(batch, self.device, source)
                return batch

        trainer = ZoomTrainer(overrides=dict(locked, model=str(cfg_path), project=str(project), name=name,
                                             exist_ok=True, data=str(resolved), device=""))
        if trainer.save_dir.resolve() != run:
            raise RuntimeError(trainer.save_dir)
        audit = run / "recipe_check.json"
        state = dict(completed=False, smoke=a.smoke, snapshot_epoch=snapshot)
        logged, pending = set(), {}

        def verify(t):
            state.update(check_runtime(t, locked, run, cfg_path, block))
            audit.write_text(json.dumps(state, indent=2), encoding="utf-8")
            print(f"[ZOOM] GPU={gpu}, R18 SHA256={t.native_hash}, zoomquery={t.zoom_settings}", flush=True)

        def begin(t):
            take_stats(t.model, t.ema.ema if t.ema else None)

        def train_end(t):
            pending["train"] = summarize_stats(take_stats(t.model))

        def fit_end(t):
            epoch = t.epoch + 1
            if epoch in logged:  # final_eval re-fires this callback on best.pt
                return
            logged.add(epoch)
            row = dict(epoch=epoch, train=pending.pop("train", None),
                       val=summarize_stats(take_stats(t.ema.ema if t.ema else None)))
            with (run / "zoom_metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(f"ZOOM_EPOCH {json.dumps(row)}", flush=True)
            snap = run / "weights" / f"best_e{snapshot}.pt"
            if epoch == snapshot and not snap.exists():
                shutil.copyfile(run / "weights" / "best.pt", snap)
                strip_optimizer(snap)

        trainer.add_callback("on_pretrain_routine_end", verify)
        trainer.add_callback("on_train_epoch_start", begin)
        trainer.add_callback("on_train_epoch_end", train_end)
        trainer.add_callback("on_fit_epoch_end", fit_end)
        trainer.train()

        with (run / "results.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f, skipinitialspace=True))
        if [int(r["epoch"]) for r in rows] != list(range(1, locked["epochs"] + 1)) or any(
                not math.isfinite(float(v)) for row in rows for v in row.values()):
            raise RuntimeError("Invalid results.csv")
        for key in ("best", "last", f"best_e{snapshot}"):
            blob = (run / "weights" / f"{key}.pt").read_bytes()
            if not blob or (block is not None) != (b"ZoomDecoder" in blob):
                raise RuntimeError(f"{key}.pt is empty or has the wrong head class")
        history = [json.loads(s) for s in (run / "zoom_metrics.jsonl").read_text().splitlines()]
        if [r["epoch"] for r in history] != list(range(1, len(rows) + 1)):
            raise RuntimeError("Incomplete zoom epoch diagnostics")
        if block is not None:
            if any(r["train"]["skipped"] or r["val"]["skipped"] for r in history):
                raise RuntimeError("Some forwards ran without zoom evidence")
            if not any(r["train"]["match_per_image"] + r["train"]["dn_per_image"] for r in history):
                raise RuntimeError("ZoomQuery never zoomed a query in training")
            # Fresh decoder boxes start at the 32-128 px anchors; a gated run zooms matching queries only once
            # they have shrunk, so the two smoke epochs cannot require it (the ungated Z3 smoke covers that path).
            gated = block["tau_px"] is not None
            if not any(r["val"]["match_per_image"] for r in history) and not (a.smoke and gated):
                raise RuntimeError("ZoomQuery never zoomed a matching query in validation")
        state.update(completed=True)
        audit.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(f"[VERIFIED] {run}", flush=True)


if __name__ == "__main__":
    main()
