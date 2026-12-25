"""Train one ScaleLoop experiment from scratch in a dedicated, non-overwriting directory, or go on with an interrupted one (--resume).

Default is a dry run that validates the dataset and prints the plan. Add --execute to train.
Native training data only (the untouched R18 augmentation); there is no other option.
The recipe is the locked Base_R18 one; the baseline arm uses the unmodified model class and loss.
--resume restores weights, EMA, AdamW state, best fitness and epoch from last.pt (from best.pt if the break damaged last.pt). The random
stream is not in a checkpoint; it is seeded again from the seed and the epoch, so the result is equivalent, not identical bit by bit.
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
from ScaleLoop_Suite.specs import BASE, EPOCHS, EXPERIMENTS, SNAPSHOT, resolve, run_name  # noqa: E402


def arguments():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--exp", required=True, help="For example FS_s8 or the full experiment name")
    p.add_argument("--data", type=Path, default=ROOT / "dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--project", type=Path, default=ROOT / "runs/ScaleLoop")
    p.add_argument("--device", default="0", help="Physical GPU when CUDA_VISIBLE_DEVICES is unset")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke", action="store_true", help="Two epochs on 24 train / 2 val images")
    p.add_argument("--resume", action="store_true", help="Go on with the interrupted run of this experiment")
    p.add_argument("--execute", action="store_true", help="Train. Without it only validate and print the plan.")
    return p.parse_args()


def walk(t):
    from ultralytics.data.augment import Compose

    if isinstance(t, Compose):
        for c in t.transforms:
            yield from walk(c)
    else:
        yield t


def checkpoint(run, epochs):
    """(path, checkpoint, finished epochs); a stripped last.pt belongs to a finished run."""
    import torch

    for path in (run / "weights/last.pt", run / "weights/best.pt"):
        if not path.is_file():
            continue
        try:
            c = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as e:
            print(f"[WARN] {run.name}: cannot read {path.name} ({type(e).__name__})", flush=True)
            continue
        if c["epoch"] == -1 and path.name == "last.pt":
            return path, c, epochs
        if c["epoch"] < 0 or not c.get("optimizer") or c.get("ema") is None or Path(c["train_args"]["save_dir"]).resolve() != run:
            raise RuntimeError(f"{path} is not a resumable checkpoint of {run}")
        return path, c, c["epoch"] + 1
    raise RuntimeError(f"No checkpoint in {run}. Check the name and PROJECT; a run that stopped in its first epoch has none: remove its folder and "
                       "start it without RESUME")


def set_table(run, ckpt, done):
    """results.csv up to the checkpoint; a crash between the table and the checkpoint leaves one more line."""
    rows, table = ckpt["train_results"], run / "results.csv"
    if rows["epoch"] != list(range(1, done + 1)):
        raise RuntimeError("Unexpected epochs in the checkpoint")

    def line(form, values):
        return (form * len(rows) % tuple(values)).rstrip(",") + "\n"

    text = line("%23s,", rows) + "".join(line("%23.5g,", v) for v in zip(*rows.values()))
    if table.read_text(encoding="utf-8", errors="replace") != text:
        shutil.copyfile(table, table.with_name(f"results.csv.bak_{done}"))
        table.write_text(text, encoding="utf-8")
        print(f"[TABLE] results.csv set back to epoch {done}, the old one is kept as results.csv.bak_{done}", flush=True)


def check_runtime(t, locked, run, cfg, first):
    import torch

    from ultralytics.data.augment import RandomPerspective
    from ultralytics.models.rtdetr.val import RTDETRDataset
    from ultralytics.nn.tasks import RTDETRDetectionModel
    from ScaleLoop_Suite.core import ScaleLoopModel, UniqueEMA

    actual = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
    diff = {k: (actual.get(k), v) for k, v in locked.items()
            if actual.get(k) != v or isinstance(actual.get(k), bool) != isinstance(v, bool)}
    if diff or Path(actual["model"]).resolve() != BASE.resolve():
        raise RuntimeError(f"args.yaml mismatch {diff}, model={actual['model']}")
    if (t.start_epoch != first or t.amp or t.scaler.is_enabled() or t.accumulate != 1
            or t.train_loader.batch_size != 8 or type(t.ema) is not UniqueEMA or t.device.index != 0
            or torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32
            or not torch.are_deterministic_algorithms_enabled()
            or any(p.dtype != torch.float32 for p in t.model.parameters())):
        raise RuntimeError("Expected scratch single-device FP32, deterministic, EMA, batch=8")
    want_model = RTDETRDetectionModel if cfg is None else ScaleLoopModel
    if not isinstance(t.optimizer, torch.optim.AdamW) or type(t.model) is not want_model or type(t.ema.ema) is not want_model:
        raise RuntimeError("Optimizer or model mismatch")
    if cfg is not None and not (t.model.loop_cfg == t.ema.ema.loop_cfg == cfg):
        raise RuntimeError("Model configuration differs from the registry")
    params = [p for p in t.model.parameters() if p.requires_grad]
    opt = [p for g in t.optimizer.param_groups for p in g["params"]]
    if len(opt) != len({id(p) for p in opt}) or {id(p) for p in opt} != {id(p) for p in params}:
        raise RuntimeError("Unexpected frozen, missing or repeated parameters")
    if len(list(t.ema.ema.parameters())) != len(params):
        raise RuntimeError("The average does not share the weights that the model shares")
    train, val = t.train_loader.dataset, t.test_loader.dataset
    warps = [type(x) for x in walk(train.transforms) if isinstance(x, RandomPerspective)]
    if (type(train), warps) != (RTDETRDataset, [RandomPerspective]) or type(val) is not RTDETRDataset or val.augment:
        raise RuntimeError(f"Data wiring mismatch: train {type(train).__name__} {warps}, val {type(val).__name__}")
    return dict(recipe=locked, model=BASE.name, augmentation="native", structure=cfg, initial_sha256=t.initial_hash,
                train_images=len(train), val_images=len(val), train_params=sum(p.numel() for p in params),
                gpu=os.environ["CUDA_VISIBLE_DEVICES"], device=torch.cuda.get_device_name(0),
                torch=str(torch.__version__))


def main():
    a = arguments()
    if a.workers != 4 and not a.smoke:
        raise ValueError("Expected 4 workers")
    exp = resolve(a.exp)
    seed, block = EXPERIMENTS[exp]["seed"], EXPERIMENTS[exp]["cfg"]
    epochs, snapshot = (2, 1) if a.smoke else (EPOCHS, SNAPSHOT)
    locked = dict(recipe(a.smoke), epochs=epochs, seed=seed, workers=a.workers, imgsz=640)
    project = a.project.resolve() / ("_smoke" if a.smoke else "")
    name = run_name(exp, a.smoke)
    run = project / name
    path = ckpt = None
    done = 0
    if a.resume:
        path, ckpt, done = checkpoint(run, epochs)
        print(f"[PLAN] {exp} -> {run} | " + ("already finished" if done >= epochs else f"goes on after epoch {done}/{epochs} from {path.name}"), flush=True)
        if done >= epochs or not a.execute:
            return
    else:
        data = dataset_config(a.data.stem, a.data)
        if data["nc"] != 1:
            raise ValueError("This suite requires a single class")
        if run.exists():
            raise FileExistsError(f"Output exists. Choose a new project, or use --resume for an interrupted run: {run}")
        print(f"[PLAN] {exp} -> {run} | train={data['train']} | cfg={block} | {locked}", flush=True)
        if not a.execute:
            return
    gpu = bind_gpu(a.device)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import torch

    from ScaleLoop_Suite.core import UniqueEMA, attach, unique_
    from UAV_Scratch_8_Suite.model import digest
    from ultralytics.models.rtdetr.train import RTDETRTrainer
    from ultralytics.nn.tasks import RTDETRDetectionModel
    from ultralytics.utils.torch_utils import init_seeds, strip_optimizer

    cuda_fp32()
    with run_lock(project, name):
        audit, args, snap = run / "recipe_check.json", run / "args.yaml", run / "weights" / f"best_e{snapshot}.pt"
        if a.resume:
            path, ckpt, done = checkpoint(run, epochs)  # again, now under the lock
            state, args_text = json.loads(audit.read_text(encoding="utf-8")), args.read_text(encoding="utf-8")
            if state["smoke"] != a.smoke or getattr(ckpt["model"], "loop_cfg", None) != state["structure"] or (state["structure"] is None) != (block is None):
                raise RuntimeError("The checkpoint has another structure")
            set_table(run, ckpt, done)
            if done >= snapshot and not snap.exists():
                shutil.copyfile(run / "weights/best.pt", snap)
                strip_optimizer(snap)
            overrides = dict(resume=str(path))
        else:
            run.mkdir(exist_ok=False)
            resolved = write_data(data, run / "_data", a.smoke)
            state = dict(completed=False, smoke=a.smoke, snapshot_epoch=snapshot)
            overrides = dict(locked, model=str(BASE), project=str(project), name=name, exist_ok=True, data=str(resolved), device="")

        class Trainer(RTDETRTrainer):
            def setup_model(self):
                if ckpt is not None:
                    self.model, self.loop_cfg, self.initial_hash = ckpt["model"].float(), state["structure"], state["initial_sha256"]
                    return ckpt
                if self.args.resume or self.resume or self.args.pretrained or Path(self.model).resolve() != BASE.resolve():
                    raise RuntimeError("This entry point only trains the native R18 from scratch")
                torch.random.default_generator.manual_seed(seed)
                self.model = RTDETRDetectionModel(str(BASE), nc=1, verbose=False)
                self.initial_hash = digest(self.model)  # the native R18 all arms of a seed start from
                self.loop_cfg = None if block is None else attach(self.model, block, seed)
                return None

            def build_optimizer(self, *v, **k):
                return unique_(super().build_optimizer(*v, **k))

            def build_dataset(self, img_path, mode="val", batch=None):
                with run_lock(project, f"labels-{mode}", wait=True):
                    return super().build_dataset(img_path, mode, batch)

        trainer = Trainer(overrides=overrides)
        if trainer.save_dir.resolve() != run:
            raise RuntimeError(trainer.save_dir)
        if a.resume:
            args.write_text(args_text, encoding="utf-8")  # the trainer has just replaced the model name in it

        def verify(t):
            t.ema.__class__ = UniqueEMA
            state.update(check_runtime(t, locked, run, t.loop_cfg, done), completed=False)
            if a.resume:
                if t.ema.updates != ckpt["updates"]:
                    raise RuntimeError("The average was not restored")
                init_seeds(seed + 1 + 1000 * done, deterministic=True)
                t.train_loader.generator.manual_seed(6148914691236517205 + 1000 * done)
                t.train_loader.reset()
                first = t.model.model[0].conv
                if getattr(first, "gain", None):
                    first.gain_seed += 1000 * done
                state.setdefault("resumed_after_epoch", []).append(done)
                steps = {int(s["step"]) for s in t.optimizer.state.values()}
                print(f"[RESUME] {name} next epoch {done + 1}/{epochs} from {path.name}, optimizer steps {steps}, EMA updates {t.ema.updates}, "
                      f"lr {sorted({g['lr'] for g in t.optimizer.param_groups})}, best {t.best_fitness:.4f}", flush=True)
            audit.write_text(json.dumps(state, indent=2), encoding="utf-8")
            print(f"[SCALELOOP] GPU={gpu}, cfg={t.loop_cfg}, {state['train_params'] / 1e6:.2f} M parameters, R18 SHA256={t.initial_hash}", flush=True)

        def fit_end(t):
            if t.epoch + 1 == snapshot and not snap.exists():  # final_eval re-fires this callback
                shutil.copyfile(run / "weights" / "best.pt", snap)
                strip_optimizer(snap)

        trainer.add_callback("on_pretrain_routine_end", verify)
        trainer.add_callback("on_fit_epoch_end", fit_end)
        trainer.train()

        with (run / "results.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f, skipinitialspace=True))
        if [int(r["epoch"]) for r in rows] != list(range(1, epochs + 1)) or any(
                not math.isfinite(float(v)) for row in rows for v in row.values()):
            raise RuntimeError("Invalid results.csv")
        for key in ("best", "last", f"best_e{snapshot}"):
            saved = torch.load(run / "weights" / f"{key}.pt", map_location="cpu", weights_only=False)
            saved = saved.get("ema") or saved["model"]
            if getattr(saved, "loop_cfg", None) != trainer.loop_cfg or sum(p.numel() for p in saved.parameters()) != state["train_params"]:
                raise RuntimeError(f"{key}.pt does not carry the trained configuration")
        state.update(completed=True)
        audit.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(f"[VERIFIED] {run}", flush=True)


if __name__ == "__main__":
    main()
