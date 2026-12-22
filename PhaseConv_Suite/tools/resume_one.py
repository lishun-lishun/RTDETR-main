"""Resume one interrupted PhaseConv run in place, from its weights/last.pt.

Default is a dry run that checks the run and prints the plan. Add --execute to train.
The checkpoint carries the model, EMA, AdamW state, best fitness and the epoch count, and the recipe is checked against
the locked one. The RNG state is not in the checkpoint, so after the break the data order, augmentation and denoising
noise are reseeded from the seed and the epoch: the finished run is equivalent to, not bit-identical with, an
uninterrupted one. The resume epoch is recorded in
recipe_check.json. results.csv is cut back to the checkpoint epoch first; the original is kept as results.csv.bak_<epoch>.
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
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, cuda_fp32  # noqa: E402
from UAV_Geometry_8Backbones_Suite.train_single_exp import run_lock  # noqa: E402
from UAV_Scratch_8_Suite.train_single_exp import recipe  # noqa: E402
from PhaseConv_Suite.specs import BASE, EPOCHS, EXPERIMENTS, SNAPSHOT  # noqa: E402


def arguments():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--run", type=Path, required=True, help="Run directory, e.g. runs/PhaseConv/round_main/D_DualPhase_s8_native_e200")
    p.add_argument("--device", default="0", help="Physical GPU when CUDA_VISIBLE_DEVICES is unset")
    p.add_argument("--smoke", action="store_true", help="Resume a two-epoch smoke run (for testing this tool)")
    p.add_argument("--execute", action="store_true", help="Train. Without it only check and print the plan.")
    return p.parse_args()


def rows_of(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, skipinitialspace=True))


def locked_recipe(exp, smoke):
    return dict(recipe(smoke), epochs=2 if smoke else EPOCHS, seed=EXPERIMENTS[exp]["seed"], workers=4, imgsz=640)


def inspect(run, smoke):
    """Checks the run against the registry and the locked recipe; returns (exp, aug, ckpt epoch done, state, args.yaml)."""
    import torch

    exp, aug, tail = run.name.rsplit("_", 2)
    if exp not in EXPERIMENTS or aug not in ("native", "onewarp") or tail != f"e{2 if smoke else EPOCHS}":
        raise ValueError(f"Not a registered PhaseConv run: {run.name}")
    state = json.loads((run / "recipe_check.json").read_text(encoding="utf-8"))
    if state.get("smoke") != smoke or state.get("one_warp") != (aug == "onewarp"):
        raise RuntimeError("recipe_check.json does not match the run name")
    last = run / "weights" / "last.pt"
    ckpt = torch.load(last, map_location="cpu", weights_only=False)
    if ckpt.get("epoch", -1) == -1:  # the trainer strips last.pt when a run finishes
        n = len(rows_of(run / "results.csv")) if (run / "results.csv").exists() else 0
        if n != (2 if smoke else EPOCHS):
            raise RuntimeError(f"last.pt is stripped but results.csv has {n} epochs")
        return exp, aug, n, state, None
    locked = locked_recipe(exp, smoke)
    args = ckpt["train_args"]
    diff = {k: (args.get(k), v) for k, v in locked.items()
            if args.get(k) != v or isinstance(args.get(k), bool) != isinstance(v, bool)}
    if diff or Path(args["model"]).name not in (BASE.name, "last.pt"):  # last.pt: resumed before
        raise RuntimeError(f"Checkpoint recipe mismatch {diff}, model={args['model']}")
    if Path(args["save_dir"]).resolve() != run.resolve():
        raise RuntimeError(f"Checkpoint belongs to {args['save_dir']}, not {run}")
    cfg = state["phase_conv"]
    for key in ("model", "ema"):
        if getattr(ckpt[key], "front_cfg", None) != cfg:
            raise RuntimeError(f"last.pt {key} configuration differs from recipe_check.json")
    if ckpt["optimizer"] is None or ckpt.get("ema") is None:
        raise RuntimeError("last.pt has no optimizer or EMA state (stripped?)")
    if not Path(args["data"]).exists():
        raise FileNotFoundError(f"Dataset file of the run is missing: {args['data']}")
    args_yaml = (run / "args.yaml").read_text(encoding="utf-8")
    if Path(yaml.safe_load(args_yaml)["model"]).resolve() != BASE.resolve():
        raise RuntimeError("args.yaml does not name the native R18")
    return exp, aug, int(ckpt["epoch"]) + 1, state, args_yaml


def trim(run, done):
    """Keep the rows of the epochs in last.pt; a crash after save_metrics but before save_model leaves one more."""
    for name in ("results.csv", "added_losses.jsonl"):
        path = run / name
        if not path.exists():
            continue
        if name.endswith(".csv"):
            rows = rows_of(path)
            epochs = [int(float(r["epoch"])) for r in rows]
            keep = sum(e <= done for e in epochs)
        else:
            lines = path.read_text(encoding="utf-8").splitlines()
            epochs = [json.loads(s)["epoch"] for s in lines]
            keep = sum(e <= done for e in epochs)
        if epochs[:keep] != list(range(1, keep + 1)) or keep != done:
            raise RuntimeError(f"{name} has epochs {epochs[:3]}...{epochs[-3:]}, checkpoint has {done}")
        if keep < len(epochs):
            shutil.copyfile(path, path.with_name(f"{name}.bak_{done}"))
            text = path.read_text(encoding="utf-8-sig").splitlines(keepends=True)
            path.write_text("".join(text[:keep + (1 if name.endswith(".csv") else 0)]), encoding="utf-8")
            print(f"[TRIM] {name}: dropped {len(epochs) - keep} row(s) after epoch {done}", flush=True)


def main():
    a = arguments()
    run = a.run.resolve()
    exp, aug, done, state, args_yaml = inspect(run, a.smoke)
    epochs, snapshot = (2, 1) if a.smoke else (EPOCHS, SNAPSHOT)
    if done >= epochs:
        print(f"[DONE] {run.name} already has {done} epochs", flush=True)
        return
    snap = run / "weights" / f"best_e{snapshot}.pt"
    print(f"[PLAN] resume {run.name} after epoch {done}/{epochs} | aug={aug} | cfg={state['phase_conv']}"
          f" | best_e{snapshot}: {'exists' if snap.exists() else 'will be written'}", flush=True)
    if done >= snapshot and not snap.exists():
        raise RuntimeError(f"Epoch {snapshot} passed but best_e{snapshot}.pt is missing")
    if not a.execute:
        return
    gpu = bind_gpu(a.device)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import torch

    from OneWarp_Suite.data import OneWarpDataset
    from PhaseConv_Suite.core import PhaseConvModel
    from PhaseConv_Suite.tools.train_one import check_runtime
    from ultralytics.models.rtdetr.train import RTDETRTrainer
    from ultralytics.nn.tasks import RTDETRDetectionModel
    from ultralytics.utils import colorstr
    from ultralytics.utils.torch_utils import init_seeds, strip_optimizer

    cuda_fp32()
    one_warp, cfg, project = aug == "onewarp", state["phase_conv"], run.parent
    with run_lock(project, run.name):
        trim(run, done)

        class Trainer(RTDETRTrainer):
            def setup_model(self):
                if not self.resume:
                    raise RuntimeError("This entry point only resumes")
                ckpt = torch.load(self.args.model, map_location="cpu", weights_only=False)
                self.model = ckpt["model"].float()
                for p in self.model.parameters():
                    p.requires_grad_(True)
                want = RTDETRDetectionModel if cfg is None else PhaseConvModel
                if type(self.model) is not want or getattr(self.model, "front_cfg", None) != cfg:
                    raise RuntimeError("Checkpoint model differs from the registry")
                self.initial_hash, self.front_cfg = state["initial_sha256"], cfg
                return ckpt

            def build_dataset(self, img_path, mode="val", batch=None):
                with run_lock(project, f"labels-{mode}", wait=True):
                    if mode != "train" or not one_warp:
                        return super().build_dataset(img_path, mode, batch)
                    return OneWarpDataset(img_path=img_path, imgsz=self.args.imgsz, batch_size=batch, augment=True,
                                          hyp=self.args, rect=False, cache=self.args.cache or None,
                                          prefix=colorstr("train: "), data=self.data)

        trainer = Trainer(overrides=dict(resume=str(run / "weights" / "last.pt")))
        if trainer.save_dir.resolve() != run:
            raise RuntimeError(trainer.save_dir)
        (run / "args.yaml").write_text(args_yaml, encoding="utf-8")  # the trainer rewrote it with model=last.pt
        audit = run / "recipe_check.json"
        extra = {}

        def verify(t):
            if t.start_epoch != done or type(t.ema.ema) is not type(t.model):
                raise RuntimeError(f"Resumed at epoch {t.start_epoch}, expected {done}")
            start, t.start_epoch = t.start_epoch, 0  # reuse the scratch checks of train_one, which expect epoch 0
            try:
                check_runtime(t, locked_recipe(exp, a.smoke), run, one_warp, cfg)
            finally:
                t.start_epoch = start
            # Without this the run after the break replays the data order, augmentation and denoising noise of epochs 1, 2, ...
            init_seeds(t.args.seed + 1 + 1000 * done, deterministic=True)
            t.train_loader.generator.manual_seed(6148914691236517205 + 1000 * done)
            t.train_loader.reset()
            state.setdefault("resumed_after_epoch", []).append(done)
            state.update(completed=False, resume_gpu=os.environ["CUDA_VISIBLE_DEVICES"], resume_device=torch.cuda.get_device_name(0))
            audit.write_text(json.dumps(state, indent=2), encoding="utf-8")
            print(f"[RESUME] GPU={gpu}, {run.name} from epoch {done + 1}, lr={[g['lr'] for g in t.optimizer.param_groups]}", flush=True)

        def batch_end(t):
            last = getattr(getattr(t.model, "criterion", None), "last", None)
            for k, v in (last or {}).items():
                s = extra.setdefault(k, [0.0, 0])
                s[0] += v
                s[1] += 1

        def fit_end(t):
            if extra:
                row = dict(epoch=t.epoch + 1, **{k: v / n for k, (v, n) in extra.items()})
                extra.clear()
                with (run / "added_losses.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
            if t.epoch + 1 == snapshot and not snap.exists():
                shutil.copyfile(run / "weights" / "best.pt", snap)
                strip_optimizer(snap)

        trainer.add_callback("on_pretrain_routine_end", verify)
        trainer.add_callback("on_train_batch_end", batch_end)
        trainer.add_callback("on_fit_epoch_end", fit_end)
        trainer.train()

        rows = rows_of(run / "results.csv")
        if [int(float(r["epoch"])) for r in rows] != list(range(1, epochs + 1)) or any(
                not math.isfinite(float(v)) for row in rows for v in row.values()):
            raise RuntimeError("Invalid results.csv")
        for key in ("best", "last", f"best_e{snapshot}"):
            saved = torch.load(run / "weights" / f"{key}.pt", map_location="cpu", weights_only=False)
            if getattr(saved.get("ema") or saved["model"], "front_cfg", None) != cfg:
                raise RuntimeError(f"{key}.pt does not carry the trained configuration")
        state.update(completed=True)
        audit.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(f"[VERIFIED] {run}", flush=True)


if __name__ == "__main__":
    main()
