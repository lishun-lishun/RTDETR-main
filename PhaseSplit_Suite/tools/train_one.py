"""Train one PhaseSplit experiment from scratch in a dedicated, non-overwriting directory.

Default is a dry run that validates the dataset and prints the plan. Add --execute to train.
--aug defaults to native: baseline B is the untouched R18 recipe. onewarp is a separate, later check.
The recipe is the locked Base_R18 one; the baseline arm uses the unmodified model class and loss.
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
from PhaseSplit_Suite.specs import BASE, EPOCHS, EXPERIMENTS, SNAPSHOT, resolve, run_name  # noqa: E402


def arguments():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--exp", required=True, help="For example PT_s8 or the full experiment name")
    p.add_argument("--aug", default="native", choices=("native", "onewarp"), help="Training augmentation of baseline B")
    p.add_argument("--data", type=Path, default=ROOT / "dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--project", type=Path, default=ROOT / "runs/PhaseSplit")
    p.add_argument("--device", default="0", help="Physical GPU when CUDA_VISIBLE_DEVICES is unset")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke", action="store_true", help="Two epochs on 24 train / 2 val images")
    p.add_argument("--execute", action="store_true", help="Train. Without it only validate and print the plan.")
    return p.parse_args()


def check_runtime(t, locked, run, one_warp, cfg):
    import torch

    from OneWarp_Suite.data import OneWarpDataset, OneWarpPerspective, walk
    from ultralytics.data.augment import RandomPerspective
    from ultralytics.models.rtdetr.val import RTDETRDataset
    from ultralytics.nn.tasks import RTDETRDetectionModel
    from PhaseSplit_Suite.core import PhaseSplitModel

    actual = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
    diff = {k: (actual.get(k), v) for k, v in locked.items()
            if actual.get(k) != v or isinstance(actual.get(k), bool) != isinstance(v, bool)}
    if diff or Path(actual["model"]).resolve() != BASE.resolve():
        raise RuntimeError(f"args.yaml mismatch {diff}, model={actual['model']}")
    if (t.start_epoch != 0 or t.amp or t.scaler.is_enabled() or t.accumulate != 1
            or t.train_loader.batch_size != 8 or t.ema is None or t.device.index != 0
            or torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32
            or not torch.are_deterministic_algorithms_enabled()
            or any(p.dtype != torch.float32 for p in t.model.parameters())):
        raise RuntimeError("Expected scratch single-device FP32, deterministic, EMA, batch=8")
    want_model = RTDETRDetectionModel if cfg is None else PhaseSplitModel
    if not isinstance(t.optimizer, torch.optim.AdamW) or type(t.model) is not want_model or type(t.ema.ema) is not want_model:
        raise RuntimeError("Optimizer or model mismatch")
    if cfg is not None and not (t.model.front_cfg == t.ema.ema.front_cfg == cfg):
        raise RuntimeError("Model configuration differs from the registry")
    params = [p for p in t.model.parameters() if p.requires_grad]
    opt = [p for g in t.optimizer.param_groups for p in g["params"]]
    if len(opt) != len({id(p) for p in opt}) or {id(p) for p in opt} != {id(p) for p in params}:
        raise RuntimeError("Unexpected frozen, missing or repeated parameters")
    train, val = t.train_loader.dataset, t.test_loader.dataset
    warps = [type(x) for x in walk(train.transforms) if isinstance(x, RandomPerspective)]
    want = (OneWarpDataset, [OneWarpPerspective]) if one_warp else (RTDETRDataset, [RandomPerspective])
    if (type(train), warps) != want or type(val) is not RTDETRDataset or val.augment:
        raise RuntimeError(f"Data wiring mismatch: train {type(train).__name__} {warps}, val {type(val).__name__}")
    return dict(recipe=locked, model=BASE.name, one_warp=one_warp, structure=cfg, initial_sha256=t.initial_hash,
                train_images=len(train), val_images=len(val),
                train_params=sum(p.numel() for p in t.model.parameters() if p.requires_grad),
                gpu=os.environ["CUDA_VISIBLE_DEVICES"], device=torch.cuda.get_device_name(0),
                torch=str(torch.__version__))


def main():
    a = arguments()
    if a.workers != 4 and not a.smoke:
        raise ValueError("Expected 4 workers")
    exp = resolve(a.exp)
    one_warp, seed, block = a.aug == "onewarp", EXPERIMENTS[exp]["seed"], EXPERIMENTS[exp]["cfg"]
    snapshot = 1 if a.smoke else SNAPSHOT
    locked = dict(recipe(a.smoke), epochs=2 if a.smoke else EPOCHS, seed=seed, workers=a.workers, imgsz=640)
    project = a.project.resolve() / ("_smoke" if a.smoke else "")
    name = run_name(exp, a.aug, a.smoke)
    run = project / name
    data = dataset_config(a.data.stem, a.data)
    if data["nc"] != 1:
        raise ValueError("This suite requires a single class")
    if run.exists():
        raise FileExistsError(f"Output exists. Choose a new project: {run}")
    print(f"[PLAN] {exp} -> {run} | train={data['train']} | aug={a.aug} | cfg={block} | {locked}", flush=True)
    if not a.execute:
        return
    gpu = bind_gpu(a.device)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import torch

    from OneWarp_Suite.data import OneWarpDataset
    from PhaseSplit_Suite.core import attach
    from UAV_Scratch_8_Suite.model import digest
    from ultralytics.models.rtdetr.train import RTDETRTrainer
    from ultralytics.nn.tasks import RTDETRDetectionModel
    from ultralytics.utils import colorstr
    from ultralytics.utils.torch_utils import strip_optimizer

    cuda_fp32()
    with run_lock(project, name):
        run.mkdir(exist_ok=False)
        resolved = write_data(data, run / "_data", a.smoke)

        class Trainer(RTDETRTrainer):
            def setup_model(self):
                if self.args.resume or self.resume or self.args.pretrained or Path(self.model).resolve() != BASE.resolve():
                    raise RuntimeError("This entry point only trains the native R18 from scratch")
                torch.random.default_generator.manual_seed(seed)
                self.model = RTDETRDetectionModel(str(BASE), nc=1, verbose=False)
                self.initial_hash = digest(self.model)  # the native R18 all arms of a seed start from
                self.front_cfg = None if block is None else attach(self.model, block, seed)
                return None

            def build_dataset(self, img_path, mode="val", batch=None):
                with run_lock(project, f"labels-{mode}", wait=True):
                    if mode != "train" or not one_warp:
                        return super().build_dataset(img_path, mode, batch)
                    return OneWarpDataset(img_path=img_path, imgsz=self.args.imgsz, batch_size=batch, augment=True,
                                          hyp=self.args, rect=False, cache=self.args.cache or None,
                                          prefix=colorstr("train: "), data=self.data)

        trainer = Trainer(overrides=dict(locked, model=str(BASE), project=str(project), name=name,
                                         exist_ok=True, data=str(resolved), device=""))
        if trainer.save_dir.resolve() != run:
            raise RuntimeError(trainer.save_dir)
        audit = run / "recipe_check.json"
        state = dict(completed=False, smoke=a.smoke, snapshot_epoch=snapshot)

        extra = {}

        def verify(t):
            state.update(check_runtime(t, locked, run, one_warp, t.front_cfg))
            audit.write_text(json.dumps(state, indent=2), encoding="utf-8")
            print(f"[PHASESPLIT] GPU={gpu}, aug={a.aug}, cfg={t.front_cfg}, R18 SHA256={t.initial_hash}", flush=True)

        def batch_end(t):  # epoch means of the added losses; the progress bar only shows the native three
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
            snap = run / "weights" / f"best_e{snapshot}.pt"
            if t.epoch + 1 == snapshot and not snap.exists():  # final_eval re-fires this callback
                shutil.copyfile(run / "weights" / "best.pt", snap)
                strip_optimizer(snap)

        trainer.add_callback("on_pretrain_routine_end", verify)
        trainer.add_callback("on_train_batch_end", batch_end)
        trainer.add_callback("on_fit_epoch_end", fit_end)
        trainer.train()

        with (run / "results.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f, skipinitialspace=True))
        if [int(r["epoch"]) for r in rows] != list(range(1, locked["epochs"] + 1)) or any(
                not math.isfinite(float(v)) for row in rows for v in row.values()):
            raise RuntimeError("Invalid results.csv")
        for key in ("best", "last", f"best_e{snapshot}"):
            saved = torch.load(run / "weights" / f"{key}.pt", map_location="cpu", weights_only=False)
            if getattr(saved.get("ema") or saved["model"], "front_cfg", None) != trainer.front_cfg:
                raise RuntimeError(f"{key}.pt does not carry the trained configuration")
        if trainer.front_cfg and trainer.front_cfg["fdr"]:
            log = [json.loads(s) for s in (run / "added_losses.jsonl").read_text(encoding="utf-8").splitlines()]
            if [r["epoch"] for r in log] != list(range(1, len(rows) + 1)) or any(
                    not math.isfinite(v) or v <= 0 for r in log for k, v in r.items()) or any(len(r) != 7 for r in log):
                raise RuntimeError("FGL or reference-box loss missing, zero or not finite")
        state.update(completed=True)
        audit.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(f"[VERIFIED] {run}", flush=True)


if __name__ == "__main__":
    main()
