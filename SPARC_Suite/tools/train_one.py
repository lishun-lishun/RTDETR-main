"""Train one SPARC experiment (P0-P7) from scratch in a dedicated, non-overwriting directory.

Default is a dry run that validates the config, the dataset and prints the plan. Add --execute to train.
"""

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
from SPARC_Suite.specs import BASE, EXPERIMENTS, GENERATED, resolve  # noqa: E402
from SPARC_Suite.tools.generate import materialize  # noqa: E402
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, cuda_fp32, dataset_config, write_data  # noqa: E402
from UAV_Geometry_8Backbones_Suite.train_single_exp import run_lock  # noqa: E402
from UAV_Scratch_8_Suite.train_single_exp import recipe  # noqa: E402

SMOKE_CADN = dict(start_epoch=0, full_epoch=0)  # two smoke epochs would never reach epoch 3


def arguments():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--exp", required=True, help="P0 to P7 or the full experiment name")
    p.add_argument("--data", type=Path, default=ROOT / "dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--project", type=Path, default=ROOT / "runs/SPARC")
    p.add_argument("--device", default="0", help="Physical GPU when CUDA_VISIBLE_DEVICES is unset")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, choices=[8], default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke", action="store_true", help="Two epochs on 24 train / 2 val images; CA-DN from epoch 0")
    p.add_argument("--execute", action="store_true", help="Train. Without it only validate and print the plan.")
    return p.parse_args()


def paired_model(cfg_path, block, seed, smoke):
    """Build E0 with `seed`, then the experiment with the same seed; their state must be identical."""
    import torch

    from SPARC_Suite.core import attach
    from UAV_Scratch_8_Suite.model import digest
    from ultralytics.nn.tasks import RTDETRDetectionModel

    torch.random.default_generator.manual_seed(seed)
    ref = RTDETRDetectionModel(str(BASE), nc=1, verbose=False)
    native_hash = digest(ref)
    if block is None:
        if yaml.safe_load(cfg_path.read_text(encoding="utf-8")).get("sparc") is not None:
            raise RuntimeError("Native experiment must not carry a sparc block")
        return ref, native_hash, None
    with torch.random.fork_rng(devices=[]):  # keep the global RNG exactly where E0 leaves it
        torch.random.default_generator.manual_seed(seed)
        model = RTDETRDetectionModel(str(cfg_path), nc=1, verbose=False)
    if digest(model) != native_hash:
        raise RuntimeError("SPARC model initialization differs from E0")
    sparc = dict(model.yaml["sparc"])
    if smoke:
        sparc["cadn"] = dict(sparc["cadn"], **SMOKE_CADN)
    applied = attach(model, sparc)
    if digest(model) != native_hash:
        raise RuntimeError("attach() changed the state")
    return model, native_hash, applied


def check_runtime(t, locked, run, cfg_path):
    import torch

    from SPARC_Suite.core import SparcCriterion, SparcDecoder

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
    sparc = t.sparc_settings is not None
    head = t.model.model[-1]
    if sparc != isinstance(head, SparcDecoder) or sparc != isinstance(getattr(t.model, "criterion", None), SparcCriterion):
        raise RuntimeError("SPARC wiring mismatch")
    return dict(initial_native_sha256=t.native_hash, recipe=locked, model=cfg_path.name, sparc=t.sparc_settings,
                train_images=len(t.train_loader.dataset), val_images=len(t.test_loader.dataset),
                train_params=sum(p.numel() for p in params), tf32=False, ema=True,
                gpu=os.environ["CUDA_VISIBLE_DEVICES"], device=torch.cuda.get_device_name(0),
                torch=str(torch.__version__))


class EpochStats:
    def __init__(self):
        self.batches = self.clutter = self.images = self.with_clutter = 0
        self.score = 0.0

    def add(self, last):
        self.batches += 1
        n = int(last.get("clutter", 0))
        self.clutter += n
        self.images += int(last.get("images", 0))
        self.with_clutter += int(last.get("clutter_images", 0))
        self.score += n * float(last.get("clutter_enc_score", 0.0))

    def row(self, epoch, configured):
        return dict(epoch=epoch, batches=self.batches, cadn_configured=configured,
                    clutter_per_batch=self.clutter / max(self.batches, 1),
                    images_with_clutter=self.with_clutter / self.images if self.images else None,
                    clutter_enc_score=self.score / self.clutter if self.clutter else None)


def main():
    a = arguments()
    if a.seed < 0 or (a.workers != 4 and not a.smoke):
        raise ValueError("Expected seed >= 0 and 4 workers")
    materialize(check=True)
    name_exp = resolve(a.exp)
    block, epochs = EXPERIMENTS[name_exp]
    cfg_path = (GENERATED / f"{name_exp}.yaml").resolve()
    locked = dict(recipe(a.smoke), epochs=2 if a.smoke else epochs, seed=a.seed, workers=a.workers)
    project = a.project.resolve() / ("_smoke" if a.smoke else "")
    name = f"{name_exp}_seed{a.seed}_e{locked['epochs']}"
    run = project / name
    data = dataset_config(a.data.stem, a.data)
    if data["nc"] != 1:
        raise ValueError("This suite requires a single class")
    if run.exists():
        raise FileExistsError(f"Output exists. Choose a new project: {run}")
    print(f"[PLAN] {name_exp} -> {run} | train={data['train']} | sparc={block} | {locked}", flush=True)
    if not a.execute:
        return
    gpu = bind_gpu(a.device)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    from SPARC_Suite.core import cadn_count, plain, set_epoch
    from ultralytics.models.rtdetr.train import RTDETRTrainer

    cuda_fp32()
    with run_lock(project, name):
        run.mkdir(exist_ok=False)
        resolved = write_data(data, run / "_data", a.smoke)

        class SparcTrainer(RTDETRTrainer):
            def setup_model(self):
                if self.args.resume or self.resume or self.args.pretrained or Path(self.model).resolve() != cfg_path:
                    raise RuntimeError("This entry point only accepts a fresh generated configuration")
                self.model, self.native_hash, self.sparc_settings = paired_model(cfg_path, block, a.seed, a.smoke)
                return None

            def save_model(self):
                # Checkpoints must stay plain RT-DETR: no suite classes inside the pickles.
                with plain(self.model, self.ema.ema if self.ema else None):
                    return super().save_model()

            def build_dataset(self, img_path, mode="val", batch=None):
                with run_lock(project, f"labels-{mode}", wait=True):
                    return super().build_dataset(img_path, mode, batch)

        trainer = SparcTrainer(overrides=dict(locked, model=str(cfg_path), project=str(project), name=name,
                                              exist_ok=True, data=str(resolved), device=""))
        if trainer.save_dir.resolve() != run:
            raise RuntimeError(trainer.save_dir)
        audit = run / "recipe_check.json"
        state = dict(completed=False, smoke=a.smoke)
        stats = {}

        def verify(t):
            state.update(check_runtime(t, locked, run, cfg_path))
            audit.write_text(json.dumps(state, indent=2), encoding="utf-8")
            print(f"[SPARC] GPU={gpu}, R18 SHA256={t.native_hash}, sparc={t.sparc_settings}", flush=True)

        def begin(t):
            set_epoch(t.model, t.epoch)
            stats["epoch"] = EpochStats()

        def collect(t):
            stats["epoch"].add(getattr(t.model.model[-1], "sparc_last", {}) or {})

        def finish(t):
            cfg = (t.sparc_settings or {}).get("cadn", {})
            row = stats["epoch"].row(t.epoch + 1, cadn_count(cfg, t.epoch))
            with (run / "sparc_metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(f"SPARC_EPOCH {json.dumps(row)}", flush=True)

        trainer.add_callback("on_pretrain_routine_end", verify)
        trainer.add_callback("on_train_epoch_start", begin)
        trainer.add_callback("on_train_batch_end", collect)
        trainer.add_callback("on_train_epoch_end", finish)
        trainer.train()

        with (run / "results.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f, skipinitialspace=True))
        if [int(r["epoch"]) for r in rows] != list(range(1, locked["epochs"] + 1)) or any(
                not math.isfinite(float(v)) for row in rows for v in row.values()):
            raise RuntimeError("Invalid results.csv")
        for key in ("best", "last"):
            blob = (run / "weights" / f"{key}.pt").read_bytes()
            # args keep the YAML path, so look for pickled suite classes, not the folder name
            if not blob or any(s in blob for s in (b"SPARC_Suite.core", b"SparcDecoder", b"SparcCriterion")):
                raise RuntimeError(f"{key}.pt is empty or pickles SPARC_Suite classes")
        history = [json.loads(s) for s in (run / "sparc_metrics.jsonl").read_text().splitlines()]
        if [r["epoch"] for r in history] != list(range(1, len(rows) + 1)):
            raise RuntimeError("Incomplete SPARC epoch diagnostics")
        if block and block.get("cadn", {}).get("enabled") and not any(r["clutter_per_batch"] for r in history):
            raise RuntimeError("CA-DN was configured but never produced clutter queries")
        state.update(completed=True)
        audit.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(f"[VERIFIED] {run}", flush=True)


if __name__ == "__main__":
    main()
