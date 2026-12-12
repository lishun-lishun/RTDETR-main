"""Train one B4 neck with the original B4 recipe. Without --execute only display the plan."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_B4_Neck_Suite.install import install
from UAV_B4_Neck_Suite.specs import DEFAULT_PROJECT, NAMES, ROOT, config, key, output
from UAV_Geometry_8Backbones_Suite.runtime import DATASETS, bind_gpu, dataset_config, write_data
from UAV_Geometry_8Backbones_Suite.train_single_exp import run_lock


def recipe(smoke=False):
    # Deliberately use the same merger, including its filtering of micro_batch/test_batch.
    from UAV_10Backbones_Suite.train_single_exp import load_base_cfg_overrides
    values = load_base_cfg_overrides()
    if smoke:
        values["epochs"] = 2
    return values


def check_args(run, expected):
    actual = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
    diff = {k: (actual.get(k), v) for k, v in expected.items() if actual.get(k) != v}
    if diff:
        raise RuntimeError(f"Training options differ from B4 (actual, expected): {diff}")


def completed_epochs(run):
    path = run / "results.csv"
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, skipinitialspace=True))
    for i, row in enumerate(rows, 1):
        if int(row["epoch"]) != i or not all(math.isfinite(float(x)) for x in row.values()):
            raise ValueError(f"Discontinuous or non-finite {path}, row {i}")
    return len(rows)


def validate_run(run, expected):
    check_args(run, expected)
    count = completed_epochs(run)
    if count != expected["epochs"]:
        raise RuntimeError(f"Incomplete run {run}: {count}/{expected['epochs']}")
    for name in ("best.pt", "last.pt"):
        if not (run / "weights" / name).is_file():
            raise FileNotFoundError(run / "weights" / name)


def prepare(parent, code, force, expected):
    run = parent / NAMES[code]
    if run.is_symlink() or run.resolve() != run or run == ROOT or run in ROOT.parents:
        raise ValueError(f"Unsafe run directory {run}")
    if run.exists() and force:
        # Empty the active slot without losing previous weights or appending to old results.csv.
        backup = parent / "_previous"
        if backup.resolve() != backup:
            raise ValueError(f"Unsafe backup directory {backup}")
        backup.mkdir(exist_ok=True)
        previous = backup / f"{run.name}_{time.time_ns()}"
        run.rename(previous)
        print(f"[RESTART] prior outputs moved to {previous}", flush=True)
    done = completed_epochs(run)
    if done >= expected["epochs"]:
        validate_run(run, expected)
        print(f"[SKIP] {run} complete", flush=True)
        return None, None
    last = run / "weights/last.pt"
    if done:
        check_args(run, expected)
        if not last.is_file():
            raise RuntimeError(f"{last} missing. To start fresh use --force-restart.")
    elif last.exists() or (run / "results.csv").exists():
        raise RuntimeError(f"Inconsistent partial run {run}. Inspect or use --force-restart.")
    run.mkdir(parents=True, exist_ok=True)
    return run, last if done else None


def audit_stem(stem, source):
    import torch
    from ultralytics.nn.modules.hrnet_lite_suite import _extract_state_dict

    src = _extract_state_dict(source)
    pairs = {k: k.replace("trans_p2.", "transition1.0.").replace("trans_p3.", "transition1.1.0.")
             for k in stem.state_dict() if not k.endswith("num_batches_tracked")}
    values = stem.state_dict()
    missing = [k for k, orig in pairs.items() if orig not in src or not torch.equal(values[k].cpu(), src[orig])]
    if missing:
        raise RuntimeError(f"B4 W18 initialization mismatch: {missing[:5]}")
    default_bn = all(torch.all(v == int(k.endswith("running_var"))).item() for k, v in values.items()
                     if k.endswith(("running_mean", "running_var")))
    if default_bn:
        print("[WARN] W18 stem BN statistics are all defaults. Verify the weight source before claiming ImageNet initialization.")
    return {"matched_stem_tensors": len(pairs), "default_bn": default_bn}


def train(args):
    code = key(args.exp)
    parent = output(args.project, args.dataset, args.smoke)
    cfg = config(code)
    install()
    print(f"[PLAN] {cfg.name} -> {parent / NAMES[code]} device={args.device} smoke={args.smoke}", flush=True)
    if not args.execute:
        return
    dataset = dataset_config(args.dataset, args.data)
    gpu = bind_gpu(args.device)
    import torch
    from ultralytics.models.rtdetr.train import RTDETRTrainer
    from RTDETR_Exp31_32_Ablation.train_8exp import pin_hrnet_pretrained
    from UAV_10Backbones_Suite.train_single_exp import resolve_effective_device

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected a single visible CUDA device")
    expected = recipe(args.smoke)
    print(f"[DEVICE] {gpu} -> cuda:0 {torch.cuda.get_device_name(0)} [RECIPE] {expected}", flush=True)
    with run_lock(parent, NAMES[code]):
        with run_lock(parent, "w18", wait=True):
            source = pin_hrnet_pretrained()
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        run, resume = prepare(parent, code, args.force_restart, expected)
        if run is None:
            return
        audit = run / "b4_run.json"
        if resume:
            prior = json.loads(audit.read_text(encoding="utf-8"))
            if (prior["code"] != code or prior["w18_sha256"] != digest
                    or prior["dataset"] != json.loads(json.dumps(dataset))):
                raise RuntimeError("Resume inputs changed. Use a new project directory.")
            data = run / "_data/data.yaml"
            if not data.is_file():
                raise FileNotFoundError(data)
        else:
            data = write_data(dataset, run / "_data", args.smoke)

        class Trainer(RTDETRTrainer):
            def build_dataset(self, img_path, mode="val", batch=None):
                # Serialize shared label cache creation only.
                with run_lock(parent, f"labels-{mode}", wait=True):
                    return super().build_dataset(img_path, mode, batch)

        opts = dict(expected, model=str(resume or cfg), data=str(data), project=str(parent),
                    name=run.name, exist_ok=True, device=resolve_effective_device("0"))
        if resume:
            opts["resume"] = str(resume)
        trainer = Trainer(overrides=opts)
        if trainer.save_dir.resolve() != run:
            raise RuntimeError(f"Unexpected trainer output: {trainer.save_dir}")
        check_args(run, expected)

        def check_runtime(t):
            model = t.model
            if (t.amp or t.batch_size != 8 or t.accumulate != 1 or t.args.workers != 4
                    or not isinstance(t.optimizer, torch.optim.AdamW)
                    or any(g["betas"][0] != 0.9 for g in t.optimizer.param_groups)
                    or any(p.dtype != torch.float32 for p in model.parameters())
                    or model.yaml.get("b4_neck", "N00") != code
                    or getattr(model.model[15], "mode", "N00") != code):
                raise RuntimeError("B4 runtime recipe or graph mismatch")
            if resume and t.start_epoch != completed_epochs(run):
                raise RuntimeError("Checkpoint epoch disagrees with results.csv")
            init = prior["initialization"] if resume else audit_stem(model.model[0].stem, source)
            record = dict(code=code, model=run.name, dataset=dataset, gpu=gpu, smoke=args.smoke,
                          recipe=expected, w18_file=str(source), w18_sha256=digest, initialization=init,
                          train_params=sum(p.numel() for p in model.parameters()))
            if len(t.data["names"]) == 1 and record["train_params"] != 12250164:
                raise RuntimeError("Unexpected single-class B4 parameter count")
            audit.write_text(json.dumps(record, indent=2), encoding="utf-8")
            print(f"[VERIFIED] {code} AdamW beta1=0.9 FP32 W18={digest} {init}", flush=True)

        trainer.add_callback("on_pretrain_routine_end", check_runtime)
        trainer.train()
        validate_run(run, expected)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--exp", required=True)
    p.add_argument("--dataset", choices=DATASETS, default=DATASETS[0])
    p.add_argument("--data", type=Path)
    p.add_argument("--device", default="0")
    p.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    p.add_argument("--force-restart", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--execute", action="store_true")
    train(p.parse_args())


if __name__ == "__main__":
    main()
