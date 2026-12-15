"""Single-GPU reproducible trainer for SGP_DETR_Suite (supports --track imagenet / scratch)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

from ._env import bootstrap_env

bootstrap_env()

from .runtime import (
    DATASETS,
    bind_gpu,
    configure_cuda_determinism,
    dataset_config,
    locked_recipe,
    write_data_yaml,
    write_smoke_dataset,
)
from .specs import DEFAULT_PROJECT, EXPERIMENTS, ROOT_DIR, model_file


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, text=True).strip()
    except Exception:
        return "unknown"


def verify_training_csv(run_dir: Path, expected_epochs: int) -> None:
    csv_path = run_dir / "results.csv"
    if not csv_path.is_file():
        raise RuntimeError(f"Missing results.csv in {run_dir}")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = [{k.strip(): (v.strip() if v is not None else "") for k, v in r.items() if k is not None} for r in csv.DictReader(f)]
    epochs_seen = [int(float(r["epoch"])) for r in rows]
    if epochs_seen != list(range(1, expected_epochs + 1)):
        raise RuntimeError(f"Expected epochs 1..{expected_epochs}, got {epochs_seen}")
    for r in rows:
        for k, v in r.items():
            if not math.isfinite(float(v)):
                raise RuntimeError(f"Non-finite value in results.csv col={k} row={r['epoch']}")
    for wf in ("best.pt", "last.pt"):
        wp = run_dir / "weights" / wf
        if not wp.is_file() or wp.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty checkpoint: {wp}")


def run_single(args: argparse.Namespace) -> Path:
    spec = EXPERIMENTS[args.exp]
    cfg_path = model_file(args.exp)
    if args.project is None:
        base_proj = DEFAULT_PROJECT / args.track / args.dataset
    else:
        base_proj = Path(args.project)
    if args.smoke:
        parent = (base_proj / "_smoke").resolve()
    else:
        parent = base_proj.resolve()

    run_name = args.exp if args.seed == 0 else f"{args.exp}_seed{args.seed}"
    run_dir = parent / run_name

    hyp = locked_recipe(epochs=args.epochs, batch=args.batch, seed=args.seed, smoke=args.smoke)

    if args.synthetic_smoke:
        data_meta = {"path": str(run_dir / "_data"), "nc": 1, "names": {0: "UAV"}}
    else:
        data_meta = dataset_config(args.dataset, args.data, required=("train", "val"))
        if int(data_meta["nc"]) != 1:
            raise ValueError(f"Expected single-class dataset, got nc={data_meta['nc']}")

    print(
        f"[PLAN] exp={args.exp} track={args.track} dataset={args.dataset} "
        f"epochs={hyp['epochs']} batch={hyp['batch']} seed={args.seed} -> {run_dir}",
        flush=True,
    )
    if not args.execute:
        print("[DRY RUN] Add --execute to launch training.", flush=True)
        return run_dir

    gpu_id = bind_gpu(args.device)
    configure_cuda_determinism(allow_tf32=False)

    import torch
    from ultralytics.models.rtdetr.train import RTDETRTrainer
    from ultralytics.nn.tasks import RTDETRDetectionModel
    from .pretrained import load_resnet18d_into_sgp_detector, load_resnet18d_state_dict

    if args.force_restart and run_dir.exists():
        shutil.rmtree(run_dir)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Run directory exists: {run_dir}. Pass --force-restart or another --project.")
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic_smoke:
        resolved_data = write_smoke_dataset(run_dir / "_data")
    else:
        resolved_data = write_data_yaml(data_meta, run_dir / "_data", smoke=args.smoke)

    pretrained_info = {"mode": args.track, "mapped_tensors": 0}
    if args.track == "imagenet":
        src_sd, src_label, src_sha = load_resnet18d_state_dict(args.backbone_weights)

    class SGPTrainer(RTDETRTrainer):
        def setup_model(self):
            torch.manual_seed(args.seed)
            self.model = RTDETRDetectionModel(str(cfg_path), nc=self.data["nc"], verbose=True)
            if args.track == "imagenet":
                pretrained_info.update(
                    load_resnet18d_into_sgp_detector(self.model, src_sd, src_label=src_label, sha256=src_sha)
                )
            return None

    trainer = SGPTrainer(
        overrides={
            **hyp,
            "model": str(cfg_path),
            "data": str(resolved_data),
            "project": str(parent),
            "name": run_name,
            "device": "",
            "exist_ok": True,
        }
    )

    manifest = {
        "experiment": args.exp,
        "factors": list(spec.factors),
        "track": args.track,
        "dataset": args.dataset,
        "smoke": bool(args.smoke),
        "synthetic_smoke": bool(args.synthetic_smoke),
        "git_head": _git_head(),
        "gpu_physical": gpu_id,
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": str(torch.__version__),
        "recipe": hyp,
        "pretrained": pretrained_info,
        "completed": False,
    }

    def _on_pretrain_end(t):
        manifest["train_params"] = sum(p.numel() for p in t.model.parameters())
        manifest["train_images"] = len(t.train_loader.dataset)
        manifest["val_images"] = len(t.test_loader.dataset)
        (run_dir / "recipe_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    trainer.add_callback("on_pretrain_routine_end", _on_pretrain_end)
    trainer.train()

    verify_training_csv(run_dir, hyp["epochs"])
    manifest["completed"] = True
    (run_dir / "recipe_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] {args.exp} saved to {run_dir}", flush=True)
    return run_dir


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp", required=True, choices=list(EXPERIMENTS.keys()))
    p.add_argument("--track", choices=("imagenet", "scratch"), default="imagenet")
    p.add_argument("--backbone-weights", default="")
    p.add_argument("--dataset", choices=DATASETS, default="DUT-Anti-UAV")
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--project", type=Path, default=None)
    p.add_argument("--device", default="0")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--synthetic-smoke", action="store_true")
    p.add_argument("--force-restart", action="store_true")
    p.add_argument("--execute", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.synthetic_smoke:
        args.smoke = True
    run_single(args)


if __name__ == "__main__":
    main()
