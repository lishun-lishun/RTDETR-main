"""Single-node launcher. Each independent dataset gets a disjoint pair of GPUs."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from datetime import datetime

import yaml

if __package__:
    from .official import OUTPUT, REV, ROOT, SUITE, prepare
else:
    from official import OUTPUT, REV, ROOT, SUITE, prepare

DATASETS = ("DUT-Anti-UAV", "Det-Fly", "TIB-Net", "NPS-Drones")


def pairs(datasets, gpus):
    ids = [g.strip() for g in gpus.split(",")]
    if len(set(datasets)) != len(datasets) or not datasets:
        raise ValueError("Use each dataset once")
    if len(ids) != 2 * len(datasets) or not all(g.isdecimal() for g in ids):
        raise ValueError("Specify exactly two physical GPU IDs per dataset")
    ids = [str(int(g)) for g in ids]
    if len(set(ids)) != len(ids):
        raise ValueError("GPU pairs may not overlap")
    mask = os.getenv("CUDA_VISIBLE_DEVICES")
    if mask is not None and not set(ids) <= set(mask.split(",")):
        raise ValueError(f"GPUs outside the current CUDA_VISIBLE_DEVICES={mask}")
    return dict(zip(datasets, (",".join(ids[i:i+2]) for i in range(0, len(ids), 2))))


def resolve_data(dataset, custom):
    # Do not import the local training framework into an upstream worker.
    path = custom or ROOT / "dataset" / (dataset + ".yaml")
    if custom and not path.is_file():
        raise FileNotFoundError(path)
    cfg = yaml.safe_load(path.read_bytes()) if path.is_file() else {}
    base = path.resolve().parent / (cfg.get("path") or ".")
    roots = [base] if cfg else []
    if not custom:
        variants = {"Det-Fly": ["Det-Fly-1080P", "Det-Fly_yolo_std"],
                    "NPS-Drones": ["NPS-Drones-720P", "NPS-Drones-1080P", "NPS-Drones_yolo_std"]}
        folder = ROOT.parent / dataset
        roots.extend(folder / d for d in variants.get(dataset, []))
        roots.extend([folder, folder / dataset])
        if dataset == "TIB-Net":
            roots.append(ROOT.parent / "TIB-Net_yolo_std")
    for root in roots:
        splits = {}
        for key, default in (("train", "images/train"), ("val", "images/val"), ("test", "images/test")):
            target = root / cfg.get(key, default)
            if key == "val" and not target.exists() and not custom:
                target = root / "images/valid"
            if target.exists():
                splits[key] = target.resolve().as_posix()
        if "train" in splits and "val" in splits:
            if splits["train"] == splits["val"] or splits.get("test") == splits["val"]:
                raise ValueError(f"Refusing shared validation and training/test paths: {splits}")
            names = cfg.get("names", {0: "uav"})
            if len(names) != 1:
                raise ValueError("Expected a single UAV class")
            return dict(path=root.resolve().as_posix(), nc=1, names=names, **splits)
    raise FileNotFoundError(f"Missing separate train/val for {dataset}. Specify --data /path/to/data.yaml")


def launch(work, mask, smoke):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=mask, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    cmd = [sys.executable, "-u", "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
           "--nproc_per_node=2", str(SUITE / "worker.py"), str(work)]
    if smoke:
        cmd.append("--smoke")
    with (work / "train.log").open("xb") as log:
        return subprocess.Popen(cmd, env=env, cwd=work, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT)


def verify(work, epochs):
    for rank in (0, 1):
        info = json.loads((work / f"rank{rank}.json").read_text())
        if info["per_rank_batch"] != 8 or info["args"]["epochs"] != epochs:
            raise RuntimeError(f"Invalid rank audit {work}")
    with (work / "train/results.csv").open(encoding="utf-8-sig") as f:
        seq = [int(row[0]) for row in list(csv.reader(f))[1:] if row]
    if seq != list(range(1, epochs+1)):
        raise RuntimeError(f"Incomplete epoch sequence in {work}")
    for file in ("best.pt", "last.pt"):
        if not (work / "train/weights" / file).stat().st_size:
            raise ValueError(f"Empty {file}")


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--datasets", "--dataset", nargs="+", choices=DATASETS, default=[DATASETS[0]])
    p.add_argument("--data", type=Path, help="Explicit single dataset YAML")
    p.add_argument("--gpus", "--device", default="0,1")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--smoke", action="store_true", help="1 epoch, 32 train and 2 val images; separate output")
    args = p.parse_args()
    if args.data and len(args.datasets) != 1:
        p.error("--data requires a single dataset")
    plan = pairs(args.datasets, args.gpus)
    data = {n: resolve_data(n, args.data) for n in plan}
    settings = prepare()
    epochs = 1 if args.smoke else settings["epochs"]
    for n, mask in plan.items():
        print(f"[PLAN] {n} GPUs={mask} epochs={epochs} batch=16 (8+8) {data[n]}", flush=True)
    if not args.execute:
        print("[DRY RUN] Pass --execute to start")
        return
    if "LOCAL_RANK" in os.environ:
        p.error("Run this launcher directly, outside torchrun")
    import torch
    if not torch.distributed.is_nccl_available():
        raise RuntimeError("Linux with NCCL and two CUDA devices required")
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    if visible is None:
        if max(int(g) for mask in plan.values() for g in mask.split(",")) >= torch.cuda.device_count():
            raise RuntimeError("Some requested GPUs are not visible")
    elif torch.cuda.device_count() < 2 * len(plan):
        raise RuntimeError("Not enough GPUs visible")
    OUTPUT.mkdir(exist_ok=True)
    prefix = ("smoke_" if args.smoke else "run_") + datetime.now().strftime("%Y%m%d_%H%M%S_")
    base = Path(tempfile.mkdtemp(prefix=prefix, dir=OUTPUT))
    print(f"[RUN] {base} upstream={REV}", flush=True)
    for n, cfg in data.items():
        work = base / n
        work.mkdir()
        if args.smoke:
            # Operate on a small copy only. No test data in training or smoke validation.
            import shutil
            for key, count in (("train", 32), ("val", 2)):
                images = work / "images" / key
                labels = work / "labels" / key
                images.mkdir(parents=True)
                labels.mkdir(parents=True)
                for img in sorted(Path(cfg[key]).iterdir()):
                    if img.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp"):
                        continue
                    label = Path(str(img).replace(os.sep+"images"+os.sep, os.sep+"labels"+os.sep)).with_suffix(".txt")
                    if label.is_file() and label.stat().st_size:
                        shutil.copyfile(img, images / img.name)
                        shutil.copyfile(label, labels / label.name)
                        count -= 1
                        if count == 0:
                            break
                if count:
                    raise ValueError(f"Insufficient labeled images in {cfg[key]}")
                cfg[key] = images.as_posix()
            cfg.update(path=work.as_posix())
            cfg.pop("test", None)
        (work / "data.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    jobs = {}
    failed = []
    try:
        for name, mask in plan.items():
            jobs[name] = launch(base / name, mask, args.smoke)
            print(f"[START] {name} pid={jobs[name].pid} log={base/name/'train.log'}", flush=True)
        for name, child in jobs.items():
            if child.wait():
                failed.append(name)
                continue
            verify(base / name, epochs)
            print(f"[DONE] {name}", flush=True)
    finally:
        for child in jobs.values():
            if child.poll() is None:
                child.terminate()
    if failed:
        raise SystemExit(f"Failed: {failed}. See {base}/<dataset>/train.log")


if __name__ == "__main__":
    main()
