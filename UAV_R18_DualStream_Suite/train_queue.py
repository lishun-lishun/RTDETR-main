"""One independent process per physical GPU (non-DDP, default 200 epochs per model)."""
from __future__ import annotations

import argparse
from collections import deque
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_Geometry_8Backbones_Suite.runtime import DATASETS, dataset_config
from UAV_Geometry_8Backbones_Suite.train_queue import gpu_list
from UAV_Geometry_8Backbones_Suite.train_single_exp import run_lock, run_parent
from UAV_R18_DualStream_Suite import specs
from UAV_R18_DualStream_Suite.train_single_exp import DEFAULT_EPOCHS, recipe
from UAV_Scratch_8_Suite.train_queue import environment, stop


def command(args, name: str):
    cmd = [
        sys.executable, "-u", str(specs.SUITE / "train_single_exp.py"),
        "--exp", name,
        "--device", "0",
        "--epochs", str(args.epochs),
        "--dataset", args.dataset,
        "--project", str(args.project.resolve()),
    ]
    if args.data:
        cmd.extend(["--data", str(args.data.resolve())])
    for flag in ("smoke", "force_restart", "execute"):
        if getattr(args, flag):
            cmd.append("--" + flag.replace("_", "-"))
    return cmd


def dispatch(args, parent: Path, jobs: deque, devices: list[str]) -> int:
    logs = parent / "_logs"
    logs.mkdir(parents=True, exist_ok=True)
    logs = Path(tempfile.mkdtemp(dir=logs, prefix=time.strftime("%Y%m%d_%H%M%S_")))
    print(f"[LOGS] {logs} queue_pid={os.getpid()}", flush=True)
    active, failures = {}, []
    try:
        while jobs or active:
            for gpu in devices:
                if gpu in active:
                    name, child = active[gpu]
                    rc = child.poll()
                    if rc is None:
                        continue
                    del active[gpu]
                    if rc:
                        failures.append((name, rc))
                    print(f"[{'FAILED' if rc else 'DONE'}] GPU={gpu} {name} exit={rc}", flush=True)
                if jobs:
                    name = jobs.popleft()
                    path = logs / (name + ".log")
                    with path.open("xb") as stream:
                        child = subprocess.Popen(
                            command(args, name),
                            cwd=specs.ROOT,
                            env=environment(gpu),
                            stdin=subprocess.DEVNULL,
                            stdout=stream,
                            stderr=subprocess.STDOUT,
                        )
                    active[gpu] = (name, child)
                    print(f"[START] GPU={gpu} {name} pid={child.pid} log={path}", flush=True)
            if active:
                time.sleep(1)
    finally:
        for _, child in active.values():
            if child.poll() is None:
                child.terminate()
        for _, child in active.values():
            child.wait()
    print(f"[SUMMARY] failures={failures} logs={logs}", flush=True)
    return int(bool(failures))


def run(args) -> int:
    devices = gpu_list(args.gpus)
    jobs = deque(specs.select(args.only))
    parent = run_parent(args.project, args.dataset, args.smoke)
    data = dataset_config(args.dataset, args.data)
    if len(data["names"]) != 1:
        raise ValueError("Expected a single-class dataset")
    locked = recipe(args.smoke, epochs=args.epochs)
    print(f"[QUEUE] data={data['path']} output={parent} smoke={args.smoke} recipe={locked}")
    for i, name in enumerate(jobs):
        gpu = devices[i] if i < len(devices) else "next-free"
        print(f"[PLAN] GPU={gpu} {specs.model_file(name).name} -> {parent / name} (epochs={locked['epochs']})")
        if not args.force_restart and (parent / name).exists() and any((parent / name).iterdir()):
            raise FileExistsError(f"{parent / name} exists. Use another --project or --force-restart to archive.")
    if not args.execute:
        print("[DRY RUN] No training. Use --execute to start.")
        return 0
    with run_lock(parent, "queue"):
        return dispatch(args, parent, jobs, devices)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--dataset", choices=DATASETS, default=DATASETS[0])
    p.add_argument("--data", type=Path)
    p.add_argument("--project", type=Path, default=specs.PROJECT)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    p.add_argument("--only", default="all", help="all or comma-separated experiment IDs")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--force-restart", action="store_true")
    p.add_argument("--execute", action="store_true")
    signal.signal(signal.SIGTERM, stop)
    sys.exit(run(p.parse_args()))


if __name__ == "__main__":
    main()
