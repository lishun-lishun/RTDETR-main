"""Multi-GPU isolated parallel queue for SGP_DETR_Suite (1 process per physical GPU)."""
from __future__ import annotations

import argparse
from collections import deque
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from ._env import bootstrap_env

bootstrap_env()

from .runtime import DATASETS
from .specs import DEFAULT_PROJECT, ROOT_DIR, select


def _child_env(gpu: str) -> dict:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    return env


def _command(args: argparse.Namespace, name: str) -> list[str]:
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "SGP_DETR_Suite.train_single",
        "--exp",
        name,
        "--track",
        args.track,
        "--dataset",
        args.dataset,
        "--device",
        "0",
        "--epochs",
        str(args.epochs),
        "--batch",
        str(args.batch),
        "--seed",
        str(args.seed),
    ]
    if args.backbone_weights:
        cmd.extend(["--backbone-weights", str(args.backbone_weights)])
    if args.data:
        cmd.extend(["--data", str(args.data.resolve())])
    if args.project:
        cmd.extend(["--project", str(args.project.resolve())])
    for flag in ("smoke", "synthetic_smoke", "force_restart", "execute"):
        if getattr(args, flag):
            cmd.append("--" + flag.replace("_", "-"))
    return cmd


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", default="main8")
    p.add_argument("--track", choices=("imagenet", "scratch"), default="imagenet")
    p.add_argument("--backbone-weights", default="")
    p.add_argument("--dataset", choices=DATASETS, default="DUT-Anti-UAV")
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--project", type=Path, default=None)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--synthetic-smoke", action="store_true")
    p.add_argument("--force-restart", action="store_true")
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()

    devices = [g.strip() for g in args.gpus.split(",") if g.strip()]
    jobs = deque(select(args.only))
    base_proj = Path(args.project) if args.project else (DEFAULT_PROJECT / args.track / args.dataset)
    if args.smoke or args.synthetic_smoke:
        args.smoke = True
        parent = (base_proj / "_smoke").resolve()
    else:
        parent = base_proj.resolve()

    print(f"[QUEUE] track={args.track} dataset={args.dataset} jobs={len(jobs)} gpus={devices} out={parent}")
    for i, name in enumerate(jobs):
        print(f"  [{i}] GPU={devices[i] if i < len(devices) else 'next'} {name}")

    if not args.execute:
        print("[DRY RUN] Pass --execute to start queue.")
        return 0

    logs = parent / "_logs"
    logs.mkdir(parents=True, exist_ok=True)
    run_logs = Path(tempfile.mkdtemp(dir=logs, prefix=time.strftime("%Y%m%d_%H%M%S_")))
    print(f"[LOGS] {run_logs}", flush=True)

    active, failures = {}, []
    try:
        while jobs or active:
            for gpu in devices:
                if gpu in active:
                    name, child = active[gpu]
                    rc = child.poll()
                    if rc is not None:
                        del active[gpu]
                        if rc != 0:
                            failures.append((name, rc))
                        print(f"[{'FAILED' if rc else 'DONE'}] GPU={gpu} {name} rc={rc}", flush=True)
                if jobs and gpu not in active:
                    name = jobs.popleft()
                    log_file = run_logs / f"{name}.log"
                    with log_file.open("xb") as stream:
                        child = subprocess.Popen(
                            _command(args, name),
                            cwd=ROOT_DIR,
                            env=_child_env(gpu),
                            stdin=subprocess.DEVNULL,
                            stdout=stream,
                            stderr=subprocess.STDOUT,
                        )
                    active[gpu] = (name, child)
                    print(f"[START] GPU={gpu} {name} pid={child.pid}", flush=True)
            if active:
                time.sleep(1.0)
    finally:
        for _, child in active.values():
            if child.poll() is None:
                child.terminate()
        for _, child in active.values():
            child.wait()

    print(f"[SUMMARY] failures={failures} logs={run_logs}", flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
