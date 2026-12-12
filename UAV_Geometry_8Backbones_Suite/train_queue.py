"""Dispatch ten independent jobs in order, one process per physical GPU."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_Geometry_8Backbones_Suite.runtime import DATASETS
from UAV_Geometry_8Backbones_Suite.specs import DEFAULT_PROJECT, SUITE, select
from UAV_Geometry_8Backbones_Suite.train_single_exp import run_parent, recipe


def gpu_list(raw):
    ids = [part.strip() for part in raw.split(",")]
    if not all(g.isdecimal() and str(int(g)) == g for g in ids) or len(set(ids)) != len(ids):
        raise ValueError("Provide unique physical GPU indices, e.g. --gpus 0,1,2,3")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None and not set(ids).issubset(mask.split(",")):
        raise ValueError(f"Requested GPU outside CUDA_VISIBLE_DEVICES={mask}")
    return ids


def command(name, args):
    cmd = [sys.executable, "-u", str(SUITE / "train_single_exp.py"), "--exp", name,
           "--device", "0", "--dataset", args.dataset, "--project", str(args.project.resolve())]
    if args.data:
        cmd.extend(("--data", str(args.data.resolve())))
    if args.smoke:
        cmd.append("--smoke")
    if args.force_restart:
        cmd.append("--force-restart")
    if args.execute:
        cmd.append("--execute")
    return cmd


def run(args):
    jobs = deque(select(args.only))
    gpus = gpu_list(args.gpus)
    parent = run_parent(args.project, args.dataset, args.smoke)
    print(f"[QUEUE] GPUs={gpus} output={parent} jobs={list(jobs)} recipe={recipe(args.smoke)}", flush=True)
    if not args.execute:
        for i, name in enumerate(jobs):
            print(f"[PLAN {i+1}] {command(name, args)}")
        return 0
    logs = parent / "_logs"
    logs.mkdir(parents=True, exist_ok=True)
    logs = Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d_%H%M%S_"), dir=logs))
    print(f"[LOGS] {logs}", flush=True)
    active = {}
    failed = []
    try:
        while jobs or active:
            for gpu in gpus:
                if gpu in active:
                    name, proc = active[gpu]
                    status = proc.poll()
                    if status is None:
                        continue
                    del active[gpu]
                    if status:
                        failed.append(name)
                    print(f"[{'FAILED' if status else 'DONE'}] GPU={gpu} {name} exit={status}", flush=True)
                if jobs:
                    name = jobs.popleft()
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONHASHSEED="0", PYTHONUTF8="1")
                    with (logs / f"{name}.log").open("wb") as log:
                        child = subprocess.Popen(command(name, args), env=env, stdin=subprocess.DEVNULL,
                                                 stdout=log, stderr=subprocess.STDOUT)
                    active[gpu] = (name, child)
                    print(f"[START] GPU={gpu} {name} pid={child.pid}", flush=True)
            if active:
                time.sleep(1)
    finally:
        for _, proc in active.values():
            if proc.poll() is None:
                proc.terminate()
        for _, proc in active.values():
            proc.wait()
    print(f"[SUMMARY] failed={failed} logs={logs}", flush=True)
    return int(bool(failed))


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--dataset", choices=DATASETS, default=DATASETS[0])
    p.add_argument("--data", type=Path)
    p.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--only", default="all", help="all or a comma-separated subset, e.g. r18,hrnet,K01")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--force-restart", action="store_true")
    p.add_argument("--execute", action="store_true")
    sys.exit(run(p.parse_args()))


if __name__ == "__main__":
    main()
