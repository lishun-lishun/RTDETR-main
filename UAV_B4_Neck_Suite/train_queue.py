"""Dispatch N01..N08 by default. Each worker sees just its physical GPU as local CUDA 0."""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_B4_Neck_Suite.install import install
from UAV_B4_Neck_Suite.specs import DEFAULT_PROJECT, NAMES, ROOT, SUITE, config, output, select
from UAV_Geometry_8Backbones_Suite.runtime import DATASETS, dataset_config
from UAV_Geometry_8Backbones_Suite.train_queue import gpu_list


def gpu_slots(raw, share_gpu=None):
    """One slot per GPU, plus one explicit extra worker on a selected physical GPU."""
    slots = gpu_list(raw)
    if share_gpu is not None:
        if share_gpu not in slots:
            raise ValueError("--share-gpu must be a physical GPU listed in --gpus")
        slots.append(share_gpu)
    return slots


def command(args, code):
    cmd = [sys.executable, "-u", str(SUITE / "train_single_exp.py"), "--exp", code, "--device", "0",
           "--project", str(args.project.resolve()), "--dataset", args.dataset]
    if args.data:
        cmd.extend(("--data", str(args.data.resolve())))
    for flag in ("smoke", "force_restart", "execute"):
        if getattr(args, flag):
            cmd.append("--" + flag.replace("_", "-"))
    return cmd


def environment(gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1", PYTHONUTF8="1")
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    if os.name != "nt":
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return env


def run(args):
    install()
    slots = gpu_slots(args.gpus, args.share_gpu)
    jobs = deque(select(args.only))
    parent = output(args.project, args.dataset, args.smoke)
    data = dataset_config(args.dataset, args.data)
    print(f"[QUEUE] output={parent} data={data['path']} GPU_slots={slots} jobs={len(jobs)} smoke={args.smoke}", flush=True)
    for i, code in enumerate(jobs):
        cfg = config(code)
        gpu = slots[i] if i < len(slots) else "next-free"
        print(f"[PLAN] GPU={gpu} {code} {cfg.name} -> {parent / NAMES[code]}", flush=True)
    if not args.execute:
        print("[DRY RUN] Use --execute to train.")
        return 0

    logs = parent / "_logs"
    logs.mkdir(parents=True, exist_ok=True)
    logs = Path(tempfile.mkdtemp(dir=logs, prefix=time.strftime("%Y%m%d_%H%M%S_")))
    active, failures = {}, []
    print(f"[LOGS] {logs} queue_pid={os.getpid()}", flush=True)
    try:
        while jobs or active:
            # Key by slot so two processes on the same physical GPU are tracked independently.
            for slot, g in enumerate(slots):
                if slot in active:
                    code, proc = active[slot]
                    rc = proc.poll()
                    if rc is None:
                        continue
                    del active[slot]
                    if rc:
                        failures.append((code, rc))
                    print(f"[{'FAILED' if rc else 'DONE'}] GPU={g} {code} exit={rc}", flush=True)
                if jobs:
                    code = jobs.popleft()
                    path = logs / (NAMES[code] + ".log")
                    with path.open("xb") as log:
                        child = subprocess.Popen(command(args, code), cwd=ROOT, env=environment(g),
                                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                    active[slot] = (code, child)
                    print(f"[START] GPU={g} {code} pid={child.pid} log={path}", flush=True)
            if active:
                time.sleep(1)
    finally:
        for _, proc in active.values():
            if proc.poll() is None:
                proc.terminate()
        for _, proc in active.values():
            proc.wait()
    print(f"[SUMMARY] failed={failures} logs={logs}", flush=True)
    return int(bool(failures))


def stop(signum, frame):
    raise SystemExit(128 + signum)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--share-gpu", metavar="ID", help="Append a second concurrent worker on this GPU in --gpus")
    p.add_argument("--dataset", choices=DATASETS, default=DATASETS[0])
    p.add_argument("--data", type=Path)
    p.add_argument("--project", type=Path, default=DEFAULT_PROJECT, help="Parent of the dataset directory")
    p.add_argument("--only", default="all", help="all = N01..N08, with_base = N00..N08, or e.g. N02,N06")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--force-restart", action="store_true")
    p.add_argument("--execute", action="store_true")
    signal.signal(signal.SIGTERM, stop)
    sys.exit(run(p.parse_args()))


if __name__ == "__main__":
    main()
