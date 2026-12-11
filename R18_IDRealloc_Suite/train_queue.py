#!/usr/bin/env python3
"""Sequential queue runner for R18_IDRealloc_Suite (supports priority / core / c1,c2 / all)."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent
TRAIN_SCRIPT = SUITE_DIR / "train_single_exp.py"

SHORT_MAP = {
    "base": "00_Baseline_R18",
    "r18": "00_Baseline_R18",
    "p1a": "P1a_StemOnly",
    "p1b": "P1b_S2TrimOnly",
    "p2a": "P2a_S5_256_Only",
    "p2b": "P2b_S5_384_Only",
    "p3a": "P3a_S3Deep3_Only",
    "p3b": "P3b_PolyP23_Only",
    "p5": "P5_IsoCSLC_Only",
    "c1": "C1_IDRealloc_IsoCSLC_256",
    "c2": "C2_IDRealloc_IsoCSLC_384",
    "h1": "01_H1_CompactStemS2",
    "h2a": "02_H2a_S5_256",
    "h2b": "03_H2b_S5_384",
    "h3a": "04_H3a_P3Deep3_PolyDown",
    "h3b": "05_H3b_P3Deep4_PolyDown",
    "h4a": "06_H4a_Full_RF_S5_256",
    "h4b": "07_H4b_Full_RF_S5_384",
}
PRESETS = {
    "priority": [
        "00_Baseline_R18",
        "P1a_StemOnly",
        "P1b_S2TrimOnly",
        "P2a_S5_256_Only",
        "P2b_S5_384_Only",
        "P3a_S3Deep3_Only",
        "P3b_PolyP23_Only",
        "P5_IsoCSLC_Only",
    ],
    "priority_combo": [
        "00_Baseline_R18",
        "P1a_StemOnly",
        "P1b_S2TrimOnly",
        "P2a_S5_256_Only",
        "P2b_S5_384_Only",
        "P3a_S3Deep3_Only",
        "P3b_PolyP23_Only",
        "P5_IsoCSLC_Only",
        "C1_IDRealloc_IsoCSLC_256",
        "C2_IDRealloc_IsoCSLC_384",
    ],
    "combo": [
        "00_Baseline_R18",
        "C1_IDRealloc_IsoCSLC_256",
        "C2_IDRealloc_IsoCSLC_384",
    ],
    "core": [
        "00_Baseline_R18",
        "01_H1_CompactStemS2",
        "02_H2a_S5_256",
        "04_H3a_P3Deep3_PolyDown",
        "06_H4a_Full_RF_S5_256",
    ],
    "all": list(dict.fromkeys(SHORT_MAP.values())),
}


def parse_only(spec: str):
    key = spec.strip().lower()
    if key in PRESETS:
        return PRESETS[key]
    out = []
    for tok in spec.split(","):
        t = tok.strip()
        if not t:
            continue
        if t.lower() in SHORT_MAP:
            out.append(SHORT_MAP[t.lower()])
        elif t in PRESETS["all"]:
            out.append(t)
        else:
            raise ValueError(f"Unknown token '{t}'. Valid: priority, combo, core, all, p1a..h4b.")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="priority", help="priority | combo | core | all | comma-list")
    ap.add_argument("--data", default="dataset/DUT-Anti-UAV.yaml")
    ap.add_argument("--project", default="Final_R18_IDRealloc_Ablation/DUT-Anti-UAV")
    ap.add_argument("--device", default="0", help="Single GPU ID for sequential execution")
    ap.add_argument("--gpus", default="", help="Optional comma-separated physical GPU IDs for non-DDP parallel queue, e.g. 0,1,2,3")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    targets = parse_only(args.only)
    if not args.gpus.strip():
        for exp in targets:
            cmd = [
                sys.executable,
                "-u",
                str(TRAIN_SCRIPT),
                "--exp",
                exp,
                "--data",
                args.data,
                "--project",
                args.project,
                "--device",
                args.device,
            ]
            if args.smoke:
                cmd.append("--smoke")
            if args.resume:
                cmd.append("--resume")
            env = os.environ.copy()
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
            env.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
            env.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
            print(f"\n==================== RUNNING {exp} ====================", flush=True)
            subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)
        return

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    out_root = (REPO_ROOT / args.project).resolve()
    log_dir = out_root / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    queue = list(targets)
    running = {}
    failed = []
    print(f"[QUEUE] Targets ({len(targets)}): {targets} | GPUs: {gpus} | Project: {out_root}", flush=True)
    try:
        while queue or running:
            for g in list(running.keys()):
                exp, proc, fh = running[g]
                rc = proc.poll()
                if rc is not None:
                    fh.close()
                    print(f"[DONE] {exp} on GPU {g} exited with code {rc}", flush=True)
                    if rc != 0:
                        failed.append((exp, rc))
                    del running[g]
            for g in gpus:
                if g not in running and queue:
                    exp = queue.pop(0)
                    log_path = log_dir / f"{exp}.log"
                    fh = open(log_path, "a", encoding="utf-8")
                    env = os.environ.copy()
                    env["CUDA_VISIBLE_DEVICES"] = g
                    existing_pp = env.get("PYTHONPATH", "")
                    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
                    env.setdefault("OMP_NUM_THREADS", "4")
                    env.setdefault("MKL_NUM_THREADS", "4")
                    env.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
                    env.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
                    env["PYTHONUNBUFFERED"] = "1"
                    cmd = [
                        sys.executable,
                        "-u",
                        str(TRAIN_SCRIPT),
                        "--exp",
                        exp,
                        "--data",
                        args.data,
                        "--project",
                        args.project,
                        "--device",
                        g,
                    ]
                    if args.smoke:
                        cmd.append("--smoke")
                    if args.resume:
                        cmd.append("--resume")
                    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT)
                    running[g] = (exp, proc, fh)
                    print(f"[LAUNCH] {exp} -> GPU {g} (PID {proc.pid}) | log: {log_path}", flush=True)
            if running:
                time.sleep(10)
    except KeyboardInterrupt:
        for _, (_, proc, fh) in running.items():
            proc.terminate()
            fh.close()
        raise
    if failed:
        raise SystemExit(f"[ERROR] Failed experiments: {failed}")
    print(f"[ALL DONE] Completed all {len(targets)} R18_IDRealloc experiments.", flush=True)


if __name__ == "__main__":
    main()
