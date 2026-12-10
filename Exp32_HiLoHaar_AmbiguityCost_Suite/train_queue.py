#!/usr/bin/env python3
"""Multi-GPU launcher for 09_Full_Exp32_HiLoHaar_AmbiguityCost (and optional companion 07b/05b rows)."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

SUITE_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = SUITE_DIR / "manifest.json"


def prepare_abs_data_yaml(raw_yaml: str, out_dir: Path) -> Path:
    candidates = [
        Path(raw_yaml),
        out_dir / "_DUT-Anti-UAV.abs.yaml",
        REPO_ROOT / "dataset" / "DUT-Anti-UAV.yaml",
        REPO_ROOT / "final_model" / "_yamls" / "DUT-Anti-UAV.yaml",
    ]
    src = next((p for p in candidates if p.is_file()), None)
    if src is None:
        try:
            from RTDETR_Final_Paper_Suite.train_final_suite import resolve_dataset_yaml

            src = Path(resolve_dataset_yaml("DUT-Anti-UAV"))
        except Exception:
            from RTDETR_Exp31_32_Ablation.train_8exp import resolve_abs_dataset_yaml

            return resolve_abs_dataset_yaml("DUT-Anti-UAV", out_root=out_dir)
    cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
    base = Path(cfg.get("path", src.parent))
    if not base.is_absolute():
        base = (REPO_ROOT / base).resolve()
    fixed = dict(cfg)
    fixed["path"] = str(base)
    for k in ("train", "val", "test"):
        if k in fixed and fixed[k] and not Path(fixed[k]).is_absolute():
            fixed[k] = str((base / fixed[k]).resolve())
    if fixed.get("val") and not Path(fixed["val"]).exists() and fixed.get("test") and Path(fixed["test"]).exists():
        fixed["val"] = fixed["test"]
    out_yaml = out_dir / "_DUT-Anti-UAV.abs.yaml"
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(yaml.safe_dump(fixed, sort_keys=False), encoding="utf-8")
    return out_yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-root", type=str, default="Final_Exp32_Original_Ablation/DUT-Anti-UAV")
    parser.add_argument("--data", type=str, default="Final_Exp32_Original_Ablation/DUT-Anti-UAV/_DUT-Anti-UAV.abs.yaml")
    parser.add_argument("--gpus", type=str, default="0")
    parser.add_argument("--all3", action="store_true", help="Run all 3 AmbiguityCost rows (09 + 07b + 05b); default runs only 09")
    parser.add_argument("--only", type=str, default="", help="Comma-separated experiment names")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    out_root = REPO_ROOT / args.save_root
    out_root.mkdir(parents=True, exist_ok=True)
    data_yaml = prepare_abs_data_yaml(args.data, out_root)
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]

    items = manifest["experiments"]
    if args.only:
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        items = [it for it in items if it["name"] in want]
    elif not args.all3:
        items = [it for it in items if it["name"] == "09_Full_Exp32_HiLoHaar_AmbiguityCost"]

    print(f"[INFO] Save root : {out_root}")
    print(f"[INFO] Data YAML : {data_yaml}")
    print(f"[INFO] GPUs      : {gpus}")
    print(f"[INFO] Selected  : {[it['name'] for it in items]}")

    if not args.execute:
        for idx, it in enumerate(items):
            g = gpus[idx % len(gpus)]
            print(
                f"[DRY-RUN] CUDA_VISIBLE_DEVICES={g} python -u Exp32_HiLoHaar_AmbiguityCost_Suite/train_single_exp.py "
                f"--name {it['name']} --model-yaml {REPO_ROOT / it['yaml']} --data-yaml {data_yaml} "
                f"--project {out_root} --device {g} --epochs {args.epochs} --batch {args.batch} "
                f"--workers {args.workers} --seed {args.seed}"
            )
        print("[DRY-RUN] Pass --execute to start training.")
        return

    from train_single_exp import pin_hrnet_pretrained
    pin_hrnet_pretrained()

    queue = list(items)
    running = {}
    failed = []
    while queue or running:
        for g in list(running.keys()):
            name, proc, fp = running[g]
            ret = proc.poll()
            if ret is not None:
                fp.close()
                print(f"[FINISH] GPU {g} | {name} | exit_code={ret}", flush=True)
                if ret != 0:
                    failed.append((name, ret))
                del running[g]

        for g in gpus:
            while g not in running and queue:
                it = queue.pop(0)
                name = it["name"]
                res_csv = out_root / name / "results.csv"
                best_pt = out_root / name / "weights" / "best.pt"
                if best_pt.exists() and res_csv.exists():
                    lines = [ln for ln in res_csv.read_text(encoding="utf-8").splitlines() if ln.strip()]
                    if len(lines) - 1 >= args.epochs:
                        print(f"[SKIP] {name} already completed ({len(lines) - 1} epochs).", flush=True)
                        continue
                log_path = out_root / f"{name}.train.log"
                fp = open(log_path, "a", encoding="utf-8")
                cmd = [
                    sys.executable, "-u", str(SUITE_DIR / "train_single_exp.py"),
                    "--name", name,
                    "--model-yaml", str((REPO_ROOT / it["yaml"]).resolve()),
                    "--data-yaml", str(data_yaml),
                    "--project", str(out_root),
                    "--device", str(g),
                    "--epochs", str(args.epochs),
                    "--batch", str(args.batch),
                    "--workers", str(args.workers),
                    "--seed", str(args.seed),
                ]
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(g)
                print(f"[START] GPU {g} | {name} -> {log_path}", flush=True)
                running[g] = (name, subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=fp, stderr=subprocess.STDOUT), fp)
        if running:
            time.sleep(10)

    if failed:
        raise SystemExit(f"[ERROR] Failed: {failed}")
    print("[ALL DONE] Training completed successfully.", flush=True)


if __name__ == "__main__":
    main()
