"""Collect the P0-P7 validation results of one project into a paired table (read-only).

Each run is scored at the epoch chosen by Ultralytics fitness (0.1 * mAP50 + 0.9 * mAP50:95), the same rule
that selects best.pt. 150-epoch runs are compared with P0, 200-epoch runs with P6.
  python SPARC_Suite/tools/summarize.py --project runs/SPARC --seed 0
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from SPARC_Suite.specs import EXPERIMENTS, PURPOSE  # noqa: E402

KEYS = dict(p="metrics/precision(B)", r="metrics/recall(B)", m50="metrics/mAP50(B)", m5095="metrics/mAP50-95(B)")


def best_row(path):
    with path.open(encoding="utf-8-sig") as f:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
    best = max(rows, key=lambda r: 0.1 * float(r[KEYS["m50"]]) + 0.9 * float(r[KEYS["m5095"]]))
    return dict(epochs=len(rows), best_epoch=int(best["epoch"]), **{k: float(best[v]) for k, v in KEYS.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    found = {}
    for name, (_, epochs) in EXPERIMENTS.items():
        run = a.project / f"{name}_seed{a.seed}_e{epochs}"
        if (run / "results.csv").is_file():
            audit = run / "recipe_check.json"
            done = audit.is_file() and json.loads(audit.read_text(encoding="utf-8")).get("completed", False)
            found[name] = dict(best_row(run / "results.csv"), completed=done, target=epochs)
    print("| Run | Purpose | Epochs done | Best epoch | mAP50 | mAP50:95 | Δ mAP50 | Δ mAP50:95 | Recall |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, r in found.items():
        ref = found.get("P6_R18_Baseline_e200" if r["target"] == 200 else "P0_R18_Baseline")
        d50 = f"{100 * (r['m50'] - ref['m50']):+.2f}" if ref and ref is not r else "—"
        d95 = f"{100 * (r['m5095'] - ref['m5095']):+.2f}" if ref and ref is not r else "—"
        state = f"{r['epochs']}/{r['target']}" + ("" if r["completed"] else " (running)")
        print(f"| {name} | {PURPOSE[name]} | {state} | {r['best_epoch']} | {r['m50']:.4f} | {r['m5095']:.4f} | "
              f"{d50} | {d95} | {r['r']:.4f} |")
    if not found:
        print(f"No runs found under {a.project} for seed {a.seed}")


if __name__ == "__main__":
    main()
