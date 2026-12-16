"""Collect S0-S7 validation results of one project into a paired table (read-only).

Each run is scored at the epoch chosen by Ultralytics fitness (0.1 * mAP50 + 0.9 * mAP50:95), within the
first 150 epochs (the protocol, = best_e150.pt) and within all 200 epochs (= best.pt). Seed-0 runs are
compared with S0, S6 with S7. The per-epoch validator logs only mAP50 and mAP50:95; use
tools/evaluate.py for AP75/AP90 and per-scale numbers of the selected checkpoints.
  python SubStride_Suite/tools/summarize.py --project runs/SubStride
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from SubStride_Suite.specs import BASELINES, EPOCHS, EXPERIMENTS, PAIR, PURPOSE, SNAPSHOT  # noqa: E402

KEYS = dict(p="metrics/precision(B)", r="metrics/recall(B)", m50="metrics/mAP50(B)", m5095="metrics/mAP50-95(B)")


def best(rows, upto):
    rows = [r for r in rows if int(r["epoch"]) <= upto]
    if not rows:
        return None
    b = max(rows, key=lambda r: 0.1 * float(r[KEYS["m50"]]) + 0.9 * float(r[KEYS["m5095"]]))
    return dict(epoch=int(b["epoch"]), **{k: float(b[v]) for k, v in KEYS.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0, help="Base seed used at launch")
    a = p.parse_args()
    found = {}
    for name, spec in EXPERIMENTS.items():
        run = a.project / f"{name}_seed{a.seed + int(spec.get('seed', 0))}_e{EPOCHS}"
        if not (run / "results.csv").is_file():
            continue
        with (run / "results.csv").open(encoding="utf-8-sig") as f:
            rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
        audit = run / "recipe_check.json"
        done = audit.is_file() and json.loads(audit.read_text(encoding="utf-8")).get("completed", False)
        found[name] = dict(done=len(rows), completed=done, e150=best(rows, SNAPSHOT), e200=best(rows, EPOCHS))
    for tag, upto in (("e150", SNAPSHOT), ("e200", EPOCHS)):
        print(f"\n### best within {upto} epochs\n")
        print("| Run | Purpose | Epochs done | Best epoch | mAP50 | mAP50:95 | Δ mAP50 | Δ mAP50:95 | Recall |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for name, r in found.items():
            b = r[tag]
            if b is None:
                continue
            ref = found.get(PAIR.get(name, BASELINES[0]), {}).get(tag)
            paired = ref is not None and name not in BASELINES
            d50 = f"{100 * (b['m50'] - ref['m50']):+.2f}" if paired else "—"
            d95 = f"{100 * (b['m5095'] - ref['m5095']):+.2f}" if paired else "—"
            state = f"{r['done']}/{EPOCHS}" + ("" if r["completed"] else " (running)")
            print(f"| {name} | {PURPOSE[name]} | {state} | {b['epoch']} | {b['m50']:.4f} | {b['m5095']:.4f} | "
                  f"{d50} | {d95} | {b['r']:.4f} |")
    if not found:
        print(f"No runs found under {a.project}")


if __name__ == "__main__":
    main()
