"""Re-read saved arguments and contiguous epochs, and write an auditable ten-run TSV."""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_Geometry_8Backbones_Suite.runtime import DATASETS, SMOKE_SAMPLES
from UAV_Geometry_8Backbones_Suite.specs import DEFAULT_PROJECT, select
from UAV_Geometry_8Backbones_Suite.train_single_exp import run_parent, verify_results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=DATASETS, default=DATASETS[0])
    p.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--only", default="all")
    args = p.parse_args()
    parent = run_parent(args.project, args.dataset, args.smoke)
    rows = []
    for name in select(args.only):
        run = parent / name
        verified = verify_results(run, args.smoke)
        audit = json.loads((run / "recipe_check.json").read_text(encoding="utf-8"))
        if (audit["args"] != verified or audit["experiment"] != name or audit["smoke"] != args.smoke
                or audit["tf32"] is not False):
            raise RuntimeError(f"Runtime report and saved configuration disagree for {name}")
        if args.smoke and any(audit[split + "_images"] != n for split, n in SMOKE_SAMPLES.items()):
            raise RuntimeError(f"Unexpected smoke data size for {name}")
        rows.append(dict(experiment=name, **verified, tf32=audit["tf32"],
                         train_images=audit["train_images"], val_images=audit["val_images"]))
        print(f"[PASS] {name} epochs={verified['epochs']} "
              + " ".join(f"{k}={verified[k]}" for k in (
                  "amp", "cos_lr", "lrf", "warmup_epochs", "deterministic", "seed", "momentum")))
    out = parent / ("recipe_audit.tsv" if args.only == "all" else "recipe_audit_subset.tsv")
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} verified. {out}")


if __name__ == "__main__":
    main()
