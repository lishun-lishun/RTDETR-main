"""Paired main effects and difference-in-differences for a complete 2x2x2 evaluation."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_R18_Lift_Suite import specs


def subsets(text):
    for n in range(len(text) + 1):
        for item in itertools.combinations(text, n):
            yield "".join(item)


def contrasts(values):
    """Values use keys '', A, B, C, AB, AC, BC, ABC. Units are unchanged."""
    if set(values) != set(subsets("ABC")) or not all(map(math.isfinite, values.values())):
        raise ValueError("Need all eight finite values in the factorial design")
    for term in list(subsets("ABC"))[1:]:
        conditional = {}
        for background in subsets("".join(f for f in "ABC" if f not in term)):
            conditional[background or "R18"] = sum(
                (-1)**(len(term) - len(s)) * values["".join(sorted(s + background))]
                for s in subsets(term)
            )
        yield term, mean(conditional.values()), conditional


def metrics(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["smoke"] or data["split"] not in ("val", "test"):
        raise ValueError("Expected a real val/test run, not a smoke run")
    rows = {}
    for row in data["results"]:
        name = row["name"]
        if name in specs.PRIMARY:
            key = specs.PRIMARY[name] or ""
            if key in rows or row["epochs"] != 150:
                raise ValueError(f"Repeated or incomplete run: {name}")
            rows[key] = row
    for field in ("mAP50", "mAP75", "mAP50_95", "R", "P", "AP85", "AP90"):
        yield field, "pp", {k: 100 * r[field] for k, r in rows.items()}
    if data["split"] == "val":
        # Use summed counts to avoid equally weighting unequally populated bins.
        for upper in (8, 16):
            for iou in (50, 75):
                vals, totals = {}, set()
                for k, row in rows.items():
                    with (path.parent / row["name"] / "size_recall.csv").open(encoding="utf-8-sig") as file:
                        bins = [r for r in csv.DictReader(file) if int(r["short_side_min_inclusive"]) < upper]
                    total = sum(int(b["instances"]) for b in bins)
                    totals.add(total)
                    if total:
                        vals[k] = 100 * sum(int(b[f"hits{iou}"]) for b in bins) / total
                if len(totals) != 1:
                    raise ValueError("GT totals differ across the validation runs")
                if vals:
                    yield f"R{iou}_top10_short_lt{upper}", "pp", vals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, nargs="?",
                        default=specs.PROJECT / "DUT-Anti-UAV/_eval_summary/val/summary.json")
    args = parser.parse_args()
    rows = []
    for field, unit, values in metrics(args.summary):
        for term, avg, conditional in contrasts(values):
            rows.append((field, unit, term, avg, min(conditional.values()), max(conditional.values()),
                         json.dumps({k: round(v, 6) for k, v in conditional.items()})))
            if field == "mAP50_95":
                print(f"{term:>3} {avg:+.3f} {unit}    {rows[-1][-1]}")
    out = args.summary.with_name("effects.tsv")
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(("metric", "unit", "term", "mean_delta", "min_delta", "max_delta", "by_background"))
        writer.writerows(rows)
    print(f"[SAVED] {out}")


if __name__ == "__main__":
    main()
