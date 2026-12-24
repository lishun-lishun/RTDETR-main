"""Paired val curves of the BalanceConv runs against native R18 of the same seed. Val only, standard library only.

  compare.py                              leads in AP50:95 and AP50 in blocks of ten epochs for every seed found, their mean and
                                          standard deviation, and a summary of the last ten epochs that all seeds share
  compare.py --judge QG_Balance_DetailGain [--epochs 41 50] [--out file.json]
        rule: two or more seeds, mean lead >= +0.3 AP50:95, every seed > 0 and the mean AP50 not below the control.
        Every started seed counts. Exit code 0 = judged, 3 = a run has not reached the end of the window yet
"""

import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT = "runs/BalanceConv/round_main"
# native R18 of the same seed: this suite's own runs first, otherwise finished ones of the same server; repeats are averaged
CONTROL_PROJECTS = (PROJECT, "runs/PhaseConv/round_main", "runs/PhaseConv/restart_main", "runs/MirrorPhase/round_main", "runs/DetailFirst/round_main")
METRICS = {"AP50:95": "metrics/mAP50-95(B)", "AP50": "metrics/mAP50(B)"}


def curve(run):
    """{epoch: {metric: percent}}; {} without results.csv. A line that is still being written is left out."""
    f = ROOT / run / "results.csv"
    if not f.is_file():
        return {}
    with f.open(encoding="utf-8-sig") as h:
        rows = [{k.strip(): v.strip() for k, v in r.items() if k and v} for r in csv.DictReader(h)]
    return {int(float(r["epoch"])): {m: 100 * float(r[k]) for m, k in METRICS.items()} for r in rows if all(k in r for k in ("epoch", *METRICS.values()))}


def control_runs(seed):
    return [r for p in CONTROL_PROJECTS if curve(r := f"{p}/B_Baseline_s{seed}_native_e200")]


def control(seed):
    runs = [curve(r) for r in control_runs(seed)]
    return {e: {m: statistics.mean(r[e][m] for r in runs if e in r) for m in METRICS} for e in set().union(*runs)}


def lead(x, c, metric, lo, hi):
    e = [e for e in range(lo, hi + 1) if e in x and e in c]
    return sum(x[i][metric] - c[i][metric] for i in e) / len(e) if e else None


def find():
    out = {}
    for d in sorted((ROOT / PROJECT).glob("*_s*_native_e200")):
        m = re.fullmatch(r"(.+)_s(\d+)_native_e200", d.name)
        if m and m[1] != "B_Baseline" and (x := curve(d.relative_to(ROOT))):
            out.setdefault(m[1], {})[int(m[2])] = x
    return out


def row(name, v, form="{:+6.2f}"):
    return f"{name:>32s}  " + " ".join("      " if i is None else form.format(i) for i in v)


def spread(v):
    return f"{statistics.mean(v):+.2f}" + (f" +- {statistics.stdev(v):.2f}" if len(v) > 1 else "") + f" ({sum(i > 0 for i in v)} of {len(v)} seeds above 0)"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--judge")
    p.add_argument("--epochs", nargs=2, type=int, default=(41, 50))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    runs = find()
    names = [d.name for q in CONTROL_PROJECTS for d in (ROOT / q).glob("B_Baseline_s*_native_e200")]
    seeds = {int(m[1]) for n in names if (m := re.fullmatch(r"B_Baseline_s(\d+)_native_e200", n))}.union(*runs.values())
    base = {s: control(s) for s in sorted(seeds)}
    if a.judge:
        lo, hi = a.epochs
        got = dict(sorted(runs.get(a.judge, {}).items()))
        if len(got) < 2 or any(hi not in x or hi not in base[s] for s, x in got.items()):
            print(f"[WAIT] {a.judge}: " + (" ".join(f"s{s} at {max(x)}, control at {max(base[s], default=0)};" for s, x in got.items()) or "no run"))
            return 3
        v, v50 = ({s: lead(x, base[s], m, lo, hi) for s, x in got.items()} for m in METRICS)
        mean, mean50 = statistics.mean(v.values()), statistics.mean(v50.values())
        good = mean >= 0.3 and min(v.values()) > 0 and mean50 >= 0
        print(f"{a.judge} epochs {lo}-{hi} " + " ".join(f"s{s} {x:+.2f}" for s, x in v.items()) + f" mean {mean:+.2f}, AP50 "
              + " ".join(f"s{s} {x:+.2f}" for s, x in v50.items()) + f" mean {mean50:+.2f} -> {'GOOD' if good else 'NOT GOOD'}")
        if a.out:
            a.out.write_text(json.dumps(dict(arm=a.judge, epochs=[lo, hi], leads=v, mean=mean, leads_ap50=v50, mean_ap50=mean50, good=good), indent=2), encoding="utf-8")
        return 0
    for s, c in base.items():
        print(f"control seed {s}: epoch {max(c, default=0)}  {control_runs(s) or 'none found yet'}")
    for arm, r in runs.items():
        r = dict(sorted(r.items()))
        last = max(max(x) for x in r.values())
        blocks = [(e, min(e + 9, last)) for e in range(1, last + 1, 10)]
        for m in METRICS:
            table = {s: [lead(x, base[s], m, *b) for b in blocks] for s, x in r.items()}
            print("\n" + f"{arm} {m}".ljust(34) + " ".join(f"{h:>6d}" for _, h in blocks))
            for s, v in table.items():
                print(row(f"s{s}", v) + f"   at epoch {max(r[s])}")
            if len(table) > 1:
                cols = [[i for i in c if i is not None] for c in zip(*table.values())]
                print(row("mean", [statistics.mean(c) if c else None for c in cols]))
                print(row("std", [statistics.stdev(c) if len(c) > 1 else None for c in cols], "{:6.2f}"))
        pairs = {s: x for s, x in r.items() if base[s]}
        if pairs:
            hi = min(min(max(x), max(base[s])) for s, x in pairs.items())
            lo = max(1, hi - 9)
            print(f"{arm}, epochs {lo}-{hi}: " + ", ".join(f"{m} " + spread([lead(x, base[s], m, lo, hi) for s, x in pairs.items()]) for m in METRICS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
