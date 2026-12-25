"""Paired val curves of the ScaleLoop runs against a control of the same seed. Val only, standard library only.

  compare.py [--control B|QG|<arm>]       leads in AP50:95 and AP50 in blocks of ten epochs for every seed found, their mean and
                                          standard deviation, and a summary of the last ten epochs that all seeds share.
                                          Control: QG (default), what the new structure adds; B, native R18; or another arm of this suite
  compare.py --judge FS_FullSharedNeck [--control QG] [--epochs 191 200] [--out file.json]
        rule: two or more seeds, mean lead >= +0.5 AP50:95 (+0.3 up to epoch 100), every seed > 0 and the mean AP50 not below the
        control. Every started seed counts. Exit code 0 = judged, 3 = a run has not reached the end of the window yet
"""

import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT = "runs/ScaleLoop/round_main"
# the same experiment in other suites of the same server (names, projects); repeats of a seed are averaged
CONTROLS = {"B_Baseline": ("B_Baseline", ("runs/BalanceConv/round_main", "runs/SizeWise/round_main", "runs/PhaseConv/round_main", "runs/PhaseConv/restart_main")),
            "QG_Backbone": ("QG_Balance_DetailGain", ("runs/BalanceConv/round_main",))}
METRICS = {"AP50:95": "metrics/mAP50-95(B)", "AP50": "metrics/mAP50(B)"}


def curve(run):
    """{epoch: {metric: percent}}; {} without results.csv. A line that is still being written is left out."""
    f = ROOT / run / "results.csv"
    if not f.is_file():
        return {}
    with f.open(encoding="utf-8-sig") as h:
        rows = [{k.strip(): v.strip() for k, v in r.items() if k and v} for r in csv.DictReader(h)]
    return {int(float(r["epoch"])): {m: 100 * float(r[k]) for m, k in METRICS.items()} for r in rows if all(k in r for k in ("epoch", *METRICS.values()))}


def control_runs(arm, seed):
    name, projects = CONTROLS.get(arm, (arm, ()))
    return [r for r in (f"{PROJECT}/{arm}_s{seed}_native_e200", *(f"{p}/{name}_s{seed}_native_e200" for p in projects)) if curve(r)]


def control(arm, seed):
    runs = [curve(r) for r in control_runs(arm, seed)]
    return {e: {m: statistics.mean(r[e][m] for r in runs if e in r) for m in METRICS} for e in set().union(*runs)}


def lead(x, c, metric, lo, hi):
    e = [e for e in range(lo, hi + 1) if e in x and e in c]
    return sum(x[i][metric] - c[i][metric] for i in e) / len(e) if e else None


def find(control_arm):
    out = {}
    for d in sorted((ROOT / PROJECT).glob("*_s*_native_e200")):
        m = re.fullmatch(r"(.+)_s(\d+)_native_e200", d.name)
        if m and m[1] not in ("B_Baseline", control_arm) and (x := curve(d.relative_to(ROOT))):
            out.setdefault(m[1], {})[int(m[2])] = x
    return out


def row(name, v, form="{:+6.2f}"):
    return f"{name:>32s}  " + " ".join("      " if i is None else form.format(i) for i in v)


def spread(v):
    return f"{statistics.mean(v):+.2f}" + (f" +- {statistics.stdev(v):.2f}" if len(v) > 1 else "") + f" ({sum(i > 0 for i in v)} of {len(v)} seeds above 0)"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--control", default="QG")
    p.add_argument("--judge")
    p.add_argument("--epochs", nargs=2, type=int, default=(41, 50))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    arm = {"B": "B_Baseline", "QG": "QG_Backbone"}.get(a.control, a.control)
    runs = find(arm)
    seeds = set().union(*runs.values())
    base = {s: control(arm, s) for s in sorted(seeds)}
    if a.judge:
        lo, hi = a.epochs
        got = dict(sorted(runs.get(a.judge, {}).items()))
        if len(got) < 2 or any(hi not in x or hi not in base[s] for s, x in got.items()):
            print(f"[WAIT] {a.judge}: " + (" ".join(f"s{s} at {max(x)}, control at {max(base[s], default=0)};" for s, x in got.items()) or "no run"))
            return 3
        v, v50 = ({s: lead(x, base[s], m, lo, hi) for s, x in got.items()} for m in METRICS)
        mean, mean50 = statistics.mean(v.values()), statistics.mean(v50.values())
        need = 0.3 if hi <= 100 else 0.5
        good = mean >= need and min(v.values()) > 0 and mean50 >= 0
        print(f"{a.judge} over {arm}, epochs {lo}-{hi} " + " ".join(f"s{s} {x:+.2f}" for s, x in v.items()) + f" mean {mean:+.2f}, AP50 "
              + " ".join(f"s{s} {x:+.2f}" for s, x in v50.items()) + f" mean {mean50:+.2f} -> {'GOOD' if good else 'NOT GOOD'}")
        if a.out:
            a.out.write_text(json.dumps(dict(arm=a.judge, control=arm, epochs=[lo, hi], leads=v, mean=mean, leads_ap50=v50, mean_ap50=mean50, good=good), indent=2), encoding="utf-8")
        return 0
    for s, c in base.items():
        print(f"control {arm} seed {s}: epoch {max(c, default=0)}  {control_runs(arm, s) or 'none found yet'}")
    for name, r in runs.items():
        r = dict(sorted(r.items()))
        last = max(max(x) for x in r.values())
        blocks = [(e, min(e + 9, last)) for e in range(1, last + 1, 10)]
        for m in METRICS:
            table = {s: [lead(x, base[s], m, *b) for b in blocks] for s, x in r.items()}
            print("\n" + f"{name} {m}".ljust(34) + " ".join(f"{h:>6d}" for _, h in blocks))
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
            print(f"{name} over {arm}, epochs {lo}-{hi}: " + ", ".join(f"{m} " + spread([lead(x, base[s], m, lo, hi) for s, x in pairs.items()]) for m in METRICS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
