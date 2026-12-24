"""Paired val curves of the BalanceConv runs against native R18 of the same seed. Val only, standard library only.

  compare.py                              leads in blocks of ten epochs for every run found
  compare.py --judge QG_Balance_DetailGain [--epochs 41 50] [--out file.json]
        rule: mean lead of the two seeds >= +0.3 AP50:95 and every seed > 0.
        exit code 0 = judged, 3 = a run has not reached the end of the window yet
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (8, 9)
PROJECT = "runs/BalanceConv/round_main"
# native R18 of the same seed: this suite's own runs first, otherwise finished ones of the same server; repeats are averaged
CONTROL_PROJECTS = (PROJECT, "runs/PhaseConv/round_main", "runs/PhaseConv/restart_main", "runs/MirrorPhase/round_main", "runs/DetailFirst/round_main")
CONTROL = {s: tuple(f"{p}/B_Baseline_s{s}_native_e200" for p in CONTROL_PROJECTS) for s in SEEDS}


def curve(run):
    f = ROOT / run / "results.csv"
    if not f.is_file():
        return {}
    with f.open(encoding="utf-8-sig") as h:
        rows = [{k.strip(): v.strip() for k, v in r.items() if k} for r in csv.DictReader(h)]
    return {int(float(r["epoch"])): 100 * float(r["metrics/mAP50-95(B)"]) for r in rows}


def control(seed):
    runs = [curve(r) for r in CONTROL[seed]]
    return {e: sum(r[e] for r in runs if e in r) / sum(e in r for r in runs) for e in set().union(*runs)}


def lead(x, c, lo, hi):
    e = [e for e in range(lo, hi + 1) if e in x and e in c]
    return sum(x[i] - c[i] for i in e) / len(e) if e else None


def find():
    out = {}
    for d in sorted((ROOT / PROJECT).glob("*_s*_native_e200")):
        m = re.fullmatch(r"(.+)_s(\d+)_native_e200", d.name)
        if m and m[1] != "B_Baseline" and int(m[2]) in CONTROL and curve(d.relative_to(ROOT)):
            out.setdefault(m[1], {})[int(m[2])] = curve(d.relative_to(ROOT))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--judge")
    p.add_argument("--epochs", nargs=2, type=int, default=(41, 50))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    runs, base = find(), {s: control(s) for s in CONTROL}
    if a.judge:
        lo, hi = a.epochs
        got = runs.get(a.judge, {})
        if set(got) != set(CONTROL) or any(hi not in x for x in got.values()) or any(hi not in c for c in base.values()):
            print(f"[WAIT] {a.judge}: " + (" ".join(f"s{s} at {max(x)}" for s, x in got.items()) or "no run"))
            return 3
        v = {s: lead(x, base[s], lo, hi) for s, x in sorted(got.items())}
        mean = sum(v.values()) / len(v)
        good = mean >= 0.3 and min(v.values()) > 0
        print(f"{a.judge} epochs {lo}-{hi} " + " ".join(f"s{s} {x:+.2f}" for s, x in v.items()) + f" mean {mean:+.2f} -> {'GOOD' if good else 'NOT GOOD'}")
        if a.out:
            a.out.write_text(json.dumps(dict(arm=a.judge, epochs=[lo, hi], leads=v, mean=mean, good=good), indent=2), encoding="utf-8")
        return 0
    for s, c in base.items():
        used = [r for r in CONTROL[s] if curve(r)]
        print(f"control seed {s}: epoch {max(c) if c else 0}  {used or 'none found yet'}")
    for arm, r in runs.items():
        last = max(max(x) for x in r.values())
        blocks = [(e, min(e + 9, last)) for e in range(1, last + 1, 10)]
        print(f"{arm:32s} " + " ".join(f"{h:>6d}" for _, h in blocks))
        for s, x in sorted(r.items()):
            print(f"{'':28s}s{s}  " + " ".join("      " if (v := lead(x, base[s], *b)) is None else f"{v:+6.2f}" for b in blocks) + f"   at epoch {max(x)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
