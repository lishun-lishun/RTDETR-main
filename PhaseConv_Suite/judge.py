"""Registered rules, written before any from-scratch run (README)."""

import numpy as np

from PhaseFDR_Suite import stats

RULES = {
    "gain": dict(ap=0.5, ap75=0.8, ap50=-0.1),  # thresholds of every earlier round of this project
    "operator": dict(ap=0.2),  # PhaseConv over shared weights: below this the simpler front is kept
}
LARGE = -1.0  # AP50:95 of targets >= 64 px, reported as an exception, as for TDN


def judge(control, candidate, rule):
    """Result dicts of the same seeds in the same order. A pass needs the mean thresholds, a gain in every seed and the COCO rule."""
    d = {m: stats.deltas(control, candidate, m) for m in ("ultra", "coco")}
    mean = {k: float(np.mean(v)) for k, v in d["ultra"].items()}
    big = float(np.mean([b["by_size"][">=64"] - a["by_size"][">=64"] for a, b in zip(control, candidate)]))
    ok = all(mean[k] >= v for k, v in RULES[rule].items()) and min(d["ultra"]["ap"]) > 0 and np.mean(d["coco"]["ap"]) > 0
    out = dict(rule=rule, delta=d, mean=mean, large_mean=big, jitter_ratio=stats.jitter_ratio(control, candidate))
    out["verdict"] = "FAIL" if not ok else "PASS" if big >= LARGE else "PASS EXCEPT LARGE TARGETS"
    return out
