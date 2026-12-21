"""Registered rules, written before any from-scratch run (README, and section 8.3 of the design report)."""

import numpy as np

from PhaseFDR_Suite import stats

RULES = {
    "gain": 0.5,  # AP50:95 over native R18
    "phase": 0.3,  # AP50:95 over the same structure with one sampling phase: is the gain due to the phases?
}
LARGE = -0.3  # AP50:95 of targets >= 64 px


def judge(control, candidate, rule):
    """Result dicts of the same seeds in the same order. A pass needs the mean threshold, a gain in every seed and a mean gain under the COCO rule."""
    d = {m: stats.deltas(control, candidate, m) for m in ("ultra", "coco")}
    mean = {k: float(np.mean(v)) for k, v in d["ultra"].items()}
    big = float(np.mean([b["by_size"][">=64"] - a["by_size"][">=64"] for a, b in zip(control, candidate)]))
    ok = mean["ap"] >= RULES[rule] and min(d["ultra"]["ap"]) > 0 and np.mean(d["coco"]["ap"]) > 0
    out = dict(rule=rule, delta=d, mean=mean, large_mean=big, jitter_ratio=stats.jitter_ratio(control, candidate))
    out["verdict"] = "FAIL" if not ok else "PASS" if big >= LARGE else "PASS EXCEPT LARGE TARGETS"
    return out
