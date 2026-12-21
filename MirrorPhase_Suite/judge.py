"""Registered rules, written before any from-scratch run (README)."""

from PhaseConv_Suite import judge as phase

RULES = {
    "gain": phase.RULES["gain"],  # thresholds of every earlier round of this project
    "better": dict(ap=0.2),  # a more complex variant over the simpler one, otherwise the simpler one is kept
}


def judge(control, candidate, rule):
    """Same decision as PhaseConv_Suite: mean thresholds, a gain in every seed, the COCO rule, and the note on large targets."""
    out = phase.judge(control, candidate, {"gain": "gain", "better": "operator"}[rule])
    assert phase.RULES[out["rule"]] == RULES[rule]
    return dict(out, rule=rule)
