"""Registered 2x2 factorial experiments for RGC-R18 (Backbone) and ODP-CCFM (Neck) on RT-DETR-R18.

Baseline B is the native R18 with --aug onewarp (locked primary baseline) or --aug native (ablation control).
Every round trains its own control in the same batch. Formal training runs 200 epochs; `best_e150.pt` is the
registered primary checkpoint and `best.pt` verifies 200-epoch persistence.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
EPOCHS = 200
SNAPSHOT = 150

RGC = dict(rgc=True)
ODP = dict(odp=True)
ARMS = {
    "B_Baseline": None,
    "R_RGC": RGC,
    "O_ODP": ODP,
    "RO_RGC_ODP": dict(RGC, **ODP),
}

SEEDS_01 = (0, 1)
SEEDS_23 = (2, 3)
ALL_SEEDS = SEEDS_01 + SEEDS_23

FACTORIAL = "2x2"
FACTORIAL_S23 = "2x2_s23"
FACTORIAL_ARMS = ("B_Baseline", "R_RGC", "O_ODP", "RO_RGC_ODP")

EXPERIMENTS = {
    f"{arm}_s{seed}": dict(arm=arm, cfg=cfg, seed=seed)
    for arm, cfg in ARMS.items()
    for seed in ALL_SEEDS
}

# 4-GPU single-factor or full comparisons (seeds 0, 1)
ROUNDS = {
    "bb": (("B_Baseline", "R_RGC", "main"),),
    "neck": (("B_Baseline", "O_ODP", "main"),),
    "full": (("B_Baseline", "RO_RGC_ODP", "main"),),
}


def members(round_):
    """Ordered experiment names of a round (interleaved by arm, seeds paired)."""
    if round_ == FACTORIAL:
        return [f"{a}_s{s}" for a in FACTORIAL_ARMS for s in SEEDS_01]
    if round_ == FACTORIAL_S23:
        return [f"{a}_s{s}" for a in FACTORIAL_ARMS for s in SEEDS_23]
    if round_ not in ROUNDS:
        raise KeyError(f"Unknown round {round_!r}; choose from {[*ROUNDS, FACTORIAL, FACTORIAL_S23]}")
    arms = []
    for a, b, _ in ROUNDS[round_]:
        arms += [x for x in (a, b) if x not in arms]
    return [f"{a}_s{s}" for a in arms for s in SEEDS_01]


def resolve(token):
    token = token.strip()
    for name in EXPERIMENTS:
        arm, seed = name.rsplit("_s", 1)
        short = arm.split("_", 1)[0]
        if token in (name, f"{short}_s{seed}"):
            return name
    raise KeyError(f"Unknown experiment {token!r}; choose from {list(EXPERIMENTS)}")


def run_name(name, aug, smoke=False):
    if aug not in ("native", "onewarp"):
        raise ValueError(f"aug must be 'native' or 'onewarp', got {aug!r}")
    return f"{name}_{aug}_e{2 if smoke else EPOCHS}"
