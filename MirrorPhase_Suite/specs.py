"""Registered experiments of MirrorPhase_Suite. Every run: native R18 recipe from scratch, 200 epochs, `best_e150.pt` judged on val."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
EPOCHS = 200
SNAPSHOT = 150

SHIFT, MIRROR = dict(front="shared"), dict(front="mirror")
NECK = dict(tdn=True, bottom_up=True)
ARMS = {
    "B_Baseline": None,
    "M_Mirror": MIRROR,  # new backbone, native neck
    "DN_DualPhase_BottomUp": dict(SHIFT, **NECK),  # backbone of PhaseConv_Suite, new neck
    "MN_Mirror_BottomUp": dict(MIRROR, **NECK),  # both, the complete structure
    # spare arms, not in a registered round
    "D_DualPhase": SHIFT,
    "DT_DualPhase_TDN": dict(SHIFT, tdn=True),
    "MT_Mirror_TDN": dict(MIRROR, tdn=True),
    "DG_DualPhase_Global16": dict(SHIFT, tdn=True, global16=True),
    "MG_Mirror_Global16": dict(MIRROR, tdn=True, global16=True),
}
SEEDS = (8, 9)  # the seeds of PhaseConv_Suite, so both tables can be read side by side; every batch has its own baseline
EXPERIMENTS = {f"{a}_s{s}": dict(arm=a, cfg=c, seed=s) for a, c in ARMS.items() for s in (*SEEDS, 10, 11)}
# round -> arms (first one is the control) and the registered comparisons (control, candidate, rule)
ROUNDS = {
    "main": (("B_Baseline", "M_Mirror", "DN_DualPhase_BottomUp", "MN_Mirror_BottomUp"),
             (("B_Baseline", "M_Mirror", "gain"), ("B_Baseline", "DN_DualPhase_BottomUp", "gain"),
              ("B_Baseline", "MN_Mirror_BottomUp", "gain"),
              ("M_Mirror", "MN_Mirror_BottomUp", "better"),  # the neck, backbone fixed
              ("DN_DualPhase_BottomUp", "MN_Mirror_BottomUp", "better"))),  # the backbone, neck fixed
}


def members(round_):
    """One seed after the other: with four GPUs, train the first half, then the second half."""
    return [f"{a}_s{s}" for s in SEEDS for a in ROUNDS[round_][0]]


def resolve(token):
    token = token.strip()
    for name in EXPERIMENTS:
        arm, seed = name.rsplit("_s", 1)
        if token in (name, f"{arm.split('_', 1)[0]}_s{seed}"):
            return name
    raise KeyError(f"Unknown experiment {token}; choose from {list(EXPERIMENTS)}")


def run_name(name, aug, smoke=False):
    return f"{name}_{aug}_e{2 if smoke else EPOCHS}"
