"""Registered experiments of PhaseSplit_Suite. Every run: native R18 recipe from scratch, 200 epochs, `best_e150.pt` judged on val."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
EPOCHS = 200
SNAPSHOT = 150

ARMS = {
    "B_Baseline": None,
    "PT_PSC_TDN": dict(psc=2, tdn=True),  # main scheme: multiply-adds of the front unchanged
    "XT_SamePhase_TDN": dict(psc=2, same_phase=True, tdn=True),  # control: same structure and weights, one sampling phase
    "QT_PSCQuarter_TDN": dict(psc=4, tdn=True),  # a quarter of the channels sees both phases: fewer activations, faster
    # spare arms, not in a registered round: ablations and the combination with the decoder, once the main scheme has passed
    "XQT_SamePhaseQuarter_TDN": dict(psc=4, same_phase=True, tdn=True),
    "P_PSC": dict(psc=2),
    "T_TDN": dict(tdn=True),
    "PTFL_PSC_TDN_FDR_LQE": dict(psc=2, tdn=True, fdr=True, lqe=True),
}
SEEDS = (8, 9)  # the seeds of PhaseConv_Suite and MirrorPhase_Suite, so the tables can be read side by side; every batch has its own baseline
EXPERIMENTS = {f"{a}_s{s}": dict(arm=a, cfg=c, seed=s) for a, c in ARMS.items() for s in (*SEEDS, 10, 11)}
# round -> arms (first one is the baseline) and the registered comparisons (control, candidate, rule)
ROUNDS = {
    "main": (("B_Baseline", "PT_PSC_TDN", "XT_SamePhase_TDN", "QT_PSCQuarter_TDN"),
             (("B_Baseline", "PT_PSC_TDN", "gain"), ("B_Baseline", "QT_PSCQuarter_TDN", "gain"),
              ("XT_SamePhase_TDN", "PT_PSC_TDN", "phase"))),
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
