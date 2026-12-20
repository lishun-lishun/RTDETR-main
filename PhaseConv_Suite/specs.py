"""Registered experiments of PhaseConv_Suite. Every run: native R18 recipe from scratch, 200 epochs, `best_e150.pt` judged on val."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
EPOCHS = 200
SNAPSHOT = 150

SHARED, PHASE, PHASE_ALL = dict(front="shared"), dict(front="phase", merge="odd"), dict(front="phase_all", merge="odd")
ARMS = {
    "B_Baseline": None,
    "D_DualPhase": SHARED,  # two phases, one kernel, averaged after S3
    "M_DualPhase_OddMerge": dict(front="shared", merge="odd"),  # ablation: is the gain in the operator or in the merge?
    "C_PhaseConv": PHASE,  # PhaseConv in S3
    "CA_PhaseConvAll": PHASE_ALL,  # PhaseConv in every layer after the first one, slow
    "DT_DualPhase_TDN": dict(SHARED, tdn=True),
    "CT_PhaseConv_TDN": dict(PHASE, tdn=True),
    "DTFL_DualPhase_TDN_FDR_LQE": dict(SHARED, tdn=True, fdr=True, lqe=True),
    "CTFL_PhaseConv_TDN_FDR_LQE": dict(PHASE, tdn=True, fdr=True, lqe=True),
}
SEEDS = (8, 9)  # not used by any earlier round
EXPERIMENTS = {f"{a}_s{s}": dict(arm=a, cfg=c, seed=s) for a, c in ARMS.items() for s in (*SEEDS, 10, 11)}
# round -> arms (first one is the control) and the registered comparisons (control, candidate, rule)
# In short fine-tuning PhaseConv was no better than shared weights, so the complete structure (DT) uses shared weights and
# PhaseConv has to win its own comparison (C - D) before it replaces them.
ROUNDS = {
    "main": (("B_Baseline", "D_DualPhase", "DT_DualPhase_TDN", "C_PhaseConv"),
             (("B_Baseline", "D_DualPhase", "gain"), ("B_Baseline", "DT_DualPhase_TDN", "gain"),
              ("B_Baseline", "C_PhaseConv", "gain"), ("D_DualPhase", "C_PhaseConv", "operator"))),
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
