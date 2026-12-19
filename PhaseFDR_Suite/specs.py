"""Registered experiments of docs/arch_exploration_v2.md, section 6 (amended 2026-12-18: round 1 uses the full PSD stem).

Baseline B is the native R18 with the training augmentation chosen by W0-W3 (--aug native | onewarp). Every round trains
its own control in the same batch. Each run trains 200 epochs; `best_e150.pt` is the registered checkpoint.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
EPOCHS = 200
SNAPSHOT = 150

PSD, FDR, LQE = dict(psd="full"), dict(fdr=True), dict(fdr=True, lqe=True)
ARMS = {
    "B_Baseline": None,
    "P_PSD": PSD,
    "PF_PSD_FDR": dict(PSD, **FDR),
    "PFL_PSD_FDR_LQE": dict(PSD, **LQE),
    "F_FDR": FDR,  # round 2 without PSD, used only if round 1 fails
    "FL_FDR_LQE": LQE,
    "P1_PSD_FirstConv": dict(psd="first"),  # latency ablation, only after the full version has passed
}
SEEDS = (0, 1)
FACTORIAL = "2x2"  # {no PSD, PSD} x {no FDR+LQE, FDR+LQE}, new seeds, one batch on eight GPUs
FACTORIAL_ARMS = ("B_Baseline", "P_PSD", "FL_FDR_LQE", "PFL_PSD_FDR_LQE")
FACTORIAL_SEEDS = (2, 3)
EXPERIMENTS = {f"{a}_s{s}": dict(arm=a, cfg=c, seed=s) for a, c in ARMS.items() for s in SEEDS + FACTORIAL_SEEDS}

# round -> (control, candidate, rule) comparisons, judged in this order
ROUNDS = {
    "1": (("B_Baseline", "P_PSD", "main"),),
    "2": (("P_PSD", "PF_PSD_FDR", "main"), ("PF_PSD_FDR", "PFL_PSD_FDR_LQE", "lqe")),
    "2b": (("B_Baseline", "F_FDR", "main"), ("F_FDR", "FL_FDR_LQE", "lqe")),
    "ablation": (("P_PSD", "P1_PSD_FirstConv", "report"),),
}


def members(round_):
    """Experiments of a round, seeds interleaved so that the first four GPUs hold the first comparison."""
    if round_ == FACTORIAL:
        return [f"{a}_s{s}" for a in FACTORIAL_ARMS for s in FACTORIAL_SEEDS]
    arms = []
    for a, b, _ in ROUNDS[round_]:
        arms += [x for x in (a, b) if x not in arms]
    return [f"{a}_s{s}" for a in arms for s in SEEDS]


def resolve(token):
    token = token.strip()
    for name in EXPERIMENTS:
        arm, seed = name.rsplit("_s", 1)
        if token in (name, f"{arm.split('_', 1)[0]}_s{seed}"):
            return name
    raise KeyError(f"Unknown experiment {token}; choose from {list(EXPERIMENTS)}")


def run_name(name, aug, smoke=False):
    return f"{name}_{aug}_e{2 if smoke else EPOCHS}"
