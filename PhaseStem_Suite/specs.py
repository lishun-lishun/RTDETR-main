"""Registered experiments of PhaseStem_Suite. Every run: native R18 recipe from scratch, 200 epochs, `best_e150.pt` on val.

The control is B_Baseline of PhaseConv_Suite round_main with the same seed (runs/PhaseConv/round_main/B_Baseline_s8_native_e200):
the same entry point, recipe, seed and initial R18 weights (train_one records their SHA256), so it is not trained again here.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
EPOCHS = 200
SNAPSHOT = 150

ARMS = {
    "B_Baseline": None,  # only if the PhaseConv control is missing
    "S_DenseStem": dict(stem="blur"),  # dense first convolution, low-pass, stride 2
    "X_MaxStem": dict(stem="max"),  # dense first convolution, 3x3 max, stride 2
    "T_DenseS3": dict(down3=True),  # dense stride-2 convolution at the start of S3
    "ST_DenseStem_S3": dict(stem="blur", down3=True),
    "XT_MaxStem_S3": dict(stem="max", down3=True),
    "P_PSD": dict(stem="blur", pool="blur"),  # the whole PSD stem of PhaseFDR_Suite
    "A_PCDStem": dict(stem="adaptive"),  # PCD, peak-aware gate, at the first convolution
    "AA_PCDStem_S3": dict(stem="adaptive", down3="adaptive"),  # PCD at both stride-2 convolutions before P3
    "XX_MaxStem_S3": dict(stem="max", down3="max"),  # PCD peak mode at both
    "E_DualPhase_S21": dict(dual="s21"),  # two phases up to the first block of S2
    "E2_DualPhase_S2": dict(dual="s2"),  # two phases up to the end of S2
}
SEEDS = (8,)  # single seed, paired with B_Baseline_s8 of PhaseConv_Suite round_main
EXPERIMENTS = {f"{a}_s{s}": dict(arm=a, cfg=c, seed=s) for a, c in ARMS.items() for s in (8, 9, 10, 11)}
ROUNDS = {
    "main": ("X_MaxStem", "S_DenseStem", "T_DenseS3", "E2_DualPhase_S2"),  # one experiment per innovation, seed 8
}
CONTROL = "runs/PhaseConv/round_main/B_Baseline_s{seed}_native_e200"


def members(round_):
    return [f"{a}_s{s}" for s in SEEDS for a in ROUNDS[round_]]


def resolve(token):
    token = token.strip()
    for name in EXPERIMENTS:
        arm, seed = name.rsplit("_s", 1)
        if token in (name, f"{arm.split('_', 1)[0]}_s{seed}"):
            return name
    raise KeyError(f"Unknown experiment {token}; choose from {list(EXPERIMENTS)}")


def run_name(name, aug, smoke=False):
    return f"{name}_{aug}_e{2 if smoke else EPOCHS}"
