"""Registered experiments of ContextRefine_Suite. Every run: native R18 recipe from scratch, 200 epochs, `best_e150.pt` on val.

The control is B_Baseline of PhaseConv_Suite round_main with the same seed (runs/PhaseConv/round_main/B_Baseline_s8_native_e200):
the same entry point, recipe, seed and initial R18 weights (train_one records their SHA256; STC / PAR are drawn from a
private stream, so the native weights and every later random draw are those of the control), so it is not trained again.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
EPOCHS = 200
SNAPSHOT = 150

ARMS = {
    "P_PAR": dict(m3=True),  # M3: pixel-anchored refinement of the top-100 decoder queries from the 640 input
    "SP_STC_PAR": dict(m2=True, m3=True),  # M2 + M3: scene-token context in the neck, then M3
    "S_STC": dict(m2=True),  # M2 alone (spare)
    "XP_PCDX_PAR": dict(m3=True, pcd="peak"),  # PCD peak mode at the first convolution (PhaseStem arm X) + M3
    "P2_PAR2": dict(m3=True, steps=2),  # M3 with a second, finer stage (spare, after its screen)
    "PD_PARDQ": dict(m3=True, detach_query=True),  # M3 reading the decoder embeddings without sending gradient back (>=64 px check)
}
SEEDS = (8,)  # single seed, paired with B_Baseline_s8 of PhaseConv_Suite round_main
EXPERIMENTS = {f"{a}_s{s}": dict(arm=a, cfg=c, seed=s) for a, c in ARMS.items() for s in (8, 9, 10, 11)}
ROUNDS = {
    "main": ("P_PAR", "SP_STC_PAR"),  # the two arms with the most evidence, seed 8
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
