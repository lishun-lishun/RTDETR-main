"""Registered experiments of BalanceConv_Suite. Every run: native R18 recipe from scratch, native augmentation, 200 epochs.

Only structures that led native R18 of the same seed on val are registered, with their control. QG passed the epoch-50 rule
(+3.31 / +4.03 AP50:95 at epochs 41-50); G was stopped at epochs 45 / 56 (+0.57 / +0.57 at the end).
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
EPOCHS = 200
SNAPSHOT = 150
GAIN = dict(gain=(0.0, 1.0))  # training-only detail gain of the first convolution

ARMS = {
    "B_Baseline": None,  # native R18
    "QG_Balance_DetailGain": dict(balance="backbone", **GAIN),  # the proposed operator
    "G_DetailGain": dict(**GAIN),  # ablation: detail gain without the balanced convolutions
}
SEEDS = (6, 7, 8, 9, 10, 11, 12, 13)
EXPERIMENTS = {f"{a}_s{s}": dict(arm=a, cfg=c, seed=s) for a, c in ARMS.items() for s in SEEDS}


def resolve(token):
    token = token.strip()
    for name in EXPERIMENTS:
        arm, seed = name.rsplit("_s", 1)
        if token in (name, f"{arm.split('_', 1)[0]}_s{seed}"):
            return name
    raise KeyError(f"Unknown experiment {token}; choose from {list(EXPERIMENTS)}")


def run_name(name, smoke=False):
    return f"{name}_native_e{2 if smoke else EPOCHS}"
