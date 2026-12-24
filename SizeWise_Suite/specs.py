"""Registered experiments of SizeWise_Suite. Every run: native R18 recipe from scratch, native augmentation, 200 epochs."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
EPOCHS = 200
SNAPSHOT = 150
BACKBONE = dict(balance="backbone", gain=(0.0, 1.0))  # QG of BalanceConv_Suite
DECODER = dict(decoder="sizewise")

ARMS = {
    "B_Baseline": None,  # native R18
    "QG_Backbone": dict(**BACKBONE),
    "D_Decoder": dict(**DECODER),
    "QGD_BackboneDecoder": dict(**BACKBONE, **DECODER),
}
SEEDS = (8, 9)
EXPERIMENTS = {f"{a}_s{s}": dict(arm=a, cfg=c, seed=s) for a, c in ARMS.items() for s in (*SEEDS, 10, 11)}


def resolve(token):
    token = token.strip()
    for name in EXPERIMENTS:
        arm, seed = name.rsplit("_s", 1)
        if token in (name, f"{arm.split('_', 1)[0]}_s{seed}"):
            return name
    raise KeyError(f"Unknown experiment {token}; choose from {list(EXPERIMENTS)}")


def run_name(name, smoke=False):
    return f"{name}_native_e{2 if smoke else EPOCHS}"
