"""Registered experiments of ScaleLoop_Suite. Every run: native R18 recipe from scratch, native augmentation, 200 epochs."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
EPOCHS = 200
SNAPSHOT = 150
BACKBONE = dict(balance="backbone", gain=(0.0, 1.0))  # QG of BalanceConv_Suite
DECODER = dict(decoder="sizewise")
LOOP = dict(tail="recurrent")

ARMS = {
    "B_Baseline": None,  # native R18; runs of BalanceConv_Suite with the same seed are the same experiment
    "QG_Backbone": dict(**BACKBONE),  # likewise
    "D_Decoder": dict(**BACKBONE, **DECODER),
    "N_DetailNeck": dict(**BACKBONE, **DECODER, neck="detail"),
    "NS_SharedNeck": dict(**BACKBONE, **DECODER, neck="detail+shared"),
    "R_Loop": dict(**BACKBONE, **LOOP),
    "RD_LoopDecoder": dict(**BACKBONE, **LOOP, **DECODER),
    "F_Full": dict(**BACKBONE, **LOOP, **DECODER, neck="detail"),
    "FS_FullSharedNeck": dict(**BACKBONE, **LOOP, **DECODER, neck="detail+shared"),
    "FSW_NarrowTail": dict(**BACKBONE, tail="narrow", **DECODER, neck="detail+shared"),  # control of FS: the same widths, nothing shared in the tail
}
SEEDS = (8, 9, 10, 11, 12, 13)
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
