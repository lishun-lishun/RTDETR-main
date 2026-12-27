"""Registered experiments of ScaleLoop_Suite. Every run: native R18 recipe from scratch, native augmentation, 200 epochs."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
EPOCHS = 200
SNAPSHOT = 150
BACKBONE = dict(balance="backbone", gain=(0.0, 1.0))  # QG of BalanceConv_Suite
DECODER = dict(decoder="sizewise")
LOOP = dict(tail="recurrent")
NECK = dict(neck="detail+shared")

# The three parts: 1 = backbone (QG and the recurrent tail), 2 = neck, 3 = decoder. A<parts> puts them on the native R18, FS has all three.
ARMS = {
    "B_Baseline": None,  # native R18; runs of BalanceConv_Suite with the same seed are the same experiment
    "QG_Backbone": dict(**BACKBONE),  # likewise
    "A1_Backbone": dict(**BACKBONE, **LOOP),
    "A2_Neck": dict(**NECK),
    "A3_Decoder": dict(**DECODER),
    "A12_BackboneNeck": dict(**BACKBONE, **LOOP, **NECK),
    "A13_BackboneDecoder": dict(**BACKBONE, **LOOP, **DECODER),
    "A23_NeckDecoder": dict(**NECK, **DECODER),
    "FS_FullSharedNeck": dict(**BACKBONE, **LOOP, **DECODER, **NECK),
    "F_Full": dict(**BACKBONE, **LOOP, **DECODER, neck="detail"),  # FS whose pyramid levels keep their own kernels
    "D_Decoder": dict(**BACKBONE, **DECODER),  # from here on QG with its native widths
    "N_DetailNeck": dict(**BACKBONE, **DECODER, neck="detail"),
    "NS_SharedNeck": dict(**BACKBONE, **DECODER, **NECK),
    "FSW_NarrowTail": dict(**BACKBONE, tail="narrow", **DECODER, **NECK),  # control of FS: the same widths, nothing shared in the tail
    "FNG_FullNoGain": dict(balance="backbone", gain=None, **LOOP, **DECODER, **NECK),  # FS without the detail gain; its partner is G of BalanceConv_Suite
    "A1NG_BackboneNoGain": dict(balance="backbone", gain=None, **LOOP),  # A1 without the detail gain: innovation 1 alone when FNG is the full model
    "FNGD_FullDeeper": dict(balance="backbone", gain=None, depth=(3, 3, 3), **LOOP, **DECODER, **NECK),  # FNG with one more pass per stage through the same kernels; control FNG
    "A1NGD_BackboneDeeper": dict(balance="backbone", gain=None, depth=(3, 3, 3), **LOOP),  # the backbone of FNGD alone: innovation 1 when FNGD is the full model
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
