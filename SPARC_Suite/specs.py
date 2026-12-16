"""P0-P7: one native R18 graph; experiments differ only in the training-time `sparc` block."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
GENERATED = HERE / "configs/generated"

PTQ = dict(quality="ptq", ptq_delta_px=2.0, imgsz=640)
CADN_HARD = dict(enabled=True, mode="hard")
CADN_RANDOM = dict(enabled=True, mode="random")

# name -> (sparc block or None for the untouched native model, epochs)
EXPERIMENTS = {
    "P0_R18_Baseline": (None, 150),
    "P1_PTQ": (dict(PTQ), 150),
    "P2_CADN": (dict(quality="iou", cadn=CADN_HARD), 150),
    "P3_PTQ_CADN": (dict(PTQ, cadn=CADN_HARD), 150),
    "P4_MAL_Control": (dict(quality="mal"), 150),
    "P5_CADN_Random": (dict(quality="iou", cadn=CADN_RANDOM), 150),
    "P6_R18_Baseline_e200": (None, 200),
    "P7_PTQ_CADN_e200": (dict(PTQ, cadn=CADN_HARD), 200),
}
PURPOSE = {
    "P0_R18_Baseline": "same-batch native R18",
    "P1_PTQ": "problem 1: size-biased confidence",
    "P2_CADN": "problem 2: no far-clutter negatives",
    "P3_PTQ_CADN": "main model",
    "P4_MAL_Control": "size-agnostic target reshaping control",
    "P5_CADN_Random": "random far positions instead of hard clutter",
    "P6_R18_Baseline_e200": "long-schedule native R18",
    "P7_PTQ_CADN_e200": "does the gain survive 200 epochs",
}


def resolve(exp):
    """Accept P3 or the full name."""
    hits = [k for k in EXPERIMENTS if exp in (k, k.split("_")[0])]
    if len(hits) != 1:
        raise ValueError(f"Unknown experiment {exp}; choose from {list(EXPERIMENTS)}")
    return hits[0]
