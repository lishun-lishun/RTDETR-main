"""S0-S7. Every run trains 200 epochs; with lrf=1.0 the learning rate is constant after warmup, so the first
150 epochs of a 200-epoch run are the 150-epoch protocol run. `best_e150.pt` keeps the best weights within
those 150 epochs, so each run answers both the 150-epoch comparison and the long-training check.

Design: the full model (S2) plus one leave-one-out run per mechanism (S3 -A, S4 -B, S5 -floor), the decoder
sampling fix alone (S1), and a second seed of the main comparison (S6 vs S7).
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
GENERATED = ROOT / "SubStride_Suite/configs/generated"
EPOCHS = 200
SNAPSHOT = 150

FULL = dict(fine="pixel", band=True, floor=True)
# name: ssg block (None = native R18), seed offset
EXPERIMENTS = {
    "S0_R18_Baseline": dict(ssg=None),
    "S1_Floor_Only": dict(ssg=dict(floor=True)),
    "S2_SSG_Full": dict(ssg=FULL),
    "S3_Full_minus_A": dict(ssg=dict(FULL, fine="s2")),
    "S4_Full_minus_B": dict(ssg=dict(FULL, band=False)),
    "S5_Full_minus_Floor": dict(ssg=dict(FULL, floor=False)),
    "S6_SSG_Full_Seed1": dict(ssg=FULL, seed=1),
    "S7_R18_Baseline_Seed1": dict(ssg=None, seed=1),
}
PURPOSE = {
    "S0_R18_Baseline": "same-batch native R18",
    "S1_Floor_Only": "C-floor alone: does preventing sub-stride sampling collapse help by itself?",
    "S2_SSG_Full": "main: A pixel tap + B Laplacian fine level + C stride-aware sampling",
    "S3_Full_minus_A": "fine level from R18's own S2 (after max-pool) instead of the pixel tap",
    "S4_Full_minus_B": "decoder reads the tap directly (no band-pass, no semantic gate)",
    "S5_Full_minus_Floor": "fine branch without the footprint floor",
    "S6_SSG_Full_Seed1": "second seed of the main model",
    "S7_R18_Baseline_Seed1": "second seed of the baseline",
}
PAIR = {"S6_SSG_Full_Seed1": "S7_R18_Baseline_Seed1"}  # every other run is compared with S0
BASELINES = ("S0_R18_Baseline", "S7_R18_Baseline_Seed1")


def resolve(token):
    token = token.strip()
    for name in EXPERIMENTS:
        if token == name or token == name.split("_", 1)[0]:
            return name
    raise KeyError(f"Unknown experiment {token}; choose from {list(EXPERIMENTS)}")
