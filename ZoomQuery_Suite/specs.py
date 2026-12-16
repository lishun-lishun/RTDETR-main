"""Z0-Z7. Every run trains 200 epochs; with lrf=1.0 the learning rate is constant after warmup, so the first
150 epochs of a 200-epoch run are the 150-epoch protocol run. `best_e150.pt` keeps the best weights within
those 150 epochs, so each run answers both the 150-epoch comparison and the long-training check.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
GENERATED = ROOT / "ZoomQuery_Suite/configs/generated"
EPOCHS = 200
SNAPSHOT = 150

MAIN = dict(source="native", tau_px=12.0)
# name: zoom block (None = native R18), seed offset, imgsz
EXPERIMENTS = {
    "Z0_R18_Baseline": dict(zoom=None),
    "Z1_ZoomQuery": dict(zoom=MAIN),
    "Z2_Zoom640_Control": dict(zoom=dict(MAIN, source="input")),
    "Z3_ZoomQuery_Ungated": dict(zoom=dict(MAIN, tau_px=None)),
    "Z4_ZoomQuery_Tau16": dict(zoom=dict(MAIN, tau_px=16.0)),
    "Z5_R18_Imgsz960": dict(zoom=None, imgsz=960),
    "Z6_R18_Baseline_Seed1": dict(zoom=None, seed=1),
    "Z7_ZoomQuery_Seed1": dict(zoom=MAIN, seed=1),
}
PURPOSE = {
    "Z0_R18_Baseline": "same-batch native R18",
    "Z1_ZoomQuery": "main: original-resolution patches for queries below 12 px",
    "Z2_Zoom640_Control": "same module, patches from the 640 input (no extra pixels)",
    "Z3_ZoomQuery_Ungated": "same module for all queries (is the scale gate needed?)",
    "Z4_ZoomQuery_Tau16": "gate threshold sensitivity",
    "Z5_R18_Imgsz960": "more pixels for the whole image instead (accuracy vs cost)",
    "Z6_R18_Baseline_Seed1": "second seed of the baseline",
    "Z7_ZoomQuery_Seed1": "second seed of the main model",
}


def resolve(token):
    token = token.strip()
    for name in EXPERIMENTS:
        if token == name or token == name.split("_", 1)[0]:
            return name
    raise KeyError(f"Unknown experiment {token}; choose from {list(EXPERIMENTS)}")
