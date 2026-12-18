"""W0-W3: native R18 trained with the native augmentation or with the single-interpolation one.

The model, recipe and evaluation are identical in all four runs. As in DSF_Suite every run trains 200 epochs and
`best_e150.pt` keeps the best weights within the first 150, which is the checkpoint the rule uses.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
EPOCHS = 200
SNAPSHOT = 150

EXPERIMENTS = {
    "W0_R18_Baseline": dict(one_warp=False, seed=0),
    "W1_R18_Baseline_Seed1": dict(one_warp=False, seed=1),
    "W2_OneWarp": dict(one_warp=True, seed=0),
    "W3_OneWarp_Seed1": dict(one_warp=True, seed=1),
}
PAIRS = (("W0_R18_Baseline", "W2_OneWarp"), ("W1_R18_Baseline_Seed1", "W3_OneWarp_Seed1"))


def resolve(token):
    token = token.strip()
    for name in EXPERIMENTS:
        if token in (name, name.split("_", 1)[0]):
            return name
    raise KeyError(f"Unknown experiment {token}; choose from {list(EXPERIMENTS)}")


def run_name(name, smoke=False):
    return f"{name}_seed{EXPERIMENTS[name]['seed']}_e{2 if smoke else EPOCHS}"
