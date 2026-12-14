"""R18 topology registry. Run as python -m UAV_R18_T_Suite.specs to regenerate YAML."""
from pathlib import Path

import yaml

from UAV_Scratch_8_Suite.specs import R18, pyramid_spec, write_configs

SUITE = Path(__file__).resolve().parent
ROOT = SUITE.parent
PROJECT = ROOT / "Final_UAV_R18_T"
CANDIDATES = {
    "T1_ContextReturn": "T1",
    "T2_DeepFirst": "T2",
    "T3_SubpixelReadout": "T3",
    "T4_SynchronousExchange": "T4",
    "T5_DepthTree": "T5",
    "T6_PrePoolBypass": "T6",
    "T7_IndependentScales": "T7",
    "T8_MeanDetail": "T8",
}
CONTROLS = {
    "T4_None": "T4_none",
    "T4_UpOnly": "T4_up",
    "T4_DownOnly": "T4_down",
}
EXPERIMENTS = {**CANDIDATES, R18: None, **CONTROLS}
MAX_RATIO = 1.05

# Single-class fused detector, 640 square. THOP may omit functional operations.
BUDGET = {
    None: (19873044, 58.012928),
    "T1": (20258516, 59.9527936),
    "T2": (20037268, 58.2226432),
    "T3": (21282836, 59.6906496),
    "T4": (20422420, 59.061504),
    "T4_none": (20094356, 58.012928),
    "T4_up": (20127252, 58.1177856),
    "T4_down": (20389524, 58.9566464),
    "T5": (19708436, 57.8032128),
    "T6": (20299284, 57.8032128),
    "T7": (19783060, 59.3760768),
    "T8": (19873044, 58.012928),
}


def canonical(value):
    key = value.strip().lower()
    if key in ("r18", "00"):
        return R18
    for name, variant in EXPERIMENTS.items():
        if key == name.lower() or (variant and key == variant.lower()):
            return name
    raise ValueError(f"Expected R18, T1..T8, T4_none, T4_up or T4_down, got {value!r}")


def select(value):
    groups = {
        "all": [*CANDIDATES, R18],
        "candidates": list(CANDIDATES),
        "controls": list(CONTROLS),
        "exchange": [*CONTROLS, canonical("T4")],
        "full": list(EXPERIMENTS),
    }
    if value in groups:
        return groups[value]
    names = [canonical(k) for k in value.split(",")]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate experiment")
    return names


def spec(name):
    return pyramid_spec(EXPERIMENTS[name], "R18TPyramid")


def model_file(name):
    path = SUITE / "configs" / (name + ".yaml")
    if yaml.safe_load(path.read_text(encoding="utf-8")) != spec(name):
        raise RuntimeError(f"Unexpected model graph in {path}")
    return path


def valid_budget(name, params, gf, reference):
    expected, g = BUDGET[EXPERIMENTS[name]]
    if params != expected:
        return False
    if reference and reference["counter"].startswith("thop"):
        # Compare to the same backend, allowing THOP's pooling/upsampling estimates.
        return abs((gf - reference["gflops"]) - (g - BUDGET[None][1])) < 0.05
    return gf > 0 if name == R18 and reference is None else abs(gf - g) < 1e-5


if __name__ == "__main__":
    write_configs(SUITE / "configs", EXPERIMENTS, spec)
