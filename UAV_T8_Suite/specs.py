"""The default selection is exactly eight variants. Controls are opt-in."""
from pathlib import Path

import yaml

from UAV_Scratch_8_Suite.specs import R18, pyramid_spec, write_configs

SUITE = Path(__file__).resolve().parent
PROJECT = SUITE.parent / "Final_UAV_T8"
CANDIDATES = {
    "V1_AdaptiveSplit": "V1",
    "V2_DetailCarry": "V2",
    "V3_ContextDetail": "V3",
    "V4_EarlySplit": "V4",
    "V5_DualBand": "V5",
    "V6_MeanPreserve": "V6",
    "V7_RepDetail": "V7",
    "V8_ContextReturn": "V8",
}
CONTROLS = {R18: None, "T8_MeanDetail": "T8"}
EXPERIMENTS = {**CANDIDATES, **CONTROLS}


def canonical(value):
    key = value.strip().upper()
    if key in ("00", "R18"):
        return R18
    for name, variant in EXPERIMENTS.items():
        if key in (name.upper(), variant):
            return name
    raise ValueError(f"Expected V1..V8, R18 or T8, got {value!r}")


def select(value):
    groups = {"all": CANDIDATES, "controls": CONTROLS, "full": EXPERIMENTS}
    if value in groups:
        return list(groups[value])
    names = [canonical(x) for x in value.split(",")]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate experiment")
    return names


def spec(name):
    return pyramid_spec(EXPERIMENTS[name], "R18TPyramid" if name in CONTROLS else "T8Pyramid")


def model_file(name):
    path = SUITE / "configs" / (name + ".yaml")
    if yaml.safe_load(path.read_text(encoding="utf-8")) != spec(name):
        raise RuntimeError(f"Unexpected model graph in {path}")
    return path


def valid_budget(name, params, gf, reference):
    return 19_000_000 <= params <= 20_500_000 and 0 < gf <= 62


if __name__ == "__main__":
    write_configs(SUITE / "configs", EXPERIMENTS, spec)
