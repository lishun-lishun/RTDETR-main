"""Three binary interventions, one native baseline and four optional controls."""
from pathlib import Path

import yaml

from UAV_Scratch_8_Suite.specs import R18, pyramid_spec, write_configs

SUITE = Path(__file__).resolve().parent
PROJECT = SUITE.parent / "Final_UAV_R18_Lift"
PRIMARY = {
    R18: None,
    "01_A_PairedDown": "A",
    "02_B_ScaleLift": "B",
    "03_C_ContextRotation": "C",
    "04_AB_PairedLift": "AB",
    "05_AC_PairedRotation": "AC",
    "06_BC_LiftRotation": "BC",
    "07_ABC_PairedLiftRotation": "ABC",
}
CONTROLS = {
    "08_RouteOnly": "route",
    "09_UntiedLift": "untied",
    "10_GainOnly": "gain",
    "11_FreeDown": "free",
}
EXPERIMENTS = {**PRIMARY, **CONTROLS}


def canonical(value):
    key = value.strip().upper()
    for name, variant in EXPERIMENTS.items():
        if key in (name.upper(), name[:2], (variant or "R18").upper()):
            return name
    raise ValueError(f"Expected 00..11, R18, A/B/C combinations or a control, got {value!r}")


def select(value):
    groups = {"all": PRIMARY, "controls": CONTROLS, "full": EXPERIMENTS}
    if value in groups:
        return list(groups[value])
    names = [canonical(x) for x in value.split(",")]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate experiment")
    return names


def spec(name):
    return pyramid_spec(EXPERIMENTS[name], "R18LiftPyramid")


def model_file(name):
    path = SUITE / "configs" / (name + ".yaml")
    if yaml.safe_load(path.read_text(encoding="utf-8")) != spec(name):
        raise RuntimeError(f"Unexpected model graph in {path}")
    return path


def valid_budget(name, params, gf, reference):
    return 19_000_000 <= params <= 20_500_000 and 0 < gf <= 62


if __name__ == "__main__":
    write_configs(SUITE / "configs", EXPERIMENTS, spec)
