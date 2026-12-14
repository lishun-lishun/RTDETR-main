"""Strict 2x2x2 factorial registry (8 experiments = 8 GPUs in a single wave).

F000_Baseline_R18 (V000) is bit-for-bit identical in graph, initial weights, parameter count
(19,873,044) and GFLOPs (58.0129G) to native RT-DETR-R18 (00_Baseline_R18.yaml).
"""
from pathlib import Path

import yaml

from UAV_Scratch_8_Suite.specs import pyramid_spec, write_configs

SUITE = Path(__file__).resolve().parent
ROOT = SUITE.parent
PROJECT = ROOT / "Final_UAV_R18_DualStream"
NATIVE_R18_YAML = ROOT / "UAV_10Backbones_Suite/configs/00_Baseline_R18.yaml"

R18 = "F000_Baseline_R18"

EXPERIMENTS = {
    "F000_Baseline_R18": "V000",
    "F100_Phase": "VP00",
    "F010_Dual": "V0D0",
    "F110_Phase_Dual": "VPD0",
    "F001_Aux": "V00A",
    "F101_Phase_Aux": "VP0A",
    "F011_Dual_Aux": "V0DA",
    "F111_Phase_Dual_Aux": "VPDA",
}

FACTORS = {
    name: (variant[1] == "P", variant[2] == "D", variant[3] == "A")
    for name, variant in EXPERIMENTS.items()
}


def canonical(value: str) -> str:
    key = value.strip()
    if key.upper() in ("R18", "00", "00_BASELINE_R18", "000", "F000"):
        return R18
    for name, variant in EXPERIMENTS.items():
        short = variant[1:]  # e.g. P00, 0D0, PDA
        prefix = name.split("_")[0].upper()  # F000..F111
        if key == name or key.upper() in (variant, short, prefix):
            return name
    raise ValueError(f"Expected F000..F111, V000..VPDA, R18 or full experiment name; got {value!r}")


def select(value: str):
    if value in ("all", "factorial"):
        items = list(EXPERIMENTS)
    else:
        items = [canonical(k) for k in value.split(",")]
    if len(set(items)) != len(items):
        raise ValueError("Duplicate experiment")
    return items


def spec(name: str):
    return pyramid_spec(EXPERIMENTS[name], "R18DSPyramid")


def model_file(name: str) -> Path:
    path = SUITE / "configs" / (name + ".yaml")
    if not path.exists():
        write_configs(SUITE / "configs", EXPERIMENTS, spec)
    if yaml.safe_load(path.read_text(encoding="utf-8")) != spec(name):
        raise RuntimeError(f"Mismatch against locked R18 model graph in {path}")
    return path


def uses_aux(name: str) -> bool:
    return FACTORS[name][2]


if __name__ == "__main__":
    write_configs(SUITE / "configs", EXPERIMENTS, spec)
