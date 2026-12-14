"""Experiment registry for UAV_Frontier_R18_Suite.

Default queue order puts 00_Baseline_R18 + F7_AeroVSetNet (flagship unified model) + F1..F4 in the
first 6 slots so a 6-GPU wave (e.g. GPUs 2,3,4,5,6,7) immediately launches the flagship and primary
mechanisms, while F5 and F6 auto-queue onto the first 2 freed GPUs.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from UAV_Scratch_8_Suite.specs import pyramid_spec, write_configs

SUITE = Path(__file__).resolve().parent
ROOT = SUITE.parent
PROJECT = ROOT / "Final_UAV_Frontier_R18"
NATIVE_R18_YAML = ROOT / "UAV_10Backbones_Suite/configs/00_Baseline_R18.yaml"

R18 = "00_Baseline_R18"

EXPERIMENTS = {
    "00_Baseline_R18": "R18",
    "07_F7_AeroVSetNet": "F7",
    "01_F1_StarVCycle_R18": "F1",
    "02_F2_IsoSET_SpectralR18": "F2",
    "03_F3_DenseDEConv_R18": "F3",
    "04_F4_DRFD_RemCED_R18": "F4",
    "05_F5_FDConv_FreqBand_R18": "F5",
    "06_F6_SCSA_LWGA_R18": "F6",
}

WAVE6 = [
    "00_Baseline_R18",
    "07_F7_AeroVSetNet",
    "01_F1_StarVCycle_R18",
    "02_F2_IsoSET_SpectralR18",
    "03_F3_DenseDEConv_R18",
    "04_F4_DRFD_RemCED_R18",
]

MAX_PARAMS = 19_873_044
MAX_GFLOPS = 58.01293
MAX_LAT_RATIO = 1.08


def canonical(value: str) -> str:
    key = value.strip()
    if key.upper() in ("R18", "00", "00_BASELINE_R18"):
        return R18
    for name, variant in EXPERIMENTS.items():
        prefix = name.split("_")[0]
        if key == name or key.upper() in (name.upper(), variant, prefix):
            return name
    raise ValueError(f"Expected 00_Baseline_R18, F1..F7, 01..07 or full name; got {value!r}")


def select(value: str) -> list[str]:
    low = value.strip().lower()
    if low == "all":
        items = list(EXPERIMENTS)
    elif low == "wave6":
        items = list(WAVE6)
    elif low == "candidates":
        items = [k for k in EXPERIMENTS if k != R18]
    else:
        items = [canonical(k) for k in value.split(",")]
    if len(set(items)) != len(items):
        raise ValueError("Duplicate experiment in selection")
    return items


def spec(name: str) -> dict:
    return pyramid_spec(EXPERIMENTS[name], "FrontierR18Pyramid")


def model_file(name: str) -> Path:
    path = SUITE / "configs" / (name + ".yaml")
    if not path.exists():
        write_configs(SUITE / "configs", EXPERIMENTS, spec)
    if yaml.safe_load(path.read_text(encoding="utf-8")) != spec(name):
        raise RuntimeError(f"Mismatch against locked R18 model graph in {path}")
    return path


if __name__ == "__main__":
    write_configs(SUITE / "configs", EXPERIMENTS, spec)
