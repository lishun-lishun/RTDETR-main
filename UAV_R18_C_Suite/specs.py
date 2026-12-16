"""C-series experiment registry. Regenerate YAML with python -m UAV_R18_C_Suite.specs."""
from pathlib import Path

import yaml

from UAV_Scratch_8_Suite.specs import R18, pyramid_spec, write_configs

SUITE = Path(__file__).resolve().parent
ROOT = SUITE.parent
PROJECT = ROOT / "Final_UAV_R18_C"
MAX_RATIO = 1.05
EXPERIMENTS = {
    R18: None,
    "C1_SignedCarry": "C1",
    "C2_LateStride": "C2",
    "C3_ContextLattice": "C3",
}


def canonical(value):
    key = value.strip().lower()
    if key in ("r18", "00"):
        return R18
    for name, variant in EXPERIMENTS.items():
        if key == name.lower() or (variant and key == variant.lower()):
            return name
    raise ValueError(f"Expected R18, C1, C2 or C3, got {value!r}")


def select(value):
    if value == "all":
        return list(EXPERIMENTS)
    if value == "candidates":
        return [n for n in EXPERIMENTS if n != R18]
    names = [canonical(v) for v in value.split(",")]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate experiment")
    return names


def spec(name):
    return pyramid_spec(EXPERIMENTS[name], "R18CPyramid")


def model_file(name):
    path = SUITE / "configs" / (name + ".yaml")
    if yaml.safe_load(path.read_text(encoding="utf-8")) != spec(name):
        raise RuntimeError(f"Unexpected model graph in {path}")
    return path


def valid_budget(name, params, gf, reference):
    if name == R18:
        return params == 19873044 and 57 < gf < 59
    return (abs(params / reference["fused_params"] - 1) <= 0.05
            and abs(gf / reference["gflops"] - 1) <= 0.05)


if __name__ == "__main__":
    write_configs(SUITE / "configs", EXPERIMENTS, spec)
