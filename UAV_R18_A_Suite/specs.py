"""The eight launch slots are A1 through A8. R18 is an optional training job and the timing reference."""
from pathlib import Path

import yaml

from UAV_Scratch_8_Suite.specs import R18, pyramid_spec, write_configs

SUITE = Path(__file__).resolve().parent
ROOT = SUITE.parent
PROJECT = ROOT / "Final_UAV_R18_A"
EXPERIMENTS = {
    R18: None,
    "A1_EarlyBranch": "A1",
    "A2_DetailRelay": "A2",
    "A3_SemanticRelay": "A3",
    "A4_BidirectionalExchange": "A4",
    "A5_PhaseSelective": "A5",
    "A6_CenterAligned": "A6",
    "A7_PolarityPreserving": "A7",
    "A8_DirectionalRep": "A8",
}


def canonical(value):
    key = value.strip()
    if key.upper() in ("R18", "00"):
        return R18
    for name, variant in EXPERIMENTS.items():
        if key == name or key.upper() == variant:
            return name
    raise ValueError(f"Expected A1..A8, R18 or a full experiment name, got {value!r}")


def select(value):
    items = [n for n in EXPERIMENTS if n != R18] if value == "all" else [canonical(k) for k in value.split(",")]
    if len(set(items)) != len(items):
        raise ValueError("Duplicate experiment")
    return items


def spec(name):
    return pyramid_spec(EXPERIMENTS[name], "R18APyramid")


def model_file(name):
    path = SUITE / "configs" / (name + ".yaml")
    if yaml.safe_load(path.read_text(encoding="utf-8")) != spec(name):
        raise RuntimeError(f"Mismatch against locked R18 model graph in {path}")
    return path


def valid_budget(name, params, gf, reference):
    # Compare against the R18 measured by the same profiler. Some THOP versions
    # count one operation per output of the 64 x 80 x 80 pool removed in A5.
    if params != 19_873_044:
        return False
    if name == R18:
        return True
    delta = reference["gflops"] - gf
    if EXPERIMENTS[name] == "A5" and reference["counter"].startswith("thop"):
        return min(abs(delta), abs(delta - 2 * 64 * 80 * 80 / 1e9)) <= 1e-5
    return abs(delta) <= 1e-5


if __name__ == "__main__":
    write_configs(SUITE / "configs", EXPERIMENTS, spec)
