"""Strict R18 layout generator. Insert one post-P3 node; remap every reference."""

import argparse
import copy
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parents[1]
SPECS = {
    "E0_R18_Baseline": None,
    "E1_R18_Aux": ("tap", False, False),
    "E2_Fixed_HNP": ("fixed", False, False),
    "E3_Static_HNP": ("static", False, False),
    "E4_Dynamic_HNP": ("dynamic", False, False),
    "E5_Scale_HNP": ("dynamic", True, False),
    "E6_Utility_HNP": ("dynamic", False, True),
    "E7_SURE_HNP": ("dynamic", True, True),
    "E8_Marginal_Dynamic": ("marginal", False, False),
    "E9_Marginal_Scale": ("marginal", True, False),
    "E10_Marginal_Utility": ("marginal", False, True),
    "E11_Marginal_SURE": ("marginal", True, True),
    "E12_GateConfidence_Utility": ("marginal", False, True),
    "E13_GateConfidence_SURE": ("marginal", True, True),
}
SETTINGS = dict(
    probe_weight=0.1,
    scale_weight=0.1,
    utility_weight=0.1,
    warmup_epochs=10,
    ramp_epochs=10,
    temperature=0.3,
    min_gap=0.05,
    neg_per_gt=8,
    neg_cap=32,
    empty_neg=16,
    ignore_cells=1,
)


def generate(base):
    reference = yaml.safe_load((HERE / "configs/native_r18_reference.yaml").read_text(encoding="utf-8"))
    for key in ("nc", "backbone", "head", "scales"):
        if base.get(key) != reference[key]:
            raise ValueError(f"Host R18 {key} differs from audited reference; review before regenerating")
    if set(base) != set(reference):
        raise ValueError("Unexpected top-level keys in host baseline")
    result = {}
    for name, spec in SPECS.items():
        cfg = copy.deepcopy(base)
        if spec is None:
            result[name] = cfg
            continue
        mode, scale, utility = spec
        old = cfg["backbone"] + cfg["head"]
        new = []

        def mapped(f, i, newi, force_absolute=False):
            if i == 0 and f == -1:
                return -1
            j = i + f if f < 0 else f
            if not 0 <= j < i:
                raise ValueError((i, f))
            dest = j + (j >= 5)  # original P3 consumers receive post-P3 tap (6)
            return -1 if not force_absolute and f == -1 and dest == newi - 1 else dest

        for i, row in enumerate(old):
            f, n, m, args = row
            ni = len(new)
            f = [mapped(x, i, ni, True) for x in f] if isinstance(f, list) else mapped(f, i, ni)
            new.append([f, n, m, args])
            if i == 5:
                new.append(
                    [-1, 1, "SureTap", [128, 32]]
                    if mode == "tap"
                    else [-1, 1, "SureHNP", [128, 16, mode, scale, utility, 0.1, 32]]
                )
        cfg["backbone"] = new[:9]
        cfg["head"] = new[9:]
        cfg["sure_hnp"] = copy.deepcopy(SETTINGS)
        if name.startswith(("E12_", "E13_")):
            cfg["sure_hnp"]["mug_confidence"] = "per_gate"
        result[name] = cfg
    return result


BASE = HERE.parent / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
GENERATED = HERE / "configs/generated"


def materialize(base=BASE, out=GENERATED, check=False):
    raw = base.read_bytes()
    configs = generate(yaml.safe_load(raw))
    if not check:
        out.mkdir(parents=True, exist_ok=True)
    for name, cfg in configs.items():
        path = out / f"{name}.yaml"
        if check:
            saved = path.read_bytes()
            # Git for Windows may convert a newly checked-out copy but leave the old source LF-only.
            if yaml.safe_load(saved) != cfg or (
                name.startswith("E0_") and saved.replace(b"\r\n", b"\n") != raw.replace(b"\r\n", b"\n")
            ):
                raise ValueError(f"{path} disagrees with the R18 graph. Inspect before regenerating.")
        else:
            path.write_bytes(raw if name.startswith("E0_") else yaml.safe_dump(cfg, sort_keys=False).encode())
    return configs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--out", type=Path, default=GENERATED)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    materialize(args.base, args.out, args.check)
    print("Checked" if args.check else "Generated", f"{len(SPECS)} SURE YAMLs:", args.out)


if __name__ == "__main__":
    main()
