"""Write or check the SSPC YAMLs against native R18 and the experiment registry."""

import argparse
import copy
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from SSPC_Suite.specs import BASE, EXPERIMENTS, GENERATED, settings  # noqa: E402


def build(base_raw):
    base = yaml.safe_load(base_raw)
    if "sspc" in base:
        raise ValueError("Base R18 already contains an sspc block")
    out = {}
    for name, spec in EXPERIMENTS.items():
        block = spec["sspc"]
        if block is None:
            out[name] = (base_raw, base)
            continue
        cfg = copy.deepcopy(base)
        cfg["sspc"] = settings(block)  # fully expanded, so args/model records show every value
        out[name] = (yaml.safe_dump(cfg, sort_keys=False).encode(), cfg)
    return out


def materialize(check=False):
    raw = BASE.read_bytes()
    configs = build(raw)
    if not check:
        GENERATED.mkdir(parents=True, exist_ok=True)
    for name, (data, cfg) in configs.items():
        path = GENERATED / f"{name}.yaml"
        if check:
            saved = path.read_bytes()
            native = EXPERIMENTS[name]["sspc"] is None
            if yaml.safe_load(saved) != cfg or (
                native and saved.replace(b"\r\n", b"\n") != raw.replace(b"\r\n", b"\n")
            ):
                raise ValueError(f"{path} disagrees with the R18 base or specs. Inspect before regenerating.")
        else:
            path.write_bytes(data)
    return {k: v[1] for k, v in configs.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    materialize(a.check)
    print("Checked" if a.check else "Generated", f"{len(EXPERIMENTS)} SSPC YAMLs in {GENERATED}")


if __name__ == "__main__":
    main()
