"""Only the backbone and resulting absolute graph indices may vary."""
from pathlib import Path

import yaml

SUITE = Path(__file__).resolve().parent
ROOT = SUITE.parent
PROJECT = ROOT / "Final_UAV_Scratch_8"
R18_YAML = ROOT / "UAV_10Backbones_Suite/configs/00_Baseline_R18.yaml"
R18 = "00_Baseline_R18"
EXPERIMENTS = {
    R18: None,
    "01_CompactResNet_Scratch": "compact",
    "02_Z1_DetailBridgeNet": "bridge",
    "03_Z2_IsoFoldNet": "iso",
    "04_Z3_NullSpaceNet": "null",
    "05_Z4_ScaleShareNet": "share",
    "06_Z5_DualDepthNet": "dual",
    "07_Z1_UnconstrainedBridge": "plain",
}


def canonical(value):
    for name in EXPERIMENTS:
        if value.strip() in (name, name[:2]):
            return name
    raise ValueError(f"Expected 00..07 or a full experiment name, got {value!r}")


def select(value):
    items = list(EXPERIMENTS) if value == "all" else [canonical(k) for k in value.split(",")]
    if len(set(items)) != len(items):
        raise ValueError("Duplicate experiment")
    return items


def spec(name):
    cfg = yaml.safe_load(R18_YAML.read_text(encoding="utf-8"))
    cfg["nc"] = 1
    variant = EXPERIMENTS[name]
    if variant is not None:
        assert len(cfg["backbone"]) == 8
        cfg["backbone"] = [[-1, 1, "ScratchPyramid", [variant]]]
        cfg["backbone"].extend([0, 1, "FeatureSelect", [i]] for i in range(3))
        for layer in cfg["head"]:
            def remap(index):
                if 0 <= index < 5:
                    raise ValueError("Unexpected R18 skip into the stem")
                return index - 4 if index >= 0 else index
            src = layer[0]
            layer[0] = [remap(i) for i in src] if isinstance(src, list) else remap(src)
    return cfg


def model_file(name):
    path = SUITE / "configs" / (name + ".yaml")
    if yaml.safe_load(path.read_text(encoding="utf-8")) != spec(name):
        raise RuntimeError(f"Mismatch against locked R18 model graph in {path}")
    return path


if __name__ == "__main__":
    folder = SUITE / "configs"
    folder.mkdir(exist_ok=True)
    for name in EXPERIMENTS:
        cfg = spec(name)
        lines = [f"# {name} | Random initialization, native R18 neck and decoder",
                 "nc: 1", "scales:", "  l: [1.0, 1.0, 1024]"]
        for group in ("backbone", "head"):
            lines.append(group + ":")
            lines.extend("  - " + yaml.safe_dump(row, default_flow_style=True, width=200).strip()
                         for row in cfg[group])
        (folder / (name + ".yaml")).write_text("\n".join(lines) + "\n", encoding="utf-8")
