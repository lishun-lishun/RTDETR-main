"""Generate the paired Neck variants for the selected backbone."""

import argparse
from copy import deepcopy
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PARENTS = {
    "exp31": "RTDETR_Exp31_32_Ablation/configs/03_imp1_exp31_hrnetstarfast.yaml",
    "exp32": "RTDETR_Exp31_32_Ablation/configs/04_imp1_exp32_hrnetrepstarfast.yaml",
    "r18": "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml",
}
VARIANTS = (
    "n51", "n51_96", "n51_control", "n52", "n52_control", "n53", "n53_control",
    "n54", "n55", "n56", "n57",
)


def variants_for(backbone):
    return tuple("n51_160" if v == "n51_96" else v for v in VARIANTS) if backbone == "r18" else VARIANTS


def with_remapped_inputs(rows, positions):
    result = []
    for source, *args in rows:
        def remap(index):
            return positions.get(index, index)

        result.append([list(map(remap, source)) if isinstance(source, list) else remap(source), *args])
    return result


def make(parent, variant):
    cfg = deepcopy(parent)
    head = cfg["head"]
    b = len(cfg["backbone"])
    if b not in (4, 8) or len(head) != 19 or head[-1][:3] != [[b + 11, b + 14, b + 17], 1, "RTDETRDecoder"]:
        raise ValueError("Expected the native RT-DETR P3/P4/P5 head")
    p3, p4, p5 = head[9][0], head[4][0], head[0][0] % b
    y4 = b + 7
    repeats = head[11][1]
    pair = {}
    if variant.startswith(("n51", "n53")):
        if variant.startswith("n51"):
            if b == 8:
                evidence = 160 if variant == "n51_160" else 128
            else:
                evidence = 96 if variant == "n51_96" else 64
            row = [[p3, y4], 1, "NativePreservingFusion", [256, evidence, 64, repeats, variant.endswith("_control")]]
        else:
            row = [[p3, y4], 1, "PredictiveResidualFusion", [256, 64, repeats, 0.05, not variant.endswith("_control")]]
        moved = {i: i - 3 for i in range(b + 11, b + len(head))}
        cfg["head"] = head[:8] + [row] + with_remapped_inputs(head[12:], moved)
        pair.update({i: i for i in range(b, b + 8)})
        pair.update({moved[i]: i for i in range(b + 12, b + len(head))})
    elif variant.startswith("n52"):
        split = b + 12
        moved = {i: i + 3 for i in range(split, b + len(head))}
        tail = with_remapped_inputs(head[12:], {**moved, b + 11: split + 1})
        tail[0][0] = split + 2
        cfg["head"] = head[:12] + [
            [-1, 1, "ConflictAwarePAN", [0.0 if variant.endswith("_control") else 1.0]],
            [split, 1, "NRFeature", [0]],
            [split, 1, "NRFeature", [1]],
        ] + tail
        pair.update({i: i for i in range(b, split)})
        pair.update({new: old for old, new in moved.items()})
    else:
        name, args = {
            "n54": ("NativeMessagePyramid", [256, 1]),
            "n55": ("LatentContextPyramid", [256, 64, 32, 4]),
            "n56": ("DetailSemanticPyramid", [256, 64, 96]),
            "n57": ("LiftingPyramid", [256, 64]),
        }[variant]
        cfg["head"] = [
            [[p3, p4, p5], 1, name, args],
            *[[b, 1, "NRFeature", [i]] for i in range(3)],
            [[b + 1, b + 2, b + 3], 1, "RTDETRDecoder", head[-1][3]],
        ]
        pair[b + 4] = b + len(head) - 1
    pair.update({i: i for i in range(b)})
    cfg["nr_pair"] = pair
    return cfg


def generate(root=HERE.parent, backbones=tuple(PARENTS)):
    for name in backbones:
        parent = yaml.safe_load((root / PARENTS[name]).read_text(encoding="utf-8"))
        for variant in variants_for(name):
            cfg = make(parent, variant)
            cfg.update(nr_parent=name, nr_variant=variant)
            path = HERE / "configs" / f"{name}_{variant}.yaml"
            path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=PARENTS)
    backbone = parser.parse_args().backbone
    generate(backbones=(backbone,) if backbone else tuple(PARENTS))
