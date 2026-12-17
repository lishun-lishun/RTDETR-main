"""SSPC experiments A0-A7 and the paired A5 placement ablations A8-A10.

Every run trains 200 epochs; with lrf=1.0 the learning rate is constant after warmup, so the first 150 epochs
are the 150-epoch protocol run and `best_e150.pt` keeps the best weights within them (as in SubStride_Suite).
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
GENERATED = ROOT / "SSPC_Suite/configs/generated"
EPOCHS = 200
SNAPSHOT = 150

BACKBONE_SITES = (5, 6, 7)  # S3, S4, S5: SSConv after blocks[1]
NECK_SITES = (14, 19, 22, 25)  # RepC3: fpn P4, fpn P3 (X3), pan P4 (F4), pan P5 (F5)
CODE_SITES = (19, 22, 25)  # one per decoder level P3, P4, P5
DEFAULTS = dict(
    m1=None,  # None | "select" (SSConv) | "sum" (independent-kernel control)
    backbone=[5, 6, 7],  # backbone stages with M1 (layer ids of S3, S4, S5; [] = none)
    neck=True,  # M1 at the neck sites
    prior=True,  # learnable scale prior c_d (False: c_d = 0, strictly covariant selection)
    sigma0=0.5,  # anti-alias strength
    m3=None,  # None | "code" (measured anchors + memory write) | "fixed" (per-level learned anchor size only)
)


def settings(cfg):
    cfg = dict(DEFAULTS, **(cfg or {}))
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown SSPC keys {sorted(unknown)}")
    if cfg["m1"] not in (None, "select", "sum") or cfg["m3"] not in (None, "code", "fixed"):
        raise ValueError("m1 must be None/select/sum and m3 None/code/fixed")
    if cfg["backbone"] is True or cfg["backbone"] is False:
        cfg["backbone"] = list(BACKBONE_SITES) if cfg["backbone"] else []
    cfg["backbone"] = sorted(int(i) for i in cfg["backbone"])
    if not set(cfg["backbone"]) <= set(BACKBONE_SITES) or len(set(cfg["backbone"])) != len(cfg["backbone"]):
        raise ValueError(f"backbone must be a subset of {list(BACKBONE_SITES)}")
    if cfg["m1"] is not None and not (cfg["backbone"] or cfg["neck"]):
        raise ValueError("M1 needs at least one of backbone/neck")
    if cfg["m3"] is not None and not (cfg["m1"] == "select" and cfg["neck"]):
        raise ValueError("M3 reads the scale code of the neck SSConv: needs m1=select and neck=True")
    if cfg["m1"] is None and cfg["m3"] is None:
        raise ValueError("An SSPC block must enable a mechanism; use the native YAML otherwise")
    if cfg["sigma0"] <= 0:
        raise ValueError("sigma0 must be > 0")
    return cfg


M1 = dict(m1="select")
M13 = dict(m1="select", m3="code")
# name: sspc block (None = native R18), seed offset
EXPERIMENTS = {
    "A0_R18_Baseline": dict(sspc=None),
    "A1_R18_Baseline_Seed1": dict(sspc=None, seed=1),
    "A2_M1": dict(sspc=M1),
    "A3_M1_Seed1": dict(sspc=M1, seed=1),
    "A4_M1_Sum": dict(sspc=dict(m1="sum")),
    "A5_M1_M3": dict(sspc=M13),
    "A6_M1_M3_Seed1": dict(sspc=M13, seed=1),
    "A7_M1_M3_FixedCode": dict(sspc=dict(m1="select", m3="fixed")),
    "A8_M1_M3_S4S5": dict(sspc=dict(M13, backbone=[6, 7], neck=True)),
    "A9_M1_M3_S5": dict(sspc=dict(M13, backbone=[7], neck=True)),
    "A10_M1_M3_NeckOnly": dict(sspc=dict(M13, backbone=[], neck=True)),
}
PURPOSE = {
    "A0_R18_Baseline": "native R18, same batch",
    "A1_R18_Baseline_Seed1": "second seed of the baseline",
    "A2_M1": "problem 1: SSConv in S3-S5 and the 4 RepC3",
    "A3_M1_Seed1": "second seed of M1",
    "A4_M1_Sum": "rule R3: independent kernels summed, no selection, same FLOPs",
    "A5_M1_M3": "problem 3: SSConv + measured anchors and memory write from the scale code",
    "A6_M1_M3_Seed1": "second seed of M1+M3",
    "A7_M1_M3_FixedCode": "M1 + a learned per-level anchor size only (code replaced by a constant)",
    "A8_M1_M3_S4S5": "A5 without S3, retaining all four neck sites and M3",
    "A9_M1_M3_S5": "A5 with S5 only in the backbone, retaining all four neck sites and M3",
    "A10_M1_M3_NeckOnly": "A5 with M1 in the neck only, retaining M3",
}
PAIR = {"A3_M1_Seed1": "A1_R18_Baseline_Seed1", "A6_M1_M3_Seed1": "A1_R18_Baseline_Seed1"}  # others vs A0
BASELINES = ("A0_R18_Baseline", "A1_R18_Baseline_Seed1")


def resolve(token):
    token = token.strip()
    for name in EXPERIMENTS:
        if token == name or token == name.split("_", 1)[0]:
            return name
    raise KeyError(f"Unknown experiment {token}; choose from {list(EXPERIMENTS)}")
