#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate all YAML configs for the Unified 16-Experiment `Exp32_Spatial_Backbone` Suite:
  - 8 Spatial-Fidelity Backbone Schemes (`B1, B2, B4, B5, B6, B9, B7, B8`) -> `01_Spatial_*`..`08_Spatial_*`
  - 8 Foreground-Background Anti-Confusion Backbone Schemes (`F1..F8`) -> `09_FGBG_*`..`16_FGBG_*`
  - Plus reference baselines (`B0` -> `00_Ref_Native_Exp32`, `B3` -> `B3_Learned108_Control`).

Default Neck Spec (`--neck-spec paper_native`, LOCKED FOR PAPER):
  - `RTDETR_Exp31_32_Ablation/configs/02_baseline_hrnet.yaml` (`AIFI=[1024, 8]`, `RepC3 repeats=3`) + Native GIoU Loss,
    guaranteeing 100% strict single-factor Backbone ablation across ALL 16 models (`01_Baseline_R18`, `02_Baseline_HRNet`,
    `03_Ref_Exp32_NativeNeck`, 8 Spatial schemes, and 8 FGBG schemes).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
ROOT = REPO_ROOT
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
for _fb in (
    str(REPO_ROOT),
    str(REPO_ROOT / ".pypkg"),
    r"E:\envs\my_env\Lib\site-packages",
    r"E:\envs\isaaclab\Lib\site-packages",
    r"E:\envs\RareCLIP\Lib\site-packages",
):
    if os.path.isdir(_fb) and _fb not in sys.path:
        sys.path.append(_fb)

import yaml

# Canonical metadata for all 18 configs (2 references + 16 active unified experiments):
# exp_id -> (group, run_dir_name, backbone_class, variant_arg, use_aux_sep)
EXP_SPECS = {
    "B0": ("ref", "00_Ref_Native_Exp32", "HRNetRepStarFast", None, False),
    "B3": ("ref", "B3_Learned108_Control", "HRNetSpatialExp32", "B3", False),
    # 8 Spatial-Fidelity Schemes
    "B1": ("spatial", "01_Spatial_B1_SIPT_Haar72", "HRNetSpatialExp32", "B1", False),
    "B2": ("spatial", "02_Spatial_B2_SIPT_Phase72", "HRNetSpatialExp32", "B2", False),
    "B4": ("spatial", "03_Spatial_B4_SPS_Stem", "HRNetSpatialExp32", "B4", False),
    "B5": ("spatial", "04_Spatial_B5_SPRD_Stem2", "HRNetSpatialExp32", "B5", False),
    "B6": ("spatial", "05_Spatial_B6_SPRD_P2P3_Fusion", "HRNetSpatialExp32", "B6", False),
    "B9": ("spatial", "06_Spatial_B9_SPRD_Transition1", "HRNetSpatialExp32", "B9", False),
    "B7": ("spatial", "07_Spatial_B7_SIPT_SPS", "HRNetSpatialExp32", "B7", False),
    "B8": ("spatial", "08_Spatial_B8_SIPT_SPRD", "HRNetSpatialExp32", "B8", False),
    # 8 Foreground-Background Anti-Confusion Schemes
    "F1": ("fgbg", "09_FGBG_B1_SemGateHaarFold", "HRNetRepStarFastFGBG", "B1_SemGateHaarFold", False),
    "F2": ("fgbg", "10_FGBG_B2_LocalSingularityHaar", "HRNetRepStarFastFGBG", "B2_LocalSingularityHaar", False),
    "F3": ("fgbg", "11_FGBG_B3_CenterSurroundHR", "HRNetRepStarFastFGBG", "B3_CenterSurroundHR", False),
    "F4": ("fgbg", "12_FGBG_B4_TopDownSemSuppress", "HRNetRepStarFastFGBG", "B4_TopDownSemSuppress", False),
    "F5": ("fgbg", "13_FGBG_B5_BgPrototypeSub", "HRNetRepStarFastFGBG", "B5_BgPrototypeSub", False),
    "F6": ("fgbg", "14_FGBG_B6_FreqOrientFilter", "HRNetRepStarFastFGBG", "B6_FreqOrientFilter", False),
    "F7": ("fgbg", "15_FGBG_B7_AuxHardBgSepLoss", "HRNetRepStarFastFGBG", "B7_AuxHardBgSepLoss", True),
    "F8": ("fgbg", "16_FGBG_B8_UnifiedFGBG_Full", "HRNetRepStarFastFGBG", "B8_UnifiedFGBG_Full", True),
}

# Preserve short `NAMES` dictionary for external scripts
NAMES = {k: v[1] for k, v in EXP_SPECS.items()}
SPATIAL_EXPS = [k for k, v in EXP_SPECS.items() if v[0] == "spatial"]
FGBG_EXPS = [k for k, v in EXP_SPECS.items() if v[0] == "fgbg"]
ALL_16_EXPS = SPATIAL_EXPS + FGBG_EXPS
NEW_INNOVATION_EXPS = ALL_16_EXPS

EXP_ALIASES = {
    **{k: k for k in EXP_SPECS},
    **{v[1]: k for k, v in EXP_SPECS.items()},
    **{f"FGBG_B{i}": f"F{i}" for i in range(1, 9)},
    **{f"Spatial_{k}": k for k in SPATIAL_EXPS},
}

NECK_SOURCES = {
    "paper_native": REPO_ROOT / "RTDETR_Exp31_32_Ablation/configs/02_baseline_hrnet.yaml",
    "slim_exp32": REPO_ROOT / "RTDETR_Exp31_32_Ablation/configs/04_imp1_exp32_hrnetrepstarfast.yaml",
}


def resolve_exp_id(raw: str) -> str:
    key = raw.strip()
    if key in EXP_ALIASES:
        return EXP_ALIASES[key]
    for exp_id, (_, run_name, _bb, variant, _aux) in EXP_SPECS.items():
        if key == variant or key.lower() == run_name.lower() or key.lower() == exp_id.lower():
            return exp_id
    raise KeyError(f"Unknown experiment `{raw}`. Expected one of {list(EXP_SPECS.keys())}")


def build(neck_spec: str = "paper_native", custom_source: Path | None = None) -> dict:
    source = custom_source if custom_source is not None else NECK_SOURCES[neck_spec]
    if not Path(source).is_file():
        raise FileNotFoundError(f"Missing canonical source YAML: {source}")

    base = yaml.safe_load(Path(source).read_text(encoding="utf-8"))
    assert len(base["backbone"]) == 4
    assert base["head"][-1][2] == "RTDETRDecoder" and base["head"][-1][0] == [15, 18, 21]
    assert base["head"][9][2] == "Conv" and base["head"][9][0] == 1  # Global layer 13: P3 lateral Conv
    assert not any(
        k in base for k in ("tiny_uav", "imp3_v2", "imp3_v3", "neck_quality_aux", "scre_splf", "dut_sparse_v3", "uav_research")
    )

    pretrained_flag = bool(base["backbone"][0][3][0]) if base["backbone"][0][3] else True
    base["backbone"][0] = [-1, 1, "HRNetRepStarFast", [pretrained_flag]]

    cfg_dir = HERE / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    experiments_meta = []
    for key, (group, run_name, bb_cls, variant_arg, use_aux_sep) in EXP_SPECS.items():
        cfg = copy.deepcopy(base)
        if bb_cls != "HRNetRepStarFast":
            cfg["backbone"][0] = [-1, 1, bb_cls, [pretrained_flag, variant_arg]]
        assert cfg["head"] == base["head"]
        cfg_path = cfg_dir / f"{key}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        experiments_meta.append(
            {
                "id": key,
                "group": group,
                "run_name": run_name,
                "backbone": bb_cls,
                "variant": variant_arg or "Exp32_Baseline",
                "use_aux_sep": use_aux_sep,
                "use_inner_nwd": False,
                "yaml": f"Exp32_Spatial_Backbone/configs/{key}.yaml",
            }
        )

    manifest = {
        "neck_spec": neck_spec,
        "loss_spec": "native_giou",
        "save_root": "Final_Exp32_Backbone_All",
        "source_yaml": str(Path(source).resolve().relative_to(REPO_ROOT).as_posix())
        if Path(source).resolve().is_relative_to(REPO_ROOT)
        else str(source),
        "spatial_experiments": SPATIAL_EXPS,
        "fgbg_experiments": FGBG_EXPS,
        "active_16_experiments": ALL_16_EXPS,
        "experiments": experiments_meta,
    }
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[OK] Generated {len(EXP_SPECS)} unified configs (neck_spec={neck_spec}, loss=native_giou from `{source}`)",
        flush=True,
    )
    print(f"[OK] 8 Spatial targets : {', '.join(EXP_SPECS[k][1] for k in SPATIAL_EXPS)}", flush=True)
    print(f"[OK] 8 FGBG targets    : {', '.join(EXP_SPECS[k][1] for k in FGBG_EXPS)}", flush=True)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--neck-spec",
        choices=("paper_native", "slim_exp32"),
        default="paper_native",
        help="paper_native: untouched Native Neck (AIFI=1024, RepC3 n=3) + Native GIoU",
    )
    p.add_argument("--source", type=Path, default=None, help="Optional explicit source YAML override")
    args = p.parse_args()
    build(neck_spec=args.neck_spec, custom_source=args.source)
