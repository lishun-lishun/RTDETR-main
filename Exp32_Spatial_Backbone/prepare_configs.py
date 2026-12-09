#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate all YAML configs for `Exp32_Spatial_Backbone`:
  - Default Neck Spec (`--neck-spec paper_native`, RECOMMENDED FOR PAPER):
      Uses `RTDETR_Exp31_32_Ablation/configs/02_baseline_hrnet.yaml` (`AIFI=[1024, 8]`, `RepC3 repeats=3`),
      guaranteeing 100% strict single-factor Backbone variable control against `01_Baseline_R18`,
      `02_Baseline_HRNet`, and `03_Ref_Exp32_NativeNeck` (all Neck lightweighting stays strictly in Innovation 2).
  - Optional `--neck-spec slim_exp32`:
      Uses `RTDETR_Exp31_32_Ablation/configs/04_imp1_exp32_hrnetrepstarfast.yaml` (`AIFI=[512, 8]`, `RepC3 repeats=2`).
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

NAMES = {
    "B0": "Native_Exp32",
    "B1": "SIPT_Haar72",
    "B2": "SIPT_Phase72",
    "B3": "Learned108_Control",
    "B4": "SPS_Stem",
    "B5": "SPRD_Stem2",
    "B6": "SPRD_P2P3_Fusion",
    "B7": "SIPT_SPS",
    "B8": "SIPT_SPRD",
    "B9": "SPRD_Transition1",
}

# The 8 new spatial-fidelity innovation experiments (excluding old baseline B0 and dummy 1x1 width control B3)
NEW_INNOVATION_EXPS = ["B1", "B2", "B4", "B5", "B6", "B9", "B7", "B8"]

NECK_SOURCES = {
    "paper_native": REPO_ROOT / "RTDETR_Exp31_32_Ablation/configs/02_baseline_hrnet.yaml",
    "slim_exp32": REPO_ROOT / "RTDETR_Exp31_32_Ablation/configs/04_imp1_exp32_hrnetrepstarfast.yaml",
}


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

    for key in NAMES:
        cfg = copy.deepcopy(base)
        if key != "B0":
            cfg["backbone"][0] = [-1, 1, "HRNetSpatialExp32", [pretrained_flag, key]]
        assert cfg["head"] == base["head"]
        (cfg_dir / f"{key}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    manifest = {
        "neck_spec": neck_spec,
        "source_yaml": str(Path(source).resolve().relative_to(REPO_ROOT).as_posix())
        if Path(source).resolve().is_relative_to(REPO_ROOT)
        else str(source),
        "all_experiments": NAMES,
        "new_innovation_experiments": {k: f"{k}_{NAMES[k]}" for k in NEW_INNOVATION_EXPS},
    }
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Generated 10 configs (neck_spec={neck_spec} from `{source}`): {', '.join(NAMES)}", flush=True)
    print(f"[OK] 8 New Innovation targets: {', '.join(f'{k}_{NAMES[k]}' for k in NEW_INNOVATION_EXPS)}", flush=True)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--neck-spec",
        choices=("paper_native", "slim_exp32"),
        default="paper_native",
        help="paper_native: untouched Native Neck (AIFI=1024, RepC3 n=3); slim_exp32: AIFI=512, RepC3 n=2",
    )
    p.add_argument("--source", type=Path, default=None, help="Optional explicit source YAML override")
    args = p.parse_args()
    build(neck_spec=args.neck_spec, custom_source=args.source)
