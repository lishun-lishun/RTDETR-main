#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate all YAML configs for `Exp32_OnDemand_Backbone` (`OD0` reference + `OD1` through `OD6` innovations):
  - Default `--neck-spec paper_native` (RECOMMENDED FOR SINGLE-FACTOR BACKBONE PAPER ABLATION):
      Uses `RTDETR_Exp31_32_Ablation/configs/02_baseline_hrnet.yaml` (`AIFI=[1024, 8]`, `RepC3 repeats=3`) + Native GIoU.
  - Optional `--neck-spec slim_exp32` (`AIFI=[512, 8]`, `RepC3 repeats=2`) or `--neck-spec exp32_hilohaar`.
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
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
# Direct script launches must resolve this checkout before any installed Ultralytics.
sys.path[:0] = [str(HERE), str(REPO_ROOT)]
for _fb in (
    str(REPO_ROOT / ".pypkg"),
    r"E:\envs\my_env\Lib\site-packages",
    r"E:\envs\isaaclab\Lib\site-packages",
    r"E:\envs\RareCLIP\Lib\site-packages",
):
    if os.path.isdir(_fb) and _fb not in sys.path:
        sys.path.append(_fb)

import yaml

# exp_id -> (run_dir_name, backbone_cls, variant_arg, description)
EXP_SPECS = {
    "OD0": (
        "00_Ref_Exp32_Baseline",
        "HRNetRepStarFast",
        None,
        "Reference HRNetRepStarFast (26 cross-scale edges across Stage 2-4)",
    ),
    "OD1": (
        "01_OD1_ZeroEdge_Control",
        "HRNetOnDemandExp32",
        "OD1",
        "Ablation control: remove 16 intra-stage fusion edges in Stage 3 & 4 (stage-end fusion only)",
    ),
    "OD2": (
        "02_OD2_ODBus_ChannelHub",
        "HRNetOnDemandExp32",
        "OD2",
        "Innovation A (OD-Bus): 0 pairwise Stage-3/4 edges + 2 stage-boundary On-Demand Latent Feature Buses",
    ),
    "OD3": (
        "03_OD3_ODMemory_EarlyExitP2",
        "HRNetOnDemandExp32",
        "OD3",
        "Innovation B (OD-Memory): Early-exit Stage-2 P2 Detail Memory Bank + Spatial On-Demand Dual Fetcher",
    ),
    "OD4": (
        "04_OD4_ODPruneRep_SparseGate",
        "HRNetOnDemandExp32",
        "OD4",
        "Innovation C (OD-PruneRep): Self-scoring stretched hard-sigmoid edge gates + physical zero-edge deploy pruning",
    ),
    "OD5": (
        "05_OD5_Unified_OD_HRNet",
        "HRNetOnDemandExp32",
        "OD5",
        "Combined A + B (OD-HRNet): Early-exit P2 Detail Memory + Spatial Dual Fetcher + Stage-3/4 OD-Bus",
    ),
    "OD6": (
        "06_OD6_Turbo_OD_HRNet",
        "HRNetOnDemandExp32",
        "OD6",
        "Ultra-Fast A + B + LiteStage1 (OD-HRNet-Turbo): OD5 + 2-block pretrained Layer1 (160x160 bottleneck halved)",
    ),
}

ACTIVE_OD_EXPS = ["OD1", "OD2", "OD3", "OD4", "OD5", "OD6"]
NAMES = {k: v[0] for k, v in EXP_SPECS.items()}

EXP_ALIASES = {
    **{k: k for k in EXP_SPECS},
    **{v[0]: k for k, v in EXP_SPECS.items()},
}

NECK_SOURCES = {
    "paper_native": REPO_ROOT / "RTDETR_Exp31_32_Ablation/configs/02_baseline_hrnet.yaml",
    "slim_exp32": REPO_ROOT / "RTDETR_Exp31_32_Ablation/configs/04_imp1_exp32_hrnetrepstarfast.yaml",
    "exp32_hilohaar": REPO_ROOT / "RTDETR_Exp31_32_Ablation/configs/08_exp32_full.yaml",
}


def resolve_exp_id(raw: str) -> str:
    key = raw.strip()
    if key in EXP_ALIASES:
        return EXP_ALIASES[key]
    for eid, (run_name, _cls, _var, _desc) in EXP_SPECS.items():
        if key.lower() in (eid.lower(), run_name.lower()):
            return eid
    raise KeyError(f"Unknown experiment `{raw}`. Expected one of {list(EXP_SPECS.keys())}")


def build(neck_spec: str = "paper_native", custom_source: Path | None = None) -> dict:
    source = custom_source if custom_source is not None else NECK_SOURCES[neck_spec]
    if not Path(source).is_file():
        raise FileNotFoundError(f"Missing canonical source YAML: {source}")

    base = yaml.safe_load(Path(source).read_text(encoding="utf-8"))
    assert len(base["backbone"]) == 4
    assert base["head"][-1][2] == "RTDETRDecoder" and base["head"][-1][0] == [15, 18, 21]

    pretrained_flag = bool(base["backbone"][0][3][0]) if base["backbone"][0][3] else True
    base["backbone"][0] = [-1, 1, "HRNetRepStarFast", [pretrained_flag]]

    cfg_dir = HERE / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    experiments_meta = []
    for eid, (run_name, bb_cls, variant_arg, desc) in EXP_SPECS.items():
        cfg = copy.deepcopy(base)
        if bb_cls != "HRNetRepStarFast":
            cfg["backbone"][0] = [-1, 1, bb_cls, [pretrained_flag, variant_arg]]
        cfg_path = cfg_dir / f"{eid}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        experiments_meta.append(
            {
                "id": eid,
                "run_name": run_name,
                "backbone": bb_cls,
                "variant": variant_arg or "Exp32_Baseline",
                "description": desc,
                "yaml": f"Exp32_OnDemand_Backbone/configs/{eid}.yaml",
            }
        )

    manifest = {
        "neck_spec": neck_spec,
        "loss_spec": "native_giou",
        "save_root": "Final_Exp32_OnDemand_Backbone",
        "source_yaml": str(Path(source).resolve().relative_to(REPO_ROOT).as_posix())
        if Path(source).resolve().is_relative_to(REPO_ROOT)
        else str(source),
        "active_experiments": ACTIVE_OD_EXPS,
        "experiments": experiments_meta,
    }
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Generated {len(EXP_SPECS)} On-Demand configs (neck_spec={neck_spec} from `{source}`)", flush=True)
    print(f"[OK] Active 6 targets: {', '.join(EXP_SPECS[k][0] for k in ACTIVE_OD_EXPS)}", flush=True)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--neck-spec", choices=tuple(NECK_SOURCES.keys()), default="paper_native")
    p.add_argument("--source", type=Path, default=None)
    args = p.parse_args()
    build(neck_spec=args.neck_spec, custom_source=args.source)
