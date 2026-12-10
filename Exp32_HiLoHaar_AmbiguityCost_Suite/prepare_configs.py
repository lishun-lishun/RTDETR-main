#!/usr/bin/env python3
"""Generate & smoke-test YAML configs for 06_Imp1_Imp2_Exp32_HiLoHaar + Imp3V3_AmbiguityCost
(plus optional companion Imp3=AmbiguityCost ablation rows 05b & 07b).
"""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
for _fb in (
    str(REPO_ROOT),
    str(REPO_ROOT / ".pypkg"),
    r"E:\envs\isaaclab\Lib\site-packages",
    r"E:\envs\RareCLIP\Lib\site-packages",
):
    if os.path.isdir(_fb) and _fb not in sys.path:
        sys.path.append(_fb)

import yaml

SUITE_DIR = Path(__file__).resolve().parent
OUT_CFG_DIR = SUITE_DIR / "configs"
MANIFEST_PATH = SUITE_DIR / "manifest.json"

SRC_DIR = REPO_ROOT / "Exp32_Original_8Exp_Suite" / "configs"

SPECS = [
    ("09_Full_Exp32_HiLoHaar_AmbiguityCost", SRC_DIR / "06_Imp1_Imp2_Exp32_HiLoHaar.yaml"),
    ("07b_Imp1_Imp3_Exp32_AmbiguityCost", SRC_DIR / "03_Imp1_Exp32_Backbone.yaml"),
    ("05b_Imp3_HRNet_AmbiguityCost", SRC_DIR / "02_Baseline_HRNet.yaml"),
]


def build_configs() -> dict:
    OUT_CFG_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"experiments": []}
    for name, src_yaml in SPECS:
        if not src_yaml.is_file():
            raise FileNotFoundError(f"Missing base YAML: {src_yaml}")
        cfg = yaml.safe_load(src_yaml.read_text(encoding="utf-8"))
        cfg["imp3_v3"] = "ambiguity_cost"
        dst = OUT_CFG_DIR / f"{name}.yaml"
        dst.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        manifest["experiments"].append(
            {
                "name": name,
                "yaml": str(dst.relative_to(REPO_ROOT)),
                "source_yaml": str(src_yaml.relative_to(REPO_ROOT)),
                "imp3_v3": "ambiguity_cost",
            }
        )
        print(f"[OK] Wrote {dst} (imp3_v3=ambiguity_cost)")
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Wrote manifest -> {MANIFEST_PATH}")
    return manifest


def _compute_gflops(model, imgsz: int = 640) -> float:
    import torch
    from ultralytics.utils.torch_utils import get_flops

    gf = float(get_flops(model, imgsz=imgsz))
    if gf > 0.0:
        return gf
    try:
        from torch.utils.flop_counter import FlopCounterMode

        x = torch.zeros((1, 3, imgsz, imgsz), dtype=torch.float32)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            _ = model(x)
        return float(fc.get_total_flops()) / 1e9
    except Exception:
        return 0.0


def smoke_test(manifest: dict):
    import torch
    from ultralytics import RTDETR

    print("\n[SMOKE] Verifying criterion, forward, fuse(), Params & GFLOPs...")
    x = torch.randn(1, 3, 640, 640)
    for it in manifest["experiments"]:
        det = RTDETR(str(REPO_ROOT / it["yaml"]))
        crit = det.model.init_criterion()
        cname, cmode = type(crit).__name__, getattr(crit, "mode", None)
        if cname != "Imp3V3Criterion" or cmode != "ambiguity_cost":
            raise RuntimeError(f"[FATAL] {it['name']}: expected Imp3V3Criterion(mode='ambiguity_cost'), got {cname}(mode={cmode})")
        det.model.eval()
        with torch.no_grad():
            _ = det.model(x)
        m_fused = copy.deepcopy(det.model).cpu().float().eval()
        m_fused.fuse()
        params_m = sum(p.numel() for p in m_fused.parameters()) / 1e6
        gflops = _compute_gflops(m_fused, imgsz=640)
        print(f"  [PASS] {it['name']:38s} | FusedParams={params_m:5.2f}M | GFLOPs={gflops:5.2f} | {cname}(mode={cmode})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    manifest = build_configs()
    if args.smoke:
        smoke_test(manifest)


if __name__ == "__main__":
    main()
