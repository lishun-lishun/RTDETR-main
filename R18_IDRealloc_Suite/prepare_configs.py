#!/usr/bin/env python3
"""Generate strictly decoupled Priority configs (P1a..P5), combined IsoCSLC configs (C1..C2),
and progressive H1..H4b configs with 100% verbatim 01_Baseline_R18 Neck/Head."""
import copy
from pathlib import Path
import yaml

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent
BASELINE_YAML = REPO_ROOT / "Exp32_Original_8Exp_Suite" / "configs" / "01_Baseline_R18.yaml"
OUT_DIR = SUITE_DIR / "configs"

# (exp_name, [compact_stem, s2_blocks, s3_blocks, s5_ch, poly_p23, exit_mode])
EXPERIMENTS = [
    # --- Strictly decoupled single-variable Priority tests (each changes ONLY 1 variable vs 01_Baseline_R18) ---
    ("P1a_StemOnly",             [True,  2, 2, 512, False, "none"]),
    ("P1b_S2TrimOnly",           [False, 1, 2, 512, False, "none"]),
    ("P2a_S5_256_Only",          [False, 2, 2, 256, False, "none"]),
    ("P2b_S5_384_Only",          [False, 2, 2, 384, False, "none"]),
    ("P3a_S3Deep3_Only",         [False, 2, 3, 512, False, "none"]),
    ("P3b_PolyP23_Only",         [False, 2, 2, 512, True,  "none"]),
    ("P5_IsoCSLC_Only",          [False, 2, 2, 512, False, "isocslc"]),
    # --- Combined candidates with IsoCSLC (Target vs. Background Discrimination) ---
    ("C1_IDRealloc_IsoCSLC_256", [True,  1, 3, 256, True,  "isocslc"]),
    ("C2_IDRealloc_IsoCSLC_384", [True,  1, 4, 384, True,  "isocslc"]),
    # --- Preserved progressive H1..H4b configs ---
    ("01_H1_CompactStemS2",      [True,  1, 2, 512, False, "none"]),
    ("02_H2a_S5_256",            [True,  1, 2, 256, False, "none"]),
    ("03_H2b_S5_384",            [True,  1, 2, 384, False, "none"]),
    ("04_H3a_P3Deep3_PolyDown",  [True,  1, 3, 256, True,  "none"]),
    ("05_H3b_P3Deep4_PolyDown",  [True,  1, 4, 256, True,  "none"]),
    ("06_H4a_Full_RF_S5_256",    [True,  1, 3, 256, True,  "static_rf"]),
    ("07_H4b_Full_RF_S5_384",    [True,  1, 4, 384, True,  "static_rf"]),
]


def _shift_from(f, delta: int):
    if isinstance(f, int):
        return f + delta if f >= 0 else f
    if isinstance(f, list):
        return [x + delta if isinstance(x, int) and x >= 0 else x for x in f]
    return f


def main() -> None:
    if not BASELINE_YAML.is_file():
        raise FileNotFoundError(f"Baseline R18 YAML not found: {BASELINE_YAML}")
    base_cfg = yaml.safe_load(BASELINE_YAML.read_text(encoding="utf-8"))
    delta = 4 - len(base_cfg["backbone"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 00_Baseline_R18: 100% verbatim official RT-DETR-R18 baseline for same-batch control
    base_out = OUT_DIR / "00_Baseline_R18.yaml"
    base_out.write_text(yaml.safe_dump(base_cfg, sort_keys=False), encoding="utf-8")
    print(f"[OK] Generated {base_out.relative_to(REPO_ROOT)} (verbatim 01_Baseline_R18 baseline)")

    for exp_name, flags in EXPERIMENTS:
        cfg = copy.deepcopy(base_cfg)
        cfg["backbone"] = [
            [-1, 1, "IDReallocResNet18", list(flags)],
            [0, 1, "HRNetFeature", [0]],
            [0, 1, "HRNetFeature", [1]],
            [0, 1, "HRNetFeature", [2]],
        ]
        cfg["head"] = [[_shift_from(f, delta), n, m, args] for f, n, m, args in cfg["head"]]
        out_path = OUT_DIR / f"{exp_name}.yaml"
        out_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        print(f"[OK] Generated {out_path.relative_to(REPO_ROOT)} (args={flags})")


if __name__ == "__main__":
    main()
