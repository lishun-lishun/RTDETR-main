#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generates all 12 model YAML configs (00_Baseline_R18, 00_Baseline_HRNet, 01..10)
with 100% identical native RT-DETR Neck (`AIFI=1024, RepC3=3`) and Decoder (`RTDETRDecoder`).
"""
from __future__ import annotations

from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = SUITE_DIR / "configs"

R18_YAML = """# 00_Baseline_R18: Vanilla RT-DETR-R18 + Native CCFM (AIFI=1024, RepC3=3) + RTDETRDecoder
nc: 80
scales:
  l: [1.00, 1.00, 1024]

backbone:
  - [-1, 1, ConvNormLayer, [32, 3, 2, None, False, 'relu']] # 0-P1/2
  - [-1, 1, ConvNormLayer, [32, 3, 1, None, False, 'relu']] # 1
  - [-1, 1, ConvNormLayer, [64, 3, 1, None, False, 'relu']] # 2
  - [-1, 1, nn.MaxPool2d, [3, 2, 1]]                        # 3-P2/4
  - [-1, 1, Blocks, [64, BasicBlock, 2, 2, 'relu']]         # 4-P2/4
  - [-1, 1, Blocks, [128, BasicBlock, 2, 3, 'relu']]        # 5-P3/8
  - [-1, 1, Blocks, [256, BasicBlock, 2, 4, 'relu']]        # 6-P4/16
  - [-1, 1, Blocks, [512, BasicBlock, 2, 5, 'relu']]        # 7-P5/32

head:
  - [-1, 1, Conv, [256, 1, 1, None, 1, 1, False]]  # 8 input_proj.2
  - [-1, 1, AIFI, [1024, 8]]                       # 9
  - [-1, 1, Conv, [256, 1, 1]]                     # 10, Y5

  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]     # 11
  - [6, 1, Conv, [256, 1, 1, None, 1, 1, False]]   # 12 input_proj.1
  - [[-2, -1], 1, Concat, [1]]                     # 13
  - [-1, 3, RepC3, [256, 0.5]]                     # 14, fpn_blocks.0
  - [-1, 1, Conv, [256, 1, 1]]                     # 15, Y4

  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]     # 16
  - [5, 1, Conv, [256, 1, 1, None, 1, 1, False]]   # 17 input_proj.0
  - [[-2, -1], 1, Concat, [1]]                     # 18
  - [-1, 3, RepC3, [256, 0.5]]                     # 19, X3 / fpn_blocks.1

  - [-1, 1, Conv, [256, 3, 2]]                     # 20, downsample_convs.0
  - [[-1, 15], 1, Concat, [1]]                     # 21
  - [-1, 3, RepC3, [256, 0.5]]                     # 22, F4 / pan_blocks.0

  - [-1, 1, Conv, [256, 3, 2]]                     # 23, downsample_convs.1
  - [[-1, 10], 1, Concat, [1]]                     # 24
  - [-1, 3, RepC3, [256, 0.5]]                     # 25, F5 / pan_blocks.1

  - [[19, 22, 25], 1, RTDETRDecoder, [nc, 256, 300, 4, 8, 3]]  # 26 Detect(P3, P4, P5)
"""

MULTI_OUT_TEMPLATE = """# {exp_name}: {desc}
# Native RT-DETR Neck (AIFI=1024, RepC3=3) + RTDETRDecoder — 100% identical to 00_Baseline_R18 / 00_Baseline_HRNet.
nc: 80
scales:
  l: [1.00, 1.00, 1024]

backbone:
  - [-1, 1, {cls_name}, [True]]  # 0 -> [P3/8, P4/16, P5/32]
  - [0, 1, HRNetFeature, [0]]    # 1-P3/8
  - [0, 1, HRNetFeature, [1]]    # 2-P4/16
  - [0, 1, HRNetFeature, [2]]    # 3-P5/32

head:
  - [-1, 1, Conv, [256, 1, 1, None, 1, 1, False]]  # 4 input_proj.2
  - [-1, 1, AIFI, [1024, 8]]                       # 5
  - [-1, 1, Conv, [256, 1, 1]]                     # 6, Y5

  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]     # 7
  - [2, 1, Conv, [256, 1, 1, None, 1, 1, False]]   # 8 input_proj.1
  - [[-2, -1], 1, Concat, [1]]                     # 9
  - [-1, 3, RepC3, [256, 0.5]]                     # 10, fpn_blocks.0
  - [-1, 1, Conv, [256, 1, 1]]                     # 11, Y4

  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]     # 12
  - [1, 1, Conv, [256, 1, 1, None, 1, 1, False]]   # 13 input_proj.0
  - [[-2, -1], 1, Concat, [1]]                     # 14
  - [-1, 3, RepC3, [256, 0.5]]                     # 15, fpn_blocks.1
  - [-1, 1, Conv, [256, 3, 2]]                     # 16, downsample_convs.0

  - [[-1, 11], 1, Concat, [1]]                     # 17
  - [-1, 3, RepC3, [256, 0.5]]                     # 18, pan_blocks.0
  - [-1, 1, Conv, [256, 3, 2]]                     # 19, downsample_convs.1

  - [[-1, 6], 1, Concat, [1]]                      # 20
  - [-1, 3, RepC3, [256, 0.5]]                     # 21, pan_blocks.1

  - [[15, 18, 21], 1, RTDETRDecoder, [nc, 256, 300, 4, 8, 3]]  # 22 Detect(P3, P4, P5)
"""

EXP_CLASS_LIST = [
    ("00_Baseline_HRNet", "BaseHRNetV2W18", "Vanilla HRNetV2-W18 + Native CCFM (AIFI=1024, RepC3=3)"),
    ("01_S1_DenseBase", "S1_DenseBase", "S1 Controlled Single Dense Stream (No P2 Fold)"),
    ("02_S2_DirectP2Fold", "S2_DirectP2Fold", "S2 Exact S1 + Direct Orthogonal Haar P2->P3 Fold"),
    ("03_S3_SemGateP2Fold", "S3_SemGateP2Fold", "S3 Exact S2 + Single P3/P4->P2 Semantic Gate"),
    ("04_B4_FullStage1_S3", "B4_FullStage1_S3", "B4 Isolated Full Pretrained Stage1 (layer1.0..3) on S3"),
    ("05_B5_Stage2BiFoldNet", "B5_Stage2BiFoldNet", "B5 1-Stage Bilateral P2<->P3 Exchange + Dense Single-Stream"),
    ("06_B6_FoveaFoldNet", "B6_FoveaFoldNet", "B6 Bio-Inspired Foveated Saliency P2 Refiner"),
    ("07_B7_PolyPhaseRepNet", "B7_PolyPhaseRepNet", "B7 Pure Single-Stream Lossless 4-Phase Lifting @ 80x80"),
    ("08_B8_ISTARPCANet", "B8_ISTARPCANet", "B8 Unrolled 2-Step ISTA Low-Rank/Sparse P2 Refiner"),
    ("09_B9_UAVHGNetv2", "B9_UAVHGNetv2", "B9 Anti-Aliased Pretrained Stem + HGNetv2 Dense Agg + S3 Gate"),
    ("10_B10_RepFreqStarNet", "B10_RepFreqStarNet", "B10 Pure Single-Stream Dense Star Nonlinearity + S3 Gate"),
]


def generate_configs(out_dir: Path = CONFIGS_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    r18_path = out_dir / "00_Baseline_R18.yaml"
    r18_path.write_text(R18_YAML, encoding="utf-8")
    written.append(r18_path)
    for exp_name, cls_name, desc in EXP_CLASS_LIST:
        p = out_dir / f"{exp_name}.yaml"
        p.write_text(MULTI_OUT_TEMPLATE.format(exp_name=exp_name, cls_name=cls_name, desc=desc), encoding="utf-8")
        written.append(p)
    return written


if __name__ == "__main__":
    files = generate_configs()
    print(f"[OK] Generated {len(files)} YAML configs under {CONFIGS_DIR}")
