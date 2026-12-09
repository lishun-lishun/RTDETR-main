# Exp32_Spatial_Backbone — Unified 16-Exp Spatial & FGBG Backbone Suite (1 GPU = 1 Process)

Strictly non-invasive single-factor Backbone ablation suite (0 bytes modified in `ultralytics/` or historical runs).
All 16 schemes mount onto the **untouched Native RT-DETR Neck (`AIFI=[1024, 8] + 4x RepC3(n=3)`) + `RTDETRDecoder` + Native `GIoU` Loss** for strict single-factor Backbone comparison against `01_Baseline_R18`, `02_Baseline_HRNet`, and `03_Ref_Exp32_NativeNeck`, trained with the 100% locked `exp31_legacy` recipe (`150 epochs, patience=0, batch=8, imgsz=640, AdamW, lr0=0.0001, lrf=0.1, warmup_epochs=5.0, cos_lr=True, amp=True, mosaic=0.0, seed=0, pretrained=False`), saving all weights, logs, and `_eval_summary/` under `Final_Exp32_Backbone_All/DUT-Anti-UAV/`.

## Verified Specs (`640x640`, Native RT-DETR Neck `AIFI=1024, RepC3 n=3`, Native GIoU)
| CLI ID | Group | Unified Run Directory (`Final_Exp32_Backbone_All/DUT-Anti-UAV/`) | `[P3, P4, P5]` | Train (M) | Deploy (M) | GFLOPs@640 | AuxFGBG Loss |
| :---: | :---: | --- | :---: | :---: | :---: | :---: | :---: |
| `B1` | Spatial | `01_Spatial_B1_SIPT_Haar72` | `[108, 72, 144]` | `11.674` | `11.391` | `58.29` | OFF |
| `B2` | Spatial | `02_Spatial_B2_SIPT_Phase72` | `[108, 72, 144]` | `11.674` | `11.391` | `58.29` | OFF |
| `B4` | Spatial | `03_Spatial_B4_SPS_Stem` | `[36, 72, 144]` | `11.624` | `11.341` | `56.16` | OFF |
| `B5` | Spatial | `04_Spatial_B5_SPRD_Stem2` | `[36, 72, 144]` | `11.672` | `11.372` | `58.05` | OFF |
| `B6` | Spatial | `05_Spatial_B6_SPRD_P2P3_Fusion` | `[36, 72, 144]` | `11.669` | `11.372` | `58.05` | OFF |
| `B9` | Spatial | `06_Spatial_B9_SPRD_Transition1` | `[36, 72, 144]` | `11.693` | `11.372` | `58.05` | OFF |
| `B7` | Spatial | `07_Spatial_B7_SIPT_SPS` | `[108, 72, 144]` | `11.642` | `11.359` | `56.40` | OFF |
| `B8` | Spatial | `08_Spatial_B8_SIPT_SPRD` | `[108, 72, 144]` | `11.704` | `11.391` | `58.29` | OFF |
| `F1` | FGBG | `09_FGBG_B1_SemGateHaarFold` | `[36, 72, 144]` | `11.658` | `11.374` | `58.07` | OFF |
| `F2` | FGBG | `10_FGBG_B2_LocalSingularityHaar` | `[36, 72, 144]` | `11.656` | `11.372` | `58.05` | OFF |
| `F3` | FGBG | `11_FGBG_B3_CenterSurroundHR` | `[36, 72, 144]` | `11.663` | `11.379` | `58.18` | OFF |
| `F4` | FGBG | `12_FGBG_B4_TopDownSemSuppress` | `[36, 72, 144]` | `11.657` | `11.374` | `58.06` | OFF |
| `F5` | FGBG | `13_FGBG_B5_BgPrototypeSub` | `[36, 72, 144]` | `11.656` | `11.373` | `58.05` | OFF |
| `F6` | FGBG | `14_FGBG_B6_FreqOrientFilter` | `[36, 72, 144]` | `11.655` | `11.372` | `58.04` | OFF |
| `F7` | FGBG | `15_FGBG_B7_AuxHardBgSepLoss` | `[36, 72, 144]` | `11.656` | `11.372` | `58.05` | ON (Train-only P3) |
| `F8` | FGBG | `16_FGBG_B8_UnifiedFGBG_Full` | `[36, 72, 144]` | `11.658` | `11.375` | `58.08` | ON (Train-only P3) |

*(Reference baselines `00_Ref_Native_Exp32` `B0` and `B3_Learned108_Control` `B3` are also available in `configs/`.)*

## Commands (Strictly 1 GPU = 1 Standalone Process, Zero DDP)
```bash
# 1. Unit tests & 18-model GPU verification
python -m unittest discover -s Exp32_Spatial_Backbone/tests -v
python -u Exp32_Spatial_Backbone/verify.py --exp all --device cuda:0 --imgsz 128 --backward --gflops

# 2A. Auto-queue all 16 experiments across 8 GPUs (non-DDP: 1 GPU runs 1 standalone train.py)
python -u Exp32_Spatial_Backbone/train_16exp_queue.py --gpus 0,1,2,3,4,5,6,7 --only all --execute

# 2B. Or launch any single experiment directly on 1 GPU
CUDA_VISIBLE_DEVICES=0 python -u Exp32_Spatial_Backbone/train.py --exp B1 --data dataset/DUT-Anti-UAV.yaml --device 0 --execute

# 3. Idle single-GPU unified 11-column evaluation for all 16 models (+ baselines via --ref-dir)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 python -u Exp32_Spatial_Backbone/eval_spatial.py --dataset DUT-Anti-UAV --base-dir Final_Exp32_Backbone_All/DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --split test --imgsz 640 --batch 8 --force
```
