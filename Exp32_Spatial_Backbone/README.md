# Exp32_Spatial_Backbone — Spatial-Fidelity Backbone Innovation Suite (Single-GPU Per Experiment)

Strictly non-invasive single-factor Backbone ablation suite (0 bytes modified in `ultralytics/` or historical runs).
All configurations mount onto the **untouched Native RT-DETR Neck (`AIFI=[1024, 8] + 4x RepC3(n=3)`) + `RTDETRDecoder` + Native `GIoU` Loss** for rigorous paper-grade single-factor Backbone comparison against `01_Baseline_R18` (`19.87M / 58.08G`), `02_Baseline_HRNet` (`18.06M / 77.40G`), and `03_Ref_Exp32_NativeNeck` (`B0`: `11.37M / 58.05G`), trained with the 100% locked `exp31_legacy` recipe (`150 epochs, batch=8, imgsz=640, AdamW, lr0=0.0001, lrf=0.1, warmup_epochs=5.0, cos_lr=True, amp=True, mosaic=0.0, seed=0, pretrained=False`) and `PairedTrainer`.

## Verified Specs (`640x640`, Native RT-DETR Neck `AIFI=1024, RepC3 n=3`)
| ID | Model Directory (`Final_Exp32_Spatial_Backbone/DUT-Anti-UAV/`) | `[P3, P4, P5]` | Train Params (M) | Deploy Params (M) | GFLOPs@640 | FP64 Fuse Rel Err | Core Spatial-Fidelity Mechanism |
| --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| `B0` | `B0_Native_Exp32` *(Ref)* | `[36, 72, 144]` | `11.656` | `11.372` | `58.05` | `2.90e-15` | Reference `HRNetRepStarFast` + untouched Native Neck |
| `B1` | `B1_SIPT_Haar72` | `[108, 72, 144]` | `11.674` | `11.391` | `58.29` | `2.90e-15` | Stage-3 `P2 (160x160x18)` lossless 2D Haar `72ch` passthrough concatenated to Stage-4 `P3` |
| `B2` | `B2_SIPT_Phase72` | `[108, 72, 144]` | `11.674` | `11.391` | `58.29` | `2.90e-15` | Stage-3 `P2` lossless `PixelUnshuffle(2)` `72ch` 4-phase passthrough |
| `B4` | `B4_SPS_Stem` | `[36, 72, 144]` | `11.624` | `11.341` | `56.16` | `2.96e-15` | `PixelUnshuffle(4)` lossless 48-phase RGB + 16-ch learned context Spatial-Preserving Stem |
| `B5` | `B5_SPRD_Stem2` | `[36, 72, 144]` | `11.672` | `11.372` | `58.05` | `2.90e-15` | Structural Phase-Reparameterized Downsampling (`PhaseRepDown`) on Stem stride-2 conv (0 deploy overhead) |
| `B6` | `B6_SPRD_P2P3_Fusion` | `[36, 72, 144]` | `11.669` | `11.372` | `58.05` | `2.90e-15` | `PhaseRepDown` on all 5 Stage-2/3 `P2 -> P3` down-fusion edges (0 deploy overhead) |
| `B9` | `B9_SPRD_Transition1` | `[36, 72, 144]` | `11.693` | `11.372` | `58.05` | `2.90e-15` | `PhaseRepDown` on Stage-1 -> Stage-2 `P3` creation (`256 -> 36`, 0 deploy overhead) |
| `B7` | `B7_SIPT_SPS` | `[108, 72, 144]` | `11.642` | `11.359` | `56.40` | `2.96e-15` | Combined `SIPT-Haar72 + SPS Stem` (`B1 + B4`) |
| `B8` | `B8_SIPT_SPRD` | `[108, 72, 144]` | `11.704` | `11.391` | `58.29` | `2.90e-15` | Combined `SIPT-Haar72 + SPRD Stem2 & P2->P3 Fusion` (`B1 + B5 + B6`) |

*(Note: `B3_Learned108_Control` is also generated in `configs/B3.yaml` if a capacity-matched control is ever needed.)*

## Verification & Single-GPU Launch Commands (1 GPU = 1 Standalone Program)
```bash
# 1. Unit tests & real-repo GPU verification
python -m unittest discover -s Exp32_Spatial_Backbone/tests -v
python -u Exp32_Spatial_Backbone/verify.py --exp all --device cuda:0 --imgsz 128 --backward --gflops

# 2. Single-GPU training (1 physical GPU runs 1 standalone program; dry-run without --execute)
python -u Exp32_Spatial_Backbone/train.py --exp B1 --data dataset/DUT-Anti-UAV.yaml --device 0 --execute

# 3. Idle single-GPU unified 11-column test evaluation (split=test, imgsz=640, batch=8)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 python -u Exp32_Spatial_Backbone/eval_spatial.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --split test --imgsz 640 --batch 8 --force
```
