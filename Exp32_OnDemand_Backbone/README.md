# Exp32_OnDemand_Backbone — On-Demand Cross-Stage Feature Fetching Backbone Suite (OD1 - OD6)

Strictly non-invasive single-factor Backbone ablation suite (0 bytes modified in `ultralytics/` or historical runs).
Replaces dense, repetitive intra-stage cross-scale connections in `Stage 2-4` with **On-Demand Feature Fetching** (`OD-Bus` channel hub, `OD-Memory` early-exit `P2` detail bank + spatial dual fetcher, and `OD-PruneRep` self-scoring sparse physical edge pruning), while preserving 100% of retained ImageNet-1K `hrnetv2_w18` pretrained weights.

All 6 experiments mount onto the **untouched Native RT-DETR Neck (`AIFI=[1024, 8] + 4x RepC3(n=3)`) + `RTDETRDecoder` + Native `GIoU` Loss**, trained with the locked `exp31_legacy` recipe (`150 epochs, patience=0, batch=8, imgsz=640, AdamW, lr0=0.0001, lrf=0.1, warmup_epochs=5.0, cos_lr=True, amp=True, mosaic=0.0, seed=0, pretrained=False`) and saved under `Final_Exp32_OnDemand_Backbone/DUT-Anti-UAV/`.

## Same-GPU Verified Specs (`640x640`, RTX 5060 Ti, Fused Deploy State)
| ID | Model Directory (`Final_Exp32_OnDemand_Backbone/DUT-Anti-UAV/`) | Deploy Params (M) | Fused Layers | GFLOPs@640 | FP16 b16 (ms / FPS) | FP32 b1 (ms / FPS) | Core Mechanism |
| :---: | --- | :---: | :---: | :---: | :---: | :---: | --- |
| Ref | `01_Baseline_R18` | `19.873` | `295` | `58.01` | `4.84 / 206.6` | `13.82 / 72.4` | Single-branch ResNet-18 baseline |
| Ref | `02_Baseline_HRNet` | `18.058` | `865` | `77.34` | `11.69 / 85.5` | `29.02 / 34.5` | Dense 4-branch HRNetV2-W18 (62 edges) |
| `OD0` | `00_Ref_Exp32_Baseline` | `11.372` | `631` | `58.05` | `9.50 / 105.2` | `24.03 / 41.6` | Original `HRNetRepStarFast` (26 edges) |
| `OD1` | `01_OD1_ZeroEdge_Control` | `11.145` | `583` | `57.39` | `9.44 / 105.9` | `22.39 / 44.7` | Pure deletion of 16 intra-stage edges (control) |
| `OD2` | `02_OD2_ODBus_ChannelHub` | `11.079` | `585` | `57.31` | `9.58 / 104.4` | `24.79 / 40.3` | **Innovation A (`OD-Bus`)**: 0 Stage-3/4 pairwise edges + 2 shared latent channel buses |
| `OD3` | `03_OD3_ODMemory_EarlyExitP2` | `11.279` | `570` | `54.15` | `8.56 / 116.8` | `25.59 / 39.1` | **Innovation B (`OD-Memory`)**: Early-exit Stage-2 `P2` cache + spatial dual fetcher |
| `OD4` | `04_OD4_ODPruneRep_SparseGate` | `11.366` | `643` | `57.97` | `9.44 / 106.0` | `22.70 / 44.1` | **Innovation C (`OD-PruneRep`)**: Self-scoring L1-sparse edge gates + physical zero-edge deletion |
| `OD5` | `05_OD5_Unified_OD_HRNet` | `11.003` | `537` | `53.65` | `8.38 / 119.3` | `21.58 / 46.3` | **Combined `A + B` (`OD-HRNet`)**: Faster than `Exp32` on BOTH FP16 (`+13.4%`) & FP32 (`+11.3%`) |
| `OD6` | `06_OD6_Turbo_OD_HRNet` | `10.863` | `527` | `46.52` | `7.14 / 140.0` | `22.52 / 44.4` | **Ultra-Fast `A + B + LiteStage1`**: `10.86M / 46.52G`, `+33.1%` faster than `Exp32` & `+63.7%` faster than `HRNet` |

## Commands (Strictly 1 GPU = 1 Standalone Process, Zero DDP)
```bash
# 1. Unit tests & GPU verification
python -m unittest discover -s Exp32_OnDemand_Backbone/tests -v
CUDA_VISIBLE_DEVICES=0 python -u Exp32_OnDemand_Backbone/verify.py --exp all --device cuda:0 --imgsz 128 --backward

# 2A. Auto-queue all 6 experiments across idle GPUs (non-DDP: 1 GPU runs 1 standalone train.py)
python -u Exp32_OnDemand_Backbone/train_queue.py --gpus 0,1,2,3,4,5 --only all --execute

# 2B. Or launch any single experiment directly on 1 GPU
CUDA_VISIBLE_DEVICES=0 python -u Exp32_OnDemand_Backbone/train.py --exp OD5 --data dataset/DUT-Anti-UAV.yaml --device 0 --execute

# 3. Idle single-GPU unified 11-column evaluation
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 python -u Exp32_OnDemand_Backbone/eval_ondemand.py --dataset DUT-Anti-UAV --base-dir Final_Exp32_OnDemand_Backbone/DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --split test --imgsz 640 --batch 8 --force
```
