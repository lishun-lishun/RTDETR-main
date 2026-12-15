# SGP_DETR_Suite: Sub-Grid Phase- & Geometry-Consistent Real-Time DETR

Non-invasive experimental suite implementing three coupled innovations for tiny-UAV detection against cluttered backgrounds:
1. **Innovation 1 (`HRPCBackbone`, `backbone.py`)**: Homomorphic Retro-Refocusing (`P4 -> P2` zero-init bilinear gate scaled prior to upsampling) + Collapsible Zero-Phase Polyphase & Surround-Clamp Readout (`k=4, s=2, p=1` deploy fold) + zero-phase Haar `2x2 s=2` `down_34` + `P5` 256ch trimming (`100%` ImageNet-1K `resnet18d` compatible).
2. **Innovation 2 (`DPADNeck`, `neck.py`)**: Pre-upsample 128ch compact projection + Zero-`3x3` phase-protected `f3_geo` stream + 2nd-order anisotropic Wiener-Mach deconvolution `f3_ctx` stream (deploy-folded to `3x3`) + Readout-PAN isolation.
3. **Innovation 3 (`BSDDecoder` + `UDBRCriterion`, `decoder.py` & `criterion.py`)**: Nyquist micro-anchor calibration (`0.025`, `eps=1e-3`), 4 semantic + 4 cardinal boundary-straddling signed-differential attention heads (single fused `query_proj` + single `multi_scale_deformable_attn_pytorch` call + inference-only TorchScript grid/box helpers), scale-equivariant log-box update, and center-aligned orthogonal de-biased box regression (`UDBR-Loss`).

## Verified Complexity & Paired GPU Latency Gate (`RTX 5060 Ti 8GB`, `imgsz=640`)
From `Final_SGP_DETR/_gate/gate_summary.tsv` (`--only main8`, `PyTorch 2.7.0+cu128`, `torch.utils.flop_counter`, deploy-fused + paired `A/B` CUDA Event median over 4 rounds × 30 iters; mechanism controls `C1..C6` archived in `Final_SGP_DETR/_gate/gate_summary_all14.tsv`):

| Model | Deploy Params | GFLOPs | FP32 / FP16 Size (MB) | Fuse Feat / Pred Max Err | FP16 b16 Latency (FPS) | FP16 b16 vs Paired R18 | FP32 b1 Latency (FPS) | FP32 b1 vs Paired R18 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M000_Baseline_R18` | 19.873M | 58.01 | 79.50 / 39.75 | 1.56e-6 / 2.38e-7 | 4.239ms (235.91) | 1.000x | 26.667ms (37.50) | 1.000x |
| `M100_HRPC` | 14.122M | 55.34 | 56.49 / 28.25 | 1.43e-6 / 1.49e-7 | 4.286ms (233.34) | 1.008x | 26.082ms (38.34) | 0.989x |
| `M010_DPAD` | 17.955M | 50.42 | 71.82 / 35.91 | 1.52e-6 / 1.49e-7 | 3.944ms (253.58) | 0.929x | 25.486ms (39.24) | 0.975x |
| `M001_BSD_UDBR` | 19.874M | 58.02 | 79.50 / 39.75 | 1.56e-6 / 1.79e-7 | 4.271ms (234.12) | 1.009x | 27.313ms (36.61) | 1.045x |
| `M110_HRPC_DPAD` | 12.203M | 47.75 | 48.82 / 24.41 | 2.55e-6 / 2.38e-7 | 3.987ms (250.85) | 0.937x | 25.924ms (38.57) | 0.996x |
| `M101_HRPC_BSD_UDBR` | 14.123M | 55.34 | 56.50 / 28.25 | 1.43e-6 / 1.79e-7 | 4.350ms (229.91) | 1.028x | 28.727ms (34.81) | 1.111x |
| `M011_DPAD_BSD_UDBR` | 17.956M | 50.43 | 71.83 / 35.91 | 1.52e-6 / 2.38e-7 | 4.026ms (248.36) | 0.949x | 27.815ms (35.95) | 1.031x |
| `M111_SGP_DETR` | **12.204M** | **47.75** | **48.82 / 24.41** | 2.55e-6 / 1.79e-7 | **4.043ms (247.37)** | **0.955x** | **26.824ms (37.28)** | **1.015x** |

## Quick Verification (Local / Server)
```bash
# 1. Install or check reversible hooks in ultralytics/nn/tasks.py (idempotent)
python SGP_DETR_Suite/install.py --apply
python SGP_DETR_Suite/install.py --check

# 2. Run unit tests & mathematical theorem verifications (6/6 tests)
python -m unittest SGP_DETR_Suite/tests/test_sgp_suite.py -v

# 3. Zero-training GPU paired speed & FLOPs gate (8 main factorial configs vs R18)
python -u -m SGP_DETR_Suite.speed_gate --only main8 --device 0 --warmup 15 --iters 30 --rounds 4 --max-ratio 1.05
```

## 8×RTX 4090 Training Queue (Dry-run by default; append `--execute` to run)
```bash
# Track-B (Primary): Official ImageNet-1K resnet18d backbone pretraining (200 epochs)
GPUS=0,1,2,3,4,5,6,7 ONLY=main8 TRACK=imagenet DATASET=DUT-Anti-UAV DATA=dataset/DUT-Anti-UAV.yaml EPOCHS=200 bash SGP_DETR_Suite/launch_8gpu.sh --execute

# Track-A (Robustness): 100% From-Scratch FP32 anti_detr_default protocol (200 epochs)
GPUS=0,1,2,3,4,5,6,7 ONLY=main8 TRACK=scratch DATASET=DUT-Anti-UAV DATA=dataset/DUT-Anti-UAV.yaml EPOCHS=200 bash SGP_DETR_Suite/launch_8gpu.sh --execute

# Mechanism-falsification controls (C1..C6)
GPUS=0,1,2,3,4,5 ONLY=controls TRACK=imagenet DATASET=DUT-Anti-UAV DATA=dataset/DUT-Anti-UAV.yaml EPOCHS=200 bash SGP_DETR_Suite/launch_8gpu.sh --execute
```

## Validation Selection, Frozen Test & Geometry Diagnostics
```bash
# Select best model cleanly on validation split + compute Yates 2x2x2 factorial effects
python -u -m SGP_DETR_Suite.evaluate --only main8 --track imagenet --dataset DUT-Anti-UAV --split val --device 0

# Frozen test evaluation (explicitly guarded by --confirm-frozen-test)
python -u -m SGP_DETR_Suite.evaluate --only main8 --track imagenet --dataset DUT-Anti-UAV --split test --confirm-frozen-test --device 0

# Cross-dataset transfer evaluation on Det-Fly / NPS-Drones / TIB-Net
python -u -m SGP_DETR_Suite.evaluate --weights Final_SGP_DETR/imagenet/DUT-Anti-UAV/M111_SGP_DETR/weights/best.pt --name M111_SGP_DETR --track imagenet --dataset Det-Fly --data dataset/Det-Fly.yaml --split test --confirm-frozen-test --device 0

# Geometric error buckets (<8, [8,16), [16,32), >=32), Oracle decomposition & layer-wise IoU
python -u -m SGP_DETR_Suite.diagnose_geometry --weights Final_SGP_DETR/imagenet/DUT-Anti-UAV/M111_SGP_DETR/weights/best.pt --data dataset/DUT-Anti-UAV.yaml --split val --device 0
```
