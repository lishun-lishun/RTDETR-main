# UAV_Q2_8Backbones_Suite: Eight CAS-Q2 Backbone Innovations for Real-Time Optical UAV Tiny-Object RT-DETR

## 1. Design Laws Derived From Empirical Benchmarks (`R18` / `HRNetV2-W18` / `Exp32` / `IDRealloc`)

1. **Law 1 - Eliminate Early `160x160 @ 256ch` Bottleneck Bloat & Cold-Start Lag**:
   - `HRNetV2-W18` and `Exp32` execute four `256ch` Bottlenecks at `160x160` (`Layer1`), consuming over 38% of backbone GPU time and blurring `6x6` tiny UAV targets (confirmed by `P1b_S2TrimOnly` gaining `+1.70% mAP75`).
   - Unpretrained scratch backbones suffer a 30-epoch cold-start lag under `mosaic=0.0, epochs=150, lr=1e-4`.
   - Solution: Inherit `hrnetv2_w18` pretrained `conv1 + conv2 + layer1.0 + transition1` (or subspace-projected filters in `Q6`), eliminating 75% of `Layer1` DRAM traffic while starting Epoch 0 in an aligned ImageNet feature basis.
2. **Law 2 - Collapse Fragmented Kernel Launches via Structural Reparameterization (`switch_to_deploy()`)**:
   - `HRNetV2-W18` (`865` modules) and `Exp32` (`619` modules) run 2x slower than `R18` (`295` modules) despite lower FLOPs because single-image GPU latency is dominated by CUDA kernel launch count.
   - Solution: All custom multi-branch blocks (`RepConv3x3`, `RepDoGConv5x5`, `RepHMSKDepthwise7x7`, `FusableConvBNAct`) fold algebraically into single `nn.Conv2d(bias=True)` kernels during standard `RTDETR("best.pt") -> model.fuse()`.
3. **Law 3 - Break HRNet/Exp32's Rank-36 `P3 (36ch)` Information Bottleneck**:
   - Compressing `160x160` sub-pixel details down into `36ch` before projecting `36ch -> 256ch` into RT-DETR's CCFM discards two-thirds of the sub-pixel phase subspace.
   - Solution: Output high-rank Tensor-Core-aligned `P3` (`64ch` or `72ch`) carrying lossless `160x160 (P2)` phase, frequency subbands, 2D isotropic clutter contrast, and sub-grid centroid moments directly into the untouched Native RT-DETR Neck (`AIFI=[1024, 8], RepC3 n=3`).

## 2. The Eight Backbone Architectures

| ID | Experiment Name | Core CAS-Q2 Methodological Innovation | Output Channels `[P3, P4, P5]` |
| --- | --- | --- | --- |
| Q1 | `01_Q1_SHFNet` | Star-Topology Global Latent Broadcast Hub (`O(B^2) -> O(B)` cross-scale exchange) + Polyphase `P2->P3` Exit | `[72, 96, 160]` |
| Q2 | `02_Q2_SPDWaveNet` | Orthonormal 2D Wavelet Frequency-Decoupled Routing (`LL` to semantics, Semantic-Gated `[LH, HL, HH]` at `P3`) | `[64, 128, 192]` |
| Q3 | `03_Q3_IsoDoGNet` | Algebraically Fusable `5x5` Difference-of-Gaussians (`RepDoGBlock`) + Orthogonal 1D-Clutter Canceller | `[64, 128, 192]` |
| Q4 | `04_Q4_RepHMSKNet` | 6-Branch Structural Large-Kernel (`7x7 + 5x5 + 3x3 + 1x7 + 7x1 + ID -> 7x7`) Full-Channel Context HR-Lite | `[64, 128, 192]` |
| Q5 | `05_Q5_AsymTDGNet` | Directed Acyclic Asymmetric Top-Down Semantic Spatial-Channel Guidance (0 redundant bottom-up trees) | `[64, 128, 192]` |
| Q6 | `06_Q6_DualMacroMicroNet` | Tensor-Core Macro-Semantic Stream (`64-128-192`) + Persistent `160x160` Sub-Pixel Micro-Ribbon (`32ch`) | `[64, 128, 192]` |
| Q7 | `07_Q7_SubGridCoordNet` | Analytical Sub-Grid Centroid Offset `(\mu_x, \mu_y)` & Second-Order Geometric Moment `(\mu_{xy}, \sigma)` Encoding | `[72, 112, 160]` |
| Q8 | `08_Q8_AeroApexNet` | Flagship Unified Backbone: Pretrained De-Bloat + Fusable `RepDoG/RepHMSK` + Global Latent Hub + Moment-Clutter `P3` | `[64, 128, 192]` |

## 3. Locked High-Precision Training Protocol (`ultralytics/cfg/anti_detr_default.yaml`)

All single-experiment and multi-GPU queue runs in `train_single_exp.py` and `train_queue.py` strictly lock the `anti_detr_default.yaml` pure-FP32 protocol:

- `epochs=150`, `patience=0`, `batch=8`, `imgsz=640`, `cache=False`, `workers=4`, `max_det=300`
- `amp=False` (pure FP32 training), `deterministic=True`, `seed=0`, `pretrained=False`
- `optimizer="AdamW"`, `lr0=0.0001`, `lrf=1.0`, `cos_lr=False` (constant `1e-4` learning rate)
- `momentum=0.9`, `weight_decay=0.0001`
- `warmup_epochs=2000` (2000 warmup iterations in this codebase), `warmup_momentum=0.8`, `warmup_bias_lr=0.0`
- `mosaic=0.0`, `close_mosaic=0`, `mixup=0.0`, `copy_paste=0.0`, `plots=True`
- Non-Ultralytics keys (`micro_batch`, `test_batch`) are excluded from `RTDETRTrainer(overrides=...)`.

## 4. Quick Start

```bash
# 1. Register & run full GPU smoke + fuse equivalence + latency benchmark
python UAV_Q2_8Backbones_Suite/install.py --apply
python UAV_Q2_8Backbones_Suite/prepare_configs.py --smoke --device cuda:0

# 2. Launch 8-GPU parallel non-DDP training (1 GPU = 1 standalone experiment, locked anti_detr_default recipe)
mkdir -p Final_UAV_Q2_8Backbones/DUT-Anti-UAV/_logs
nohup env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 \
  python -u UAV_Q2_8Backbones_Suite/train_queue.py \
  --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml \
  --gpus 0,1,2,3,4,5,6,7 --only all --execute \
  > Final_UAV_Q2_8Backbones/DUT-Anti-UAV/_logs/_master_queue.log 2>&1 </dev/null &

# 3. Unified single-GPU evaluation & paired FP16/FP32 CUDA-Event speed benchmark
CUDA_VISIBLE_DEVICES=0 python UAV_Q2_8Backbones_Suite/eval_8backbones.py
```
