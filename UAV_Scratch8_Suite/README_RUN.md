# UAV_Scratch8_Suite: 8-Experiment Pure From-Scratch Tiny-UAV Backbone Suite

## 1. Zero-Pretraining Fair Protocol (`ultralytics/cfg/anti_detr_default.yaml`)

- **100% Pure From Scratch (`pretrained=False`)**: Zero ImageNet / COCO / timm / torchvision / HRNet pretrained weights anywhere in the codebase.
- **100% Identical Native RT-DETR Neck & Decoder**: `AIFI [1024, 8]` + `RepC3 [256, 0.5] x3` + 3-scale `RTDETRDecoder [nc, 256, 300, 4, 8, 3]` (`[P3/8, P4/16, P5/32]`, 8,400 tokens @ 640x640, zero P2 head).
- **Locked Pure-FP32 Recipe**: `epochs=150, patience=0, batch=8, imgsz=640, cache=False, workers=4, AdamW, lr0=0.0001, lrf=1.0, momentum=0.9, weight_decay=0.0001, warmup_epochs=2000, warmup_momentum=0.8, warmup_bias_lr=0.0, cos_lr=False, amp=False, mosaic=0.0, close_mosaic=0, max_det=300, deterministic=True, seed=0`.

## 2. The 8 Experiments (1 Primary Baseline + 7 Original Scratch Backbones)

1. `00_Baseline_R18`: Vanilla RT-DETR-R18 (Scratch Primary Baseline)
2. `01_SRDNet`: Inverted-Capacity Reparameterized & Foveated Polyphase Pyramid (`[112, 160, 224]`)
3. `02_DoGCSCNet`: Physics-Informed Fusable `5x5` DoG & 2D Orthogonal Strip Clutter-Cancelling Backbone
4. `03_DenseAggUAVNet`: Variance-Normalized (`1/sqrt(K+1)`) One-Shot Dense Gradient-Highway Backbone
5. `04_WPDNet`: Zero-Loss `PixelUnshuffle` + Orthonormal Wavelet `LL/HF` Phase-Decoupled Backbone
6. `05_AsymCoupledNet`: Asymmetric Wide-Semantic Leader Rail + Persistent `160x160` Sub-Grid Moment Follower Rail
7. `06_OrthoStarNet`: Orthogonal-Isometric Dense Quadratic Star-Subspace Matched-Filter Backbone
8. `07_CFARContextNet`: Multi-Scale Axial `5x5` Context RepBlock + Differentiable Annular-CFAR Contrast Backbone

## 3. Server Commands (`4090-63`)

```bash
# 1. Pull, register, and generate configs
cd /home/aigc/disk1/LiShun/muchuan/RTDETR-main
git pull origin codex/uav-research-integration
python UAV_Scratch8_Suite/install.py --apply
python UAV_Scratch8_Suite/prepare_configs.py

# 2. Optional 2-minute zero-training speed & FLOPs gate on an idle 4090
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 python -u UAV_Scratch8_Suite/speed_gate.py \
  --imgsz 640 --nc 1 --repeat 3 --min-params 9.0 --max-params 13.0 --max-gflops 48.0 --max-lat-ratio 1.05

# 3. Launch all 8 experiments across 8 GPUs (1 GPU = 1 standalone non-DDP model)
mkdir -p Final_UAV_Scratch8/DUT-Anti-UAV/_logs
nohup env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -u UAV_Scratch8_Suite/train_queue.py \
  --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml \
  --gpus 0,1,2,3,4,5,6,7 --only all --force-restart --execute \
  > Final_UAV_Scratch8/DUT-Anti-UAV/_logs/_master_queue.log 2>&1 </dev/null &

# 4. Unified single-GPU evaluation after training completes
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 python -u UAV_Scratch8_Suite/eval_8exps.py \
  --project Final_UAV_Scratch8/DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml \
  --split test --imgsz 640 --batch 8 --repeat 3 --min-epochs 50
```
