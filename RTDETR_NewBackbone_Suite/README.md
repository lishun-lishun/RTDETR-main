# RTDETR_NewBackbone_Suite (V2) — Pretrained-Continuity Lightweight Backbone Innovation Suite (Innovation 1)

Strictly non-invasive single-factor Backbone ablation suite (0 bytes modified in `ultralytics/` or historical directories). All 7 models mount onto the **exact same untouched RT-DETR Native Neck (`AIFI[1024, 8] + 4x RepC3(n=3)`) + `RTDETRDecoder` + Native `GIoU` Loss**, trained with the 100% locked `exp31_legacy` recipe (`epochs=150, patience=0, batch=8, imgsz=640, AdamW, lr0=0.0001, lrf=0.1, warmup_epochs=5.0, cos_lr=True, amp=True, mosaic=0.0, close_mosaic=0, mixup=0.0, copy_paste=0.0, seed=0, deterministic=False, pretrained=False`).

## 7 Controlled Experiments — Queue Execution Priority (`Final_NewBackbone_Imp1/DUT-Anti-UAV/`)
1. `04_Imp1V2A_PFWaveHRNet`: **Scheme V2-A (`PF-WaveHRNet`)** — Progressive Frequency-Folding & Activation-Covariance SVD High-Res Backbone
2. `05_Imp1V2B_BridgeHRNet`: **Scheme V2-B (`Bridge-HRNet`)** — First-Last Residual Manifold Bridging & Zero-Sum Sub-Pixel Phase Readout Backbone
3. `06_Imp1V2C_SCRHRNet`: **Scheme V2-C (`SCR-HRNet`)** — Identity-Centered Local Signal-to-Clutter Singularity Gated High-Res Backbone
4. `07_Imp1V2D_HomoStarHRNet`: **Scheme V2-D (`HomoStar-HRNet`)** — Pretrained-Homomorphic Dense Star-Hadamard Quadratic Subspace Backbone
5. `03_Ref_Exp32_NativeNeck`: `HRNetRepStarFast` mounted on the exact same Native Neck (`n=3, AIFI 1024`)
6. `01_Baseline_R18`: Official `RT-DETR-R18` (speed benchmark target — queued last)
7. `02_Baseline_HRNet`: Official `HRNetV2-W18` (accuracy benchmark target `~0.730+` — queued last)

## Commands
```bash
# 1. Generate configs & run full GPU Pretrained-Alignment + FP64 fuse + Params/GFLOPs + ckpt roundtrip + step-1 grad + speed verification
python -u RTDETR_NewBackbone_Suite/prepare_configs.py --smoke

# 2. Dry-run queue preview (04..07 prioritized first, 03 next, 01 & 02 deferred last)
python -u RTDETR_NewBackbone_Suite/train_queue.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --gpus 0,1,2,3,4,5,6,7 --defer-baselines

# 3a. Launch ONLY the 4 brand-new V2 backbones (4 GPUs)
mkdir -p Final_NewBackbone_Imp1/DUT-Anti-UAV && nohup env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 python -u RTDETR_NewBackbone_Suite/train_queue.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --gpus 0,1,2,3 --only 04_Imp1V2A_PFWaveHRNet,05_Imp1V2B_BridgeHRNet,06_Imp1V2C_SCRHRNet,07_Imp1V2D_HomoStarHRNet --execute > Final_NewBackbone_Imp1/DUT-Anti-UAV/_master_train.log 2>&1 </dev/null &

# 3b. Launch full queue (runs 04..07 + 03 first, then 01 & 02 last)
mkdir -p Final_NewBackbone_Imp1/DUT-Anti-UAV && nohup env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 python -u RTDETR_NewBackbone_Suite/train_queue.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --gpus 0,1,2,3,4,5,6,7 --defer-baselines --execute > Final_NewBackbone_Imp1/DUT-Anti-UAV/_master_train.log 2>&1 </dev/null &

# 4. Clean idle single-GPU evaluation (split=test, imgsz=640, batch=8)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 python -u RTDETR_NewBackbone_Suite/eval_backbones.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --split test --imgsz 640 --batch 8 --force
```
