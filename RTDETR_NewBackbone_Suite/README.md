# RTDETR_NewBackbone_Suite — Single-Factor Lightweight Backbone Innovation Suite (Innovation 1)

Strictly non-invasive single-factor Backbone ablation suite (0 bytes modified in `ultralytics/` or historical directories). All 7 models mount onto the **exact same untouched RT-DETR Native Neck (`AIFI[1024, 8] + 4x RepC3(n=3)`) + `RTDETRDecoder` + Native `GIoU` Loss**, trained with the 100% locked `exp31_legacy` recipe (`epochs=150, patience=0, batch=8, imgsz=640, AdamW, lr0=0.0001, lrf=0.1, warmup_epochs=5.0, cos_lr=True, amp=True, mosaic=0.0, close_mosaic=0, mixup=0.0, copy_paste=0.0, seed=0, deterministic=False, pretrained=False`).

## 7 Controlled Experiments — Queue Execution Order (`Final_NewBackbone_Imp1/DUT-Anti-UAV/`)
1. `03_Ref_Exp32_NativeNeck`: `HRNetRepStarFast` mounted on the exact same Native Neck (`n=3, AIFI 1024`)
2. `04_Imp1A_WaveHRRepNet`: **Scheme A (`WaveHR-RepNet`)** — Orthogonal Wavelet-Folded & Asymmetric-Strip Reparameterized High-Res Backbone
3. `05_Imp1B_LiteHRDualNet`: **Scheme B (`LiteHR-DualNet`)** — Stage-1 Collapsed Coupled Dual-Resolution Parallel Exchange Backbone
4. `06_Imp1C_LCHPNet`: **Scheme C (`LCHP-Net`)** — Local-Contrast Singularity & Large-Kernel Clutter-Gated High-Res Pyramid
5. `07_Imp1D_FreqStarHRNet`: **Scheme D (`FreqStar-HRNet`)** — Frequency-Folded Star-Hadamard Quadratic Subspace High-Res Backbone
6. `01_Baseline_R18`: Official `RT-DETR-R18` (speed benchmark target — queued last)
7. `02_Baseline_HRNet`: Official `HRNetV2-W18` (accuracy benchmark target `~0.730+` — queued last)

## Commands
```bash
# 1. Generate configs & run full GPU forward + FP64 fuse + Params/GFLOPs + ckpt roundtrip + backward + speed verification
python -u RTDETR_NewBackbone_Suite/prepare_configs.py --smoke

# 2. Dry-run 8-GPU queue preview
python -u RTDETR_NewBackbone_Suite/train_queue.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --gpus 0,1,2,3,4,5,6,7

# 3. Launch parallel training queue (03..07 prioritized first, 01_Baseline_R18 & 02_Baseline_HRNet queued last; add --defer-baselines to wait for 03..07 to finish before starting 01 & 02)
mkdir -p Final_NewBackbone_Imp1/DUT-Anti-UAV && nohup env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 python -u RTDETR_NewBackbone_Suite/train_queue.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --gpus 0,1,2,3,4,5,6,7 --execute > Final_NewBackbone_Imp1/DUT-Anti-UAV/_master_train.log 2>&1 </dev/null &

# 4. Clean idle single-GPU evaluation (split=test, imgsz=640, batch=8)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 python -u RTDETR_NewBackbone_Suite/eval_backbones.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --split test --imgsz 640 --batch 8 --force
```
