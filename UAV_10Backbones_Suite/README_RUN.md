# UAV_10Backbones_Suite — 12 组同配方反无人机骨干实验套件

所有 12 组实验（`00_Baseline_R18`、`00_Baseline_HRNet` + `01_S1` ~ `10_B10`）严格锁定 **`0.707` 版纯 FP32 配方**（`ultralytics/cfg/anti_detr_default.yaml`：`amp=False, cos_lr=False, lrf=1.0, warmup_epochs=2000, deterministic=True, seed=0, epochs=150, batch=8, workers=4, max_det=300, mosaic=0.0`），且 **Neck（原生 `AIFI=1024, RepC3=3`）与 Decoder 100% 一致**。

## 1. 解压与安装（幂等）

```bash
cd /home/aigc/disk1/LiShun/muchuan/RTDETR-main
unzip -o UAV_10Backbones_Suite.zip
python UAV_10Backbones_Suite/install.py --apply
python UAV_10Backbones_Suite/prepare_configs.py
```

## 2. 第一步：3 分钟零训练 4090 速度与算力门禁（强烈建议先跑）

```bash
cd /home/aigc/disk1/LiShun/muchuan/RTDETR-main && \
CUDA_VISIBLE_DEVICES=6 PYTHONUNBUFFERED=1 python -u UAV_10Backbones_Suite/speed_gate.py \
  --imgsz 640 --nc 1 --repeat 3 --max-gflops 48.0 --max-lat-ratio 1.05
```

## 3. 第二步：8 卡并行训练全部 12 组实验（非 DDP，一卡一模型）

```bash
cd /home/aigc/disk1/LiShun/muchuan/RTDETR-main && \
mkdir -p Final_UAV_10Backbones/DUT-Anti-UAV/_logs && \
nohup env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 \
  python -u UAV_10Backbones_Suite/train_queue.py \
  --dataset DUT-Anti-UAV \
  --data dataset/DUT-Anti-UAV.yaml \
  --gpus 0,1,2,3,4,5,6,7 \
  --only all \
  --force-restart \
  --execute \
  > Final_UAV_10Backbones/DUT-Anti-UAV/_logs/_master_queue.log 2>&1 </dev/null &
```

> - 若只想先跑 5 组核心对照（`R18 + HRNet + S1 + S2 + S3`），把 `--only all` 换成 `--only s_group`。
> - 若中途中断需要断点续训，**去掉 `--force-restart`** 重跑同一条命令即可自动续训并跳过已完成 150 轮的模型。

## 4. 第三步：单空闲卡统一评测 12 组实验

```bash
cd /home/aigc/disk1/LiShun/muchuan/RTDETR-main && \
CUDA_VISIBLE_DEVICES=6 PYTHONUNBUFFERED=1 python -u UAV_10Backbones_Suite/eval_12exps.py \
  --project Final_UAV_10Backbones/DUT-Anti-UAV \
  --data dataset/DUT-Anti-UAV.yaml \
  --split test --imgsz 640 --batch 8 --repeat 3 --min-epochs 50
```
