# R18_IDRealloc_Suite (V2 Priority & Quantitative Diagnostic) 运行指南

## 1. 解压、安装并生成全部 16 套实验配置（4090-63）
```bash
cd /home/aigc/disk1/LiShun/muchuan/RTDETR-main
unzip -o R18_IDRealloc_V2_Priority_Package.zip
python R18_IDRealloc_Suite/install.py --apply
python R18_IDRealloc_Suite/prepare_configs.py
```

## 2. 【第一步 · 30 秒免训练】优先级 #4 定量诊断（实测原 R18 各层有效秩、通道冗余度与微小目标存活率）
```bash
CUDA_VISIBLE_DEVICES=0 python R18_IDRealloc_Suite/diagnose_r18_info_density.py \
  --weights Final_Exp32_Original_Ablation/DUT-Anti-UAV/01_Baseline_R18/weights/best.pt \
  --data dataset/DUT-Anti-UAV.yaml --split val --max-images 200 --device 0
```

## 3. 秒级校验全部 16 套配置的部署态 Params/GFLOPs 与 fuse 数值等价性
```bash
CUDA_VISIBLE_DEVICES=0 python R18_IDRealloc_Suite/train_single_exp.py --check-all
```

## 4. 严格单变量优先级验证（每组相对 01_Baseline_R18 仅改动 1 个变量）
```bash
# 按优先级一键跑完 7 组严格单变量对照（P1a, P1b, P2a, P2b, P3a, P3b, P5）：
CUDA_VISIBLE_DEVICES=0 python R18_IDRealloc_Suite/train_queue.py --only priority --device 0

# 或先跑最关键的 2 组组合候选（C1_256 + C2_384，含目标-背景判别 IsoCSLC）：
CUDA_VISIBLE_DEVICES=0 python R18_IDRealloc_Suite/train_queue.py --only combo --device 0
```

## 5. 标准测试集评估（自动扫描所有已训好的权重）
```bash
CUDA_VISIBLE_DEVICES=0 python R18_IDRealloc_Suite/eval_id_realloc.py --device 0
```
