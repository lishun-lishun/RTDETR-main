# Exp32 Original 8-Experiment Ablation Suite (DUT-Anti-UAV)

## 1. 8 组实验清单（100% 锁定原始 Exp32 `exp31_legacy` 配方）
1. `01_Baseline_R18`：RT-DETR-R18 官方基线（原生 Neck + 原生 GIoU）
2. `02_Baseline_HRNet`：HRNetV2-W18 + 原生 Neck + 原生 GIoU
3. `03_Imp1_Exp32_Backbone`：HRNetRepStarFast + 原生 Neck + 原生 GIoU
4. `04_Imp2_HRNet_HiLoHaar`：HRNetV2-W18 + HiLoLinearAIFI & Haar PAN + 原生 GIoU
5. `05_Imp3_HRNet_InnerNWD`：HRNetV2-W18 + 原生 Neck + Inner-GIoU + NWD (`1.25, 0.05, 0.25`)
6. `06_Imp1_Imp2_Exp32_HiLoHaar`：HRNetRepStarFast + HiLoLinearAIFI & Haar PAN + 原生 GIoU
7. `07_Imp1_Imp3_Exp32_InnerNWD`：HRNetRepStarFast + 原生 Neck + Inner-GIoU + NWD (`1.25, 0.05, 0.25`)
8. `08_Full_Exp32_All`：HRNetRepStarFast + HiLoLinearAIFI & Haar PAN + Inner-GIoU + NWD（完整原始 Exp32）

## 2. 运行步骤（在仓库根目录执行）
```bash
# 第一步：生成 8 份 YAML 并运行前向 + fuse() + Params/GFLOPs + Inner-GIoU+NWD 损失与反向传播强校验
python -u Exp32_Original_8Exp_Suite/prepare_configs.py --smoke

# 第二步：Dry-run 预览多卡队列命令
python -u Exp32_Original_8Exp_Suite/train_8exp_queue.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --gpus 0,1,2,3

# 第三步：后台启动多卡动态队列训练（全部跑满 150 轮，输出统一保存在 Final_Exp32_Original_Ablation/DUT-Anti-UAV/）
mkdir -p Final_Exp32_Original_Ablation/DUT-Anti-UAV && nohup env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 python -u Exp32_Original_8Exp_Suite/train_8exp_queue.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --gpus 0,1,2,3 --execute > Final_Exp32_Original_Ablation/DUT-Anti-UAV/_master_train.log 2>&1 </dev/null &

# 第四步：8 组全部跑满 150 轮后，在空闲单卡上统一评测（split=test, imgsz=640, batch=8）
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 python -u Exp32_Original_8Exp_Suite/eval_8exp.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --split test --imgsz 640 --batch 8 --force
```
