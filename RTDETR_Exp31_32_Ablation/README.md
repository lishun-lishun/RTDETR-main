# RTDETR_Exp31_32_Ablation: Exp31 & Exp32 严格同口径 8 实验复现与单因素消融套件

输出根目录固定为：`runs/repro_exp31_32_8exp/<DATASET>/`（完全独立，不修改 `final_model/` 与 `Final_zuhe_data/`）。

## 1. 8 个受控实验矩阵

| 编号与名称 | 配置文件 | Backbone | Neck | Loss |
| :--- | :--- | :--- | :--- | :--- |
| `01_Baseline_R18` | `configs/01_baseline_r18.yaml` | ResNet-18 | 原版 CCFM (`AIFI[1024,8]`, `n=3`) | 原版 GIoU + L1 |
| `02_Baseline_HRNet` | `configs/02_baseline_hrnet.yaml` | `BaseHRNetV2W18` | 原版 CCFM (`AIFI[1024,8]`, `n=3`) | 原版 GIoU + L1 |
| `03_Imp1_Exp31_HRNetStarFast` | `configs/03_imp1_exp31_hrnetstarfast.yaml` | `HRNetStarFast` | 原版 CCFM (`AIFI[512,8]`, `n=2`) | 原版 GIoU + L1 |
| `04_Imp1_Exp32_HRNetRepStarFast` | `configs/04_imp1_exp32_hrnetrepstarfast.yaml` | `HRNetRepStarFast` (`RepStarFastBlock`) | 原版 CCFM (`AIFI[512,8]`, `n=2`) | 原版 GIoU + L1 |
| `05_Imp2_Neck_HiLoHaar` | `configs/05_imp2_neck_hilohaar.yaml` | ResNet-18 | `HiLoLinearAIFI[512,4] + HaarDownsample` | 原版 GIoU + L1 |
| `06_Imp3_Loss_InnerNWD` | `configs/06_imp3_loss_innernwd.yaml` *(与 01 同图)* | ResNet-18 | 原版 CCFM (`AIFI[1024,8]`, `n=3`) | `InnerNWD(1.25, 0.05, 0.25)` |
| `07_Exp31_Full` | `configs/07_exp31_full.yaml` | `HRNetStarFast` | `HiLoLinearAIFI[512,4] + HaarDownsample` | `InnerNWD(1.25, 0.05, 0.25)` |
| `08_Exp32_Full` | `configs/08_exp32_full.yaml` | `HRNetRepStarFast` (`RepStarFastBlock`) | `HiLoLinearAIFI[512,4] + HaarDownsample` | `InnerNWD(1.25, 0.05, 0.25)` |

> 注：`01_baseline_r18.yaml` 与 `06_imp3_loss_innernwd.yaml` 共享完全一致的网络计算图，仅训练期回归损失不同；`04` 与 `08` 中的 `RepStarFastBlock` 在 `model.fuse()` 时无损折叠为 `StarFastBlock`，部署层数与参数量分别严格等于 `03` 与 `07`。

## 2. Exp31 / Exp32 原版训练配方

默认 `--recipe exp31_legacy` 使用 `train_exp28_plus.py` 的配方。正式实验是 150 轮、640 输入、batch 8、workers 8，使用 AdamW、余弦调度和 AMP，`lr0=0.0001`、`lrf=0.1`、`momentum=0.9`、`weight_decay=0.0001`。

- `warmup_epochs=5.0`、`mosaic=0.0`、`close_mosaic=0`、`mixup=0.0`、`seed=0`、`deterministic=False`、`pretrained=False`。
- 06、07、08 在各自子进程注入 `InnerNWD(1.25, 0.05, 0.25)`。
- HRNet 的 ImageNet 初始化由模型 YAML 启用。启动器解析并记录 `RTHRNET_PRETRAINED` 的绝对路径，02 会检查权重键和张量形状。
- `--recipe base_r18` 仍可复现 E0_seed0 的训练配方，建议为该配方指定独立的 `--out-root`。

## 3. 干净重跑

在仓库根目录执行。首次重跑使用 `--backup-mosaic1 --no-resume`，已有输出会重命名为 `runs/repro_exp31_32_8exp_mosaic1_bak`。如果目标备份已存在，启动器报错并保留两个目录。

```bash
mkdir -p runs && nohup python -u RTDETR_Exp31_32_Ablation/train_8exp.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --recipe exp31_legacy --gpus 0,1,2,3 --backup-mosaic1 --no-resume --execute > runs/repro_exp31_32_8exp_legacy_master.log 2>&1 &
```

只有一张空闲卡时，把 `--gpus 0,1,2,3` 改成 `--gpus 0`，同一张卡会依次训练 8 项。续训这轮实验时去掉 `--backup-mosaic1 --no-resume`。8 项全部完成后运行测试集评测。

```bash
CUDA_VISIBLE_DEVICES=0 python -u RTDETR_Exp31_32_Ablation/eval_8exp.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --out-root runs/repro_exp31_32_8exp --split test --device 0
```
