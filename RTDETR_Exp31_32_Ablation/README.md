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

## 2. 统一锁定的训练超参（默认 `--recipe base_r18`，100% 对齐 `Base_R18`）

- `batch=8`（硬件安全锁死，严禁 `batch=16`）
- `epochs=150`, `patience=0`, `imgsz=640`, `workers=8`
- `optimizer=AdamW`, `lr0=0.0001`, `lrf=0.1`, `momentum=0.9`, `weight_decay=0.0001`, `warmup_epochs=3.0`, `cos_lr=True`, `amp=True`
- 精度提升增强全开：`mosaic=1.0`, `close_mosaic=15`, `mixup=0.0`, `copy_paste=0.0`
- 可复现性锁死：`seed=0`, `deterministic=True`, `pretrained=False`
- *(可选：传入 `--recipe exp31_legacy` 可切换为当年 `train_exp28_plus.py` 的 `mosaic=0.0, close_mosaic=0, warmup_epochs=5.0, deterministic=False` 口径。)*
