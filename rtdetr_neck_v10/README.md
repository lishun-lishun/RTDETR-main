# RT-DETR Neck v10 · N13–N16

首轮优先比较 **N13_TopDownCDCOnly** 与 **N13_TopDownCDCPathDrop**。同一骨干上，再与原生 Neck 和已有的 Y（CoarsePathDrop）配对，就能分别估计自顶向下 CDC、粗路屏蔽及二者组合的影响。筛选看 DUT Val 的 AP50、AP75 和 AP50:95。

## 模型与对照

注册名使用 `R18_Neck` 或 `Imp1_Neck` 加下表后缀。两种骨干各有四个候选、两个对照。每份配置使用对应父模型的 AIFI、PAN 宽度、Decoder 和训练损失。[配置目录](configs/) · [模块实现](fusion.py)

| 模型后缀 | 改动 |
|---|---|
| `N13_TopDownCDCPathDrop` | 在两处自顶向下融合使用 N2 的 `CDCRepC3`。R18 是第 14、19 层，Imp1 是第 10、15 层。P4→P3 拼接沿用 Y 的按图粗路屏蔽（概率 0.15）。 |
| `N13_TopDownCDCOnly` | N13 的 CDC 单因素对照，P4→P3 使用原生拼接。 |
| `N14_GroupCoarseDrop` | 上采样后的 256 个粗路通道分成四组。每图每组独立以 0.15 概率屏蔽，保留组乘以 1/0.85。 |
| `N15_ConditionalPANGradient` | 同一张图只抽一次粗路掩码。P3 前向按 Y 融合，第一条 PAN 回传给 F3 的梯度在粗路被屏蔽时乘 0.5，在粗路保留时乘 1。下采样卷积参数及 Decoder 直接回到 F3 的梯度按原方式计算。 |
| `N15_FixedPANGradient` | N15 的平均系数对照。前向沿用同一粗路屏蔽，第一条 PAN 对所有样本使用 0.925，即 `0.15 × 0.5 + 0.85 × 1`。 |
| `N16_LowPassCoarseDrop` | 在原始 P4 网格上用 3×3 均值池化得到平滑分量 L，边界只平均有效像素。训练时传递 `(P4 − L) + gain × L`，gain 按图取 0 或 1/0.85，然后做最近邻上采样。评估时直接上采样 P4。 |

N13 的 CDC 分支在部署时折叠进 3×3 卷积。N14–N16 在评估模式下执行原生的上采样、拼接、卷积运算。R18 和 Imp1 的同种子初始化、部署等价性和特征图形状可用仓库的验证脚本检查。[原始 CDC 实现](../rtdetr_neck_v7/neck_n2_cdc_rep.py) · [Y 的实现](../rtdetr_neck_v6/neck_yz.py)

## 工程验证

从仓库根目录运行。第一条覆盖两种骨干的 12 份配置。第二条单查 R18 的条件梯度路径。

```bash
python rtdetr_neck_v10/verify.py
python rtdetr_neck_v10/verify.py --backbone r18 --variant n15
```

验证内容包括模型共享参数的逐项初值、300 个查询的输出、640 输入的 P3/P4/P5 形状、每图每组掩码和 PAN 输入梯度、FP64 融合、真实检测损失在空标注及混合标注批次的反传，以及 EMA 和模型保存重载。有 CUDA 时还会运行 FP16 AMP。N13 的两个配置另用两步 AdamW 确认零初始化的差分分支开始学习。结构测试用合成输入构图，Imp1 的正式配置沿用父模型的 HRNet 初始化设置。

2026-12-03 在 RTX 5060 Ti 和 PyTorch 2.7.0+cu128 上的核验结果如下。部署参数和 640 输入的 GFLOPs 均与同一脚本测得的各自父模型一致。误差取六份配置中，融合前后送入 Decoder 的三尺度特征的最大绝对差。

| 骨干 | 通过的配置 | 部署参数 | GFLOPs | FP64 最大绝对差 |
|---|---:|---:|---:|---:|
| R18 | 6/6 | 19,873,044 | 58.013 | 2.00 × 10⁻¹⁵ |
| Imp1 | 6/6 | 10,519,377 | 54.891 | 7.55 × 10⁻¹¹ |

12 个注册名均已核对 E0 默认训练参数和 seed 0、2 的输出目录。另用 4 张合成训练图、2 张合成验证图从正式训练入口跑通了 R18 的 N15，保存了 `best.pt`、`last.pt` 并从 `best.pt` 重新推理。本地 PyTorch 对原生 Decoder 的 CUDA `grid_sample` 反传给出了非确定性提示。DUT 的三项 AP 需使用正式训练权重测量。

## Linux 单卡训练

在仓库根目录选一行执行，修改开头的 `g=0` 可选物理卡号。命令使用 640 输入、150 轮、单卡 batch 8、seed 0 和统一套件的 AdamW 配方。移除 `--execute` 可预览配置。输出在 `final_model/DUT-Anti-UAV/<模型名>/`，本系列使用非零种子时目录名会追加 `_seedN`。[训练入口](../RTDETR_Final_Paper_Suite/train_final_suite.py)

### R18

```bash
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckN13_TopDownCDCOnly --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckN13_TopDownCDCPathDrop --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckN14_GroupCoarseDrop --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckN15_ConditionalPANGradient --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckN15_FixedPANGradient --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckN16_LowPassCoarseDrop --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
```

### Imp1

```bash
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckN13_TopDownCDCOnly --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckN13_TopDownCDCPathDrop --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckN14_GroupCoarseDrop --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckN15_ConditionalPANGradient --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckN15_FixedPANGradient --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckN16_LowPassCoarseDrop --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
```

## 验证集比较

首轮可复用同协议、同种子的 R18 和 Y 权重。以下命令按实际输出目录选择 `best.pt`。使用其他种子时，`--models` 传入对应目录全名。评测器独立解析数据目录，请核对实际 Val 划分与训练时一致。[统一评测入口](../RTDETR_Final_Paper_Suite/eval_final_suite_8gpu.py)

```bash
python RTDETR_Final_Paper_Suite/eval_final_suite_8gpu.py --gpus 0 --datasets DUT-Anti-UAV --split val --models Baseline_R18,R18_NeckY_CoarsePathDrop,R18_NeckN13_TopDownCDCOnly,R18_NeckN13_TopDownCDCPathDrop
```
