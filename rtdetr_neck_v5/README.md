# Neck S–V 双骨干消融

## 四个实验各自检验什么

| 方案 | 改动和待检验的假设 |
| --- | --- |
| S | 保留 FPN 的 P3 融合深度和 128 个隐藏通道，将两个 P4 融合块缩至 96 个隐藏通道、P5 缩至 64 个，并减少重复层。检验把计算预算留给 P3 后能否保住 AP75。 |
| T | 每个融合块先做一次投影。256 个输出通道中的 96 个经过空间卷积和残差相加，160 个直接旁路，最后拼接。检验减少空间卷积后小目标边界信息能否通过旁路传递。 |
| U | 两个自顶向下融合块的 1×1 卷积在训练时增加和、差两个权重分量，分别学习两路特征的一致响应和分歧。额外权重初始为零，部署时并入原生卷积核。可直接检验仅改变训练参数化能否提高精度。 |
| V | 两个自底向上的 stride-2 卷积为每个输出通道学习四个采样位置的权重，在 3×3 核中的 2×2 区域重新分配系数，并保持该区域系数和。若 AP75 改善，可进一步在 Val 测量输入平移 1 像素时的框中心偏移。 |

S 的宽度和深度分配有特征金字塔缩放的先例，T 的通道分流也有 CSP 类先例。U 可与训练期重参数化对照。V 的四相权重训练后固定，已有 APS 方法则根据输入选择相位。这些差异用于设计消融，是否能形成论文贡献取决于对照实验。[EfficientDet](https://openaccess.thecvf.com/content_CVPR_2020/html/Tan_EfficientDet_Scalable_and_Efficient_Object_Detection_CVPR_2020_paper.html) · [CSPNet](https://openaccess.thecvf.com/content_CVPRW_2020/html/w28/Wang_CSPNet_A_New_Backbone_That_Can_Enhance_Learning_Capability_of_CVPRW_2020_paper.html) · [RepOptimizers](https://github.com/DingXiaoH/RepOptimizers) · [APS](https://openaccess.thecvf.com/content/CVPR2021/html/Chaman_Truly_Shift-Invariant_Convolutional_Neural_Networks_CVPR_2021_paper.html)

## 本地工程实测

RTX 5060 Ti，PyTorch 2.7.0+cu128，单类别。8 个模型均通过 640×640 前向、空 GT 和多 GT 合成批次 AMP 反传、融合后输出检查，以及模型与 EMA 的 Checkpoint 保存加载。三个 Decoder 输入为 80×80、40×40、20×20，输出为 [1,300,5]。FP64 比较在 192×192 输入的三个 Decoder 输入特征上进行，最大绝对误差低于 2e-10。在相同随机初始化和合成输入下，U、V 两种骨干的初始输出均与原生模型完全一致。所有正式 AP 与 RTX 4090 验收结果均待测。

| 方案 | R18 部署参数 M / GFLOPs | Imp1 部署参数 M / GFLOPs | R18 延迟比 FP16 b16 / FP32 b1 | Imp1 延迟比 FP16 b16 / FP32 b1 |
| --- | --- | --- | --- | --- |
| 原生 CCFM | 19.87 / 58.01 | 10.52 / 54.89 | 1 / 1 | 1 / 1 |
| S | 18.75 / 55.59 | 9.67 / 53.00 | 0.999 / 1.002 | 0.990 / 1.124 |
| T | 18.97 / 53.49 | 9.87 / 51.66 | 0.922 / 1.036 | 0.989 / 0.885 |
| U | 19.87 / 58.01 | 10.52 / 54.89 | 0.988 / 0.971 | 0.996 / 0.952 |
| V | 19.87 / 58.01 | 10.52 / 54.89 | 0.976 / 1.050 | 0.987 / 0.894 |

延迟比取四轮交替测速中每轮候选除以对应基线的中位数，小于 1 为更快。每轮 8 次推理，预热 3 次，FP16 b16 按每图耗时计。单轮比值、毫秒和 FPS 均保存在 `reports/neck_v5_bench_local.log`。本机 FP32 b1 波动较大，尤其不能用接近 1 的比值推断稳定收益。正式测时可在独占的目标 GPU 上运行以下命令。

```bash
CUDA_VISIBLE_DEVICES=0 python rtdetr_neck_v5/verify.py --bench
```

## Linux 单卡训练

从仓库根目录执行。每一行对应一个独立实验，可放在独立的 tmux 窗口中。卡号按服务器实际情况调整，同一行的两个卡号保持一致。环境变量在 Python 启动前设置可见卡，这个分支的 `select_device()` 随后会把 `--device` 的值写回该变量。每个进程使用其唯一可见的设备。

```bash
CUDA_VISIBLE_DEVICES=0 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckS_ScaleBudget --device 0 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=1 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckS_ScaleBudget --device 1 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=2 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckT_PackedSplit --device 2 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=3 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckT_PackedSplit --device 3 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=4 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckU_SumDiff --device 4 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=5 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckU_SumDiff --device 5 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=6 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckV_PhaseDown --device 6 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=7 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckV_PhaseDown --device 7 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
```

八组沿用训练套件在提交 `3ad6dd7` 中的配方。优化器为 AdamW，初始学习率为 0.0001，使用余弦调度和 `lrf=0.1`。其余关键配置为 `warmup_epochs=3.0`、`mosaic=1.0`、`close_mosaic=15`、`deterministic=True`、输入 640、单卡 batch 8 和 seed 0。结果目录为 `final_model/DUT-Anti-UAV/<模型名>/`。对照时先核对已有 R18 和 Imp1 的实际配置、验证集和轮数，再分别计算各自的 ΔAP50、ΔAP75 和 ΔAP50:95。

## 统一验证集评估

```bash
python RTDETR_Final_Paper_Suite/eval_final_suite_8gpu.py --gpus 0 --split val --datasets DUT-Anti-UAV --models R18_NeckS_ScaleBudget,Imp1_NeckS_ScaleBudget,R18_NeckT_PackedSplit,Imp1_NeckT_PackedSplit,R18_NeckU_SumDiff,Imp1_NeckU_SumDiff,R18_NeckV_PhaseDown,Imp1_NeckV_PhaseDown
```
