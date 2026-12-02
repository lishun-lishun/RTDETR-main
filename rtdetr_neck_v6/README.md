# 四个基于 DUT 验证结果的 Neck 消融

在 DUT 验证集的 1,712 张短边小于 16 像素的单目标图中，E0 有 1,243 张在 300 个最终预测中出现 IoU≥0.75 的框，其中 1,215 张最高分框达标。Q 为 1,266 / 1,232，R 为 1,268 / 1,214。R 已能生成更多合格框，但新增的覆盖几乎没有体现在最高分预测上。这支持分别检验细尺度特征的定位能力和跨尺度融合对评分的影响。完整的同权重旁路对照见[O–R 审查](../reports/neck_v4_dut_diagnosis.md)。

| 方案 | 每次训练只改变一处 | 用 Val 区分有效与无效 |
|---|---|---|
| W · PANGradient | 第一次 PAN 下采样的前向值与原卷积一致。反传时，沿此路从 P4/P5 回到 F3 的梯度乘 0.5，卷积自身参数梯度及直接从 Decoder 回到 F3 的路径正常。 | 验证粗尺度梯度干扰是否限制了 P3。如果小框最高分命中率和整体 AP75 都未改善，梯度干扰假设缺少支持。 |
| X · CentroidShift | 只在最终 P3 融合块的第一个 3×3 卷积中，为每个输出通道学习横纵两个值，将相反符号的系数加到中心两侧。每个输入/输出通道对的核系数和保持不变，两个方向的一阶矩可变，部署时折入原核。 | 检查短边 <16 px 的 IoU≥0.85 候选覆盖和最高分命中能否同步改善。核的一阶矩变化与最终框中心移动没有直接的一一对应。 |
| Y · CoarsePathDrop | P4→P3 的顶向下融合在训练时按图片以 0.15 的概率屏蔽整条粗尺度输入，保留时按 1/0.85 缩放。局部 P3 始终保留，推理执行普通通道拼接。 | 比较有合格候选、但最高分预测不达标的图像数，同时检查较大目标的 Recall 和 AP。如果候选覆盖下降，则正则化可能过强。 |
| Z · DirectP5 | Decoder 的 P3、P4 仍取融合输出，P5 直接取 AIFI 后的横向投影。删除通向最终 P5 的下采样、拼接和 RepC3。 | 测量减少一次融合能节省多少时间，并检查较大目标 AP 和 Recall。若速度提升伴随明显的精度损失，作为速度对照存档。 |

W 和 Y 是两种不同的训练干预，一个改变返回细尺度的梯度，另一个改变训练样本可见的粗尺度输入。X 属于可折叠卷积参数化；已有的 N2/RepEdge 也研究卷积重参数化，X 的可检验区别是 P3 单处的反对称、一阶矩修正。Z 作为拓扑简化对照，与同时缩减 P5 并加入亚像素分支的 N4 可分开评估。随机路径正则、可折叠卷积和自底向上路径均有前作。论文贡献取决于定位机制和双骨干多种子的证据。[随机深度](https://arxiv.org/abs/1603.09382) · [Diverse Branch Block](https://arxiv.org/abs/2103.13425) · [PANet](https://openaccess.thecvf.com/content_cvpr_2018/html/Liu_Path_Aggregation_Network_CVPR_2018_paper.html)

## 初始化与训练

每个候选沿用各自原生模型的骨干、AIFI 配置、三层 Decoder、300 个 Query、Loss 和训练配方。W/X/Y 的新增逻辑构建时不消耗额外的随机数，初始评估输出与各自原生模型一致。Z 删除层会改变随机数消耗，套件在新训练开始时按同一 RNG 状态构建原生参考模型，仅复制对应 Decoder 的初始状态。该对齐通过本套件训练入口生效。验证工具使用随机初始化的骨干，正式训练沿用各自基线的骨干初始化策略。

在仓库根目录、已配置的训练环境中运行，每行可放在一个独立的 tmux 窗口。两处卡号取相同物理编号以匹配本仓库的设备选择逻辑。八组均为 AdamW、lr0=0.0001、lrf=0.1、余弦调度、640 输入、batch 8。在本分支 trainer 中 warmup_epochs=3.0 按 batch 索引判定。正式 Val/test AP 均未运行。

```bash
CUDA_VISIBLE_DEVICES=0 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckW_PANGradient --device 0 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=1 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckW_PANGradient --device 1 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=2 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckX_CentroidShift --device 2 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=3 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckX_CentroidShift --device 3 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=4 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckY_CoarsePathDrop --device 4 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=5 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckY_CoarsePathDrop --device 5 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=6 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckZ_DirectP5 --device 6 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=7 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckZ_DirectP5 --device 7 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
```

## 验证与筛选

在本机 RTX 5060 Ti、PyTorch 2.7.0+cu128 上，八组均通过 640×640 前向、192×192 空 GT 与多 GT 的 FP32 / AMP 反传、模型和 EMA 的 Checkpoint 重载。融合前后在三个 Decoder 输入特征上做 FP64 对比，八组最大绝对误差低于 1e-10。八组 Decoder 的初始化张量均与对应原生模型逐项相等。按每个候选和原生模型交替测速，以下为四轮中“候选耗时 / 原生耗时”的中位数，小于 1 表示更快。每轮计时 8 次，预热 3 次，接近 1 的差异须在目标 4090 上长测。[原始日志](../reports/neck_v6_local.log)

| 方案 | R18 部署参数 M / GFLOPs | Imp1 部署参数 M / GFLOPs | R18 延迟比 FP16 b16 / FP32 b1 | Imp1 延迟比 FP16 b16 / FP32 b1 |
|---|---:|---:|---:|---:|
| 原生 CCFM | 19.87 / 58.01 | 10.52 / 54.89 | 1 / 1 | 1 / 1 |
| W | 19.87 / 58.01 | 10.52 / 54.89 | 0.955 / 1.036 | 1.019 / 0.958 |
| X | 19.87 / 58.01 | 10.52 / 54.89 | 0.970 / 0.960 | 1.003 / 1.050 |
| Y | 19.87 / 58.01 | 10.52 / 54.89 | 1.018 / 1.028 | 1.014 / 0.968 |
| Z | 18.68 / 57.06 | 9.47 / 54.05 | 0.973 / 0.967 | 0.988 / 1.004 |

用同一张空闲 4090 交替计时。以下命令同时验证前向、FP32 与 AMP 反传、融合和 EMA Checkpoint。FP16 b16 输出为每图耗时；FP32 b1 输出为单张耗时。

```bash
CUDA_VISIBLE_DEVICES=0 python rtdetr_neck_v6/verify.py --bench
```

八个模型训练完成后，可在同一张卡上按 Val 统一评测。需额外查看短边 <16 像素的单目标图像中有多少张存在合格候选、有多少张的最高分预测达标时，第二条命令可按需传入多个 best.pt。该分组只影响附加计数，AP 使用完整 Val。

```bash
python RTDETR_Final_Paper_Suite/eval_final_suite_8gpu.py --gpus 0 --datasets DUT-Anti-UAV --split val --models R18_NeckW_PANGradient,Imp1_NeckW_PANGradient,R18_NeckX_CentroidShift,Imp1_NeckX_CentroidShift,R18_NeckY_CoarsePathDrop,Imp1_NeckY_CoarsePathDrop,R18_NeckZ_DirectP5,Imp1_NeckZ_DirectP5
python rtdetr_neck_v6/eval_localization.py --data dataset/DUT-Anti-UAV.yaml --device 0 --batch 8 --weights final_model/DUT-Anti-UAV/R18_NeckX_CentroidShift/weights/best.pt final_model/DUT-Anti-UAV/Imp1_NeckX_CentroidShift/weights/best.pt
```

先与对应骨干同配方、同轮数的 Val 对照核对 AP50、AP75、AP50:95 及覆盖计数。较有希望的方案用三个种子配对比较，并在另外三个数据集核查泛化。W–Z 的 seed 0 沿用模型名作为结果目录；其他种子自动追加 `_seed1`、`_seed2` 等后缀，统一评测时将实际目录名传给 `--models`。冻结选择后再完成统一 Test 评测。
