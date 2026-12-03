# RT-DETR Neck v11 · N17–N20

四种主方案和一组等参数对照均支持 R18 与纯 Imp1。先比较同骨干的原生 Neck、N17 CSCR 和 N17 SymmetricTie，检验跨尺度符号约束。希望减少计算量时可优先比较 N18。选择模型时同时看 DUT Val 上 AP50、AP75、AP50:95 和配对实测耗时。

## N17 的约束与部署

只替换 P4→P3 拼接后的 RepC3。设 L 为横向投影后的 P3，C 为最近邻上采样后的 P4，YAML 中按 `[C, L]` 拼接。两个投影输出各有 128 个通道，A、B 是 128×256 的 1×1 卷积核。

| 配置 | 第一路，经过空间卷积 | 第二路，旁路 | 两路训练时独立卷积系数 |
| --- | --- | --- | ---: |
| 原生 RepC3 | 自由投影 | 自由投影 | 131,072 |
| N17_CSCR | AL − BC | AC + BL | 65,536 |
| N17_SymmetricTie | AL − BC | AC − BL | 65,536 |

约束施加在 BN 与激活之前。主方案按 `[L, C]` 写成块矩阵 `[[A, −B], [B, A]]`。若输入 `(L, C)` 的投影是 `(u, v)`，则输入变成 `(−C, L)` 时，输出必须是 `(−v, u)`。对照保留共享权重和相同初始化，只改变第二路中 B 的符号，对应的性质是两路输入交换时两路输出也交换。两路各自有独立 BN 和激活，后续为原有的空间卷积、相加和输出投影。这两个恒等式适用于激活前的线性投影。

训练时只存一份 `[-B, A]`，第二路从同一个参数导出，两条路径的梯度一起更新它。调用 `model.eval().fuse()` 时先将第二个卷积核物化，再由仓库统一折叠两组 Conv-BN 和 RepConv。部署图使用两个常规 1×1 投影。等价性指同一份训练权重在转换前后的评估输出一致，训练约束能否提升 AP 要看配对实验。[投影实现](fusion.py)

已有同骨干、同类别数的原生 RT-DETR 时，也可以把融合权重直接载入它。这里的变量是底层 PyTorch 检测模型。

```python
trained = trained.float().eval().fuse()
native = native.float().eval().fuse()
native.load_state_dict(trained.state_dict(), strict=True)
```

## 三种重新布线的金字塔

L3、L4、L5 是三个骨干输出的 1×1 投影。U 是最近邻放大两倍，D 是 3×3、步长 2 的卷积，R 表示先拼接再使用 RepC3。R18 各块重复 3 次，Imp1 各块重复 2 次。三种结构均只在步长 32 的特征上执行一次 AIFI，Decoder 接收顺序固定为 F3、F4、F5。

| 方案 | 信息路径 | 需要验证的假设 |
| --- | --- | --- |
| [N18 TriHub](configs/r18_neck_n18_tri_hub.yaml) | Y5 由 L5 经 AIFI 和投影得到。F4 = R(U(Y5), L4, D(L3))，F3 = R(U(F4), L3)，F5 = R(D(F4), Y5)。 | 在 P4 汇合后直接向两端分发，能否省去一次融合并保留小目标定位能力。 |
| [N19 ParallelPyramid](configs/r18_neck_n19_parallel_pyramid.yaml) | 上行由 L3、L4 生成 B4，再融合 Y5 得 F5。下行由 Y5、L4 生成 T4，再融合 L3 得 F3。F4 由 T4 和 B4 拼接后投影得到。 | 两个方向独立传递能否减轻细节反复混合造成的损失。并行描述图依赖，实际执行沿用框架逐层调度。 |
| [N20 FineFirst](configs/r18_neck_n20_fine_first.yaml) | 先沿 L3→B4→B5 汇聚，在 B5 执行 AIFI 得到经投影的 F5，再结合 B4 和 L3 逐级恢复 F4、F3。 | 全局注意力提前接触浅层信息能否改善定位，尤其是较高 IoU 下的 AP。 |

新训练经统一入口使用各自父模型的 Backbone、AIFI 宽度、Decoder 和原始损失。N17 按原模型顺序完成初始化。N18–N20 通过 [PyramidTrainer](paired_init.py) 按 YAML 的 `paired_head` 映射复制同种子原生模型的共享层初值。索引从 head 的第一层开始计数。新形状的融合层保留自身初始化。独立加载 YAML 可以构图，配对训练请使用以下入口。

## 论文依据

以下六篇原文均已通过 arXiv 编号核对。表中结果来自论文各自的实验。本目录的改动是针对 RT-DETR 的设计假设。

| 原文 | 原论文方法和结果 | 本轮采用的设计 |
| --- | --- | --- |
| [Deep Complex Networks，ICLR 2018](https://arxiv.org/abs/1705.09792) | 用实数卷积实现复数线性映射，在视觉和音频任务验证。 | N17 跨尺度配对，保留两路输出。 |
| [Diverse Branch Block，CVPR 2021](https://arxiv.org/abs/2103.13425) | 将训练期多分支转换为常规卷积，在分类、检测与分割上验证。 | N17 部署时展开权重并分别融合 BN。 |
| [Gold-YOLO，NeurIPS 2023](https://arxiv.org/abs/2309.11331) | 汇聚再分发跨尺度信息，N 型在 COCO val2017 报告 39.9 AP。 | N18 单个 P4 汇聚点。 |
| [YOLOv13，2025](https://arxiv.org/abs/2506.17733) | FullPAD 将多尺度增强信息分发至各阶段，作者报告 N 型优于 YOLO11-N。 | N18 将分发限制在 Neck 两端，使用普通卷积。 |
| [Parallel Residual Bi-Fusion FPN，IEEE TIP](https://arxiv.org/abs/2012.01724) | 双向并行融合，在 UAVDT17 和 COCO 上验证。 | N19 双向路径独立到达两端，在 F4 合并。 |
| [TinyFormer，2026 预印本](https://arxiv.org/abs/2605.25046) | 通过浅层捷径保留细节，TinyFormer-X 增加 PBM 后总 AP 从 58.4 提升至 58.5，小目标收益更突出。 | N19、N20 直接使用浅层投影，并在 N20 改变全局注意力的输入。 |

最初讨论的光学研究把首层复数卷积映射到专用光学硬件。N17 借用了复数线性映射的权重关系，GPU 上的延迟由下述实验单独测量。[Bai 等，Nature Communications 2025](https://www.nature.com/articles/s41467-024-55321-8)

## 工程验证

在仓库根目录执行。可选 `--cpu`、`--backbone r18` 或 `--backbone imp1`。单独验证符号对照用 `--variant n17-control`。测速使用融合后模型和合成输入，按轮交替基线和候选，报告每张耗时及逐轮比值。

```bash
python rtdetr_neck_v11/verify.py
python rtdetr_neck_v11/verify.py --backbone r18 --variant n17 --bench
```

### 2026-12-03 本地结果

10 份配置均通过 640×640 前向、混合及空标注的 FP32 和 CUDA FP16 AMP 反传、EMA 保存重载，以及扰动 BN 后的 FP64 部署等价检查。三尺度送入 Decoder 前的特征，R18 最大绝对误差为 4.00×10⁻¹⁵，Imp1 为 8.74×10⁻¹¹ 以内。N17 主方案和符号对照在两种骨干上均可将融合后的完整权重严格载入对应的原生融合模型。192×256 输入下，全部 300 个最终预测在两张计算图上逐元素一致。

另从统一单卡训练入口各跑一轮 R18-N17 和 Imp1-N18，使用 4 张合成训练图、2 张合成验证图、192 输入和 batch 2。两者均生成 `best.pt`、`last.pt` 并成功重载 `best.pt` 推理。使用训练后权重，在同一 FP32 输入下，融合前三尺度与融合后三尺度的最大绝对误差分别为 7.08×10⁻⁸、1.25×10⁻⁴。正式 DUT Val 的 AP50、AP75、AP50:95 和 4090 耗时待用正式训练权重评测。

下表使用同一台 RTX 5060 Ti 8 GB，PyTorch 2.7.0+cu128，640 输入和随机初始化模型。两边各预热 8 次，交替顺序测 4 轮，每轮连续 20 次，组前后 CUDA 同步。计时覆盖 GPU 驻留输入的完整模型前向。ms/图是候选的轮中位数，Δ 是逐轮候选/同骨干原生耗时比的中位数减 1，括号中是这四轮的最小值与最大值。正数表示更慢。原生 R18 为 19.873 M、58.013 GFLOPs，纯 Imp1 为 10.519 M、54.891 GFLOPs。

| 骨干 / Neck | 部署参数 M | GFLOPs | FP16 b16 ms/图 | Δ耗时 % [范围] | FP32 b1 ms/图 | Δ耗时 % [范围] |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| R18 / N17 CSCR | 19.873 | 58.013 | 4.136 | +0.39 [−1.33, +0.78] | 12.751 | −0.25 [−7.50, +10.39] |
| R18 / N17 对照 | 19.873 | 58.013 | 4.125 | +0.27 [−0.51, +0.98] | 13.127 | +3.14 [−0.53, +15.11] |
| R18 / N18 TriHub | 19.266 | 56.073 | 4.107 | −2.45 [−3.31, −0.90] | 13.846 | +3.56 [+1.07, +23.65] |
| R18 / N19 ParallelPyramid | 19.939 | 58.223 | 4.214 | +0.21 [−0.35, +2.18] | 12.910 | +0.10 [−3.37, +14.36] |
| R18 / N20 FineFirst | 19.873 | 58.013 | 4.257 | +0.44 [−2.03, +1.06] | 12.929 | −1.42 [−3.89, +2.88] |
| Imp1 / N17 CSCR | 10.519 | 54.891 | 8.232 | +0.71 [−0.37, +1.98] | 25.649 | −2.33 [−9.24, +22.75] |
| Imp1 / N17 对照 | 10.519 | 54.891 | 7.977 | −0.44 [−1.24, +0.17] | 23.915 | +9.00 [−0.36, +17.78] |
| Imp1 / N18 TriHub | 10.060 | 53.423 | 7.900 | −1.28 [−1.42, −0.05] | 23.071 | +1.39 [−4.28, +5.49] |
| Imp1 / N19 ParallelPyramid | 10.585 | 55.101 | 8.000 | −0.12 [−1.03, +1.42] | 23.417 | +3.59 [−6.15, +17.37] |
| Imp1 / N20 FineFirst | 10.519 | 54.891 | 8.001 | +0.05 [−4.76, +1.04] | 48.196 | +2.43 [−6.97, +7.22] |

N18 在两种骨干的四轮 FP16 b16 配对中均缩短了耗时。R18-N18 的 FP32 b1 在前一轮短测（每轮 8 次）变化 −2.42%，本表为 +3.56%。Imp1-N20 测量时，其配对父模型的 FP32 b1 中位数升至 49.09 ms，此前其余 Imp1 配对为 22.09–23.54 ms。单张延迟需在目标卡上复核。

复现表中轮数可运行 `python rtdetr_neck_v11/verify.py --bench --bench-warmup 8 --bench-iters 20 --bench-rounds 4`。

## Linux 单卡训练

从项目根目录选一行运行，修改 `g=0` 选择物理卡。移除 `--execute` 可预览。seed 0 输出到 `final_model/DUT-Anti-UAV/<模型名>/`，其他种子追加 `_seedN`。同一任务断点续训时追加 `--resume`。训练数据 YAML 请与基线保持一致。

### R18

```bash
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckN17_CSCR --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckN17_SymmetricTie --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckN18_TriHub --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckN19_ParallelPyramid --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckN20_FineFirst --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
```

### Imp1

```bash
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckN17_CSCR --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckN17_SymmetricTie --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckN18_TriHub --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckN19_ParallelPyramid --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckN20_FineFirst --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
```

## 单卡 Val 对照

评测器按实际目录发现权重，分别运行下列命令会写入同名汇总表。要把两种骨干同时写入一张表，合并两个模型列表后执行一次。非零种子请使用含后缀的目录名。

```bash
python RTDETR_Final_Paper_Suite/eval_final_suite_8gpu.py --gpus 0 --datasets DUT-Anti-UAV --split val --models Baseline_R18,R18_NeckN17_CSCR,R18_NeckN17_SymmetricTie,R18_NeckN18_TriHub,R18_NeckN19_ParallelPyramid,R18_NeckN20_FineFirst
python RTDETR_Final_Paper_Suite/eval_final_suite_8gpu.py --gpus 0 --datasets DUT-Anti-UAV --split val --models Imp1_Backbone_HRNetStarFast,Imp1_NeckN17_CSCR,Imp1_NeckN17_SymmetricTie,Imp1_NeckN18_TriHub,Imp1_NeckN19_ParallelPyramid,Imp1_NeckN20_FineFirst
```
