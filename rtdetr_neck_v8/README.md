# RT-DETR Neck N5–N8

四个单因素实验分别配对 `Baseline_R18` 和 `Imp1_Backbone_HRNetStarFast`。两套配置都从各自父模型出发，沿用三尺度输出、300 个 Query 和原检测损失。相同种子下，共享层与 Decoder 按父模型的随机数顺序初始化。

| 候选 | 修改位置（R18 / Imp1 层号） | 训练和部署行为 |
|---|---|---|
| N5 P3PackedSplit | 最终 P3 融合（19 / 15） | 在 256 个输出通道中，用 96 个做空间卷积，160 个旁路。与四处均使用 PackedSplit 的 T 比较，可检验高 IoU 收益是否集中在 P3。 |
| N6 CoarseScale | P4→P3 的 RepC3（19 / 15） | 将上采样的 P4 乘以 0.25，与骨干 P3 拼接。调用 `model.fuse()` 时，将系数写入 RepC3 两个投影的 P4 输入列。 |
| N7 ShuffleDown | 第一次 PAN 下采样及其消费端（20、22 / 16、18） | 用 GSConvE 的保留分支和卷积分支生成 P4 输入。训练时在消费端交错排列这部分通道；部署时将排列吸收到消费端的两个投影权重。 |
| N8 LocalAIFI | P5 AIFI（9 / 5） | 每个查询访问各自的二维滑动邻域，默认 7×7，相邻查询的窗口重叠。保留父模型的位置编码、注意力头数和前馈宽度。实际耗时取决于可用的注意力后端。 |

## 本地结构检查与配对测速

从仓库根目录运行。第一行检查全部八种配置，第二行只检查 R18 的 N5。第三行在同一张空闲 GPU 上比较候选和各自父模型的 FP16 b16 每图摊销耗时与 FP32 b1 单图耗时。正式速度验收使用 RTX 4090。

```bash
python rtdetr_neck_v8/verify.py
python rtdetr_neck_v8/verify.py --backbone r18 --variant n5
CUDA_VISIBLE_DEVICES=0 python rtdetr_neck_v8/verify.py --bench
```

本地在 RTX 5060 Ti、PyTorch 2.7.0+cu128 上，用合成输入完成八组结构验证。下表为 640 输入、融合模型、预热 6 次、每轮 12 次、交替测 4 轮所得的配对延迟变化中位数。负值表示更快。N8 在本机使用 PyTorch 的掩码 SDPA，此路径在标准 20×20 特征图上以掩码限制关注范围。兼容 NATTEN 的主机会尝试原生邻域内核，该可选路径待目标机实测。

| 候选 | R18 FP16 b16 | R18 FP32 b1 | Imp1 FP16 b16 | Imp1 FP32 b1 |
|---|---:|---:|---:|---:|
| N5 | −4.78% | +4.31% | −1.36% | −0.99% |
| N6 | −0.63% | +8.35% | −0.52% | +2.83% |
| N7 | −1.76% | +0.09% | −0.17% | +0.75% |
| N8 | −1.43% | −7.67% | −0.37% | −6.88% |

针对单图耗时波动，R18 的 FP32 b1 又经过 24 次预热、每轮 80 次、交替 6 轮复测。N5 相对父模型为 −0.92%，N6 为 +1.76%，两份相同的原生 R18 互测为 −1.45%。DUT 三项 AP 需要训练权重，4090 速度需要在目标卡上复测。

## Linux 单卡训练

每行是一项独立实验。将所选行开头的 `g=0` 改为要使用的物理卡号。以下命令使用 640 输入、150 轮、batch 8 和 seed 0，`--execute` 会启动训练，省略它可以先查看参数。

```bash
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckN5_P3PackedSplit --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckN6_CoarseScale --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckN7_ShuffleDown --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckN8_LocalAIFI --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckN5_P3PackedSplit --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckN6_CoarseScale --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckN7_ShuffleDown --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
(g=0; CUDA_VISIBLE_DEVICES="$g" python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckN8_LocalAIFI --device "$g" --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute)
```

## Val 筛选

统一评测器读取 `final_model/DUT-Anti-UAV/<模型目录>/weights/best.pt`。下例比较两个父模型和对应的 N5，其他候选使用上表对应的注册名。N5–N8 使用非零种子时会生成带 `_seedN` 后缀的独立目录。

```bash
python RTDETR_Final_Paper_Suite/eval_final_suite_8gpu.py --gpus 0 --datasets DUT-Anti-UAV --split val --models Baseline_R18,R18_NeckN5_P3PackedSplit,Imp1_Backbone_HRNetStarFast,Imp1_NeckN5_P3PackedSplit
```

评测器会独立解析数据目录。先核对其生成的数据 YAML，确认它与训练所用数据根目录一致，且 Val 指向实际验证集。在同一划分、训练轮数和选权规则下，逐骨干核对 ΔAP50、ΔAP75、ΔAP50:95 是否都大于零。部署测速同时报告两种模式的配对延迟比与重复波动。用多个配对种子复核候选，冻结选择后再统一评测 Test。
