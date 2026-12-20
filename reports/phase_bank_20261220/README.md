# 双相位骨干与 PhaseConv 的本地验证（2026-12-20）

只用 val，标签未改，没有启动正式训练。结论和表格见 [PhaseConv_Suite](../../PhaseConv_Suite/README.md)。

| 文件 | 内容 |
|---|---|
| `frozen.py/.txt` | 冻结 E0 / B1：整网平均、合并位置、两个独立模型互相平均 |
| `frozen2.py/.txt` | 冻结：更多合并位置和相位组合 |
| `frozen3.py` | 同样的测试，用于 OneWarp 微调后的权重 |
| `arms.py`、`phase_conv.py`、`screen.py` | 结构原型和 3 轮微调筛选 |
| `pairs.py`、`finetune.txt` | 微调结果表 |
| `speed*.txt`、`layer_time.py` | 原型延迟和原生逐层耗时 |
| `check.py/.txt`、`check_conv.py` | 等价性和梯度检查 |

冻结测试的其他结果（ΔAP50:95，E0 / B1）：

- 4 相位（2×2）在 S3 合并：+0.92 / +0.76，但 FP16 b8 延迟约 +130%。
- 整网对 4 个相位各跑一遍再平均框：+0.92 / +0.71。
- 两个独立训练的模型互相平均框：+0.83 / +0.85，与相位平均同一量级。
- 相位间隔为 2 或 3 像素时合并特征会变差，因为两份特征没有对齐。
