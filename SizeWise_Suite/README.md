# SizeWise_Suite：尺度感知解码器（可叠加均衡卷积骨干 QG）

只用 val，原生增强，不用预训练。损失、匹配、编码器都是原生的。骨干部分直接调用 `BalanceConv_Suite`，那边的 `B`、`QG` 结果可以当对照，不用重跑。

## 1. 结构

| 实验 | 骨干 | 解码器 | 用途 |
|---|---|---|---|
| `B_Baseline` | 原生 | 原生 | 对照 |
| `QG_Backbone` | 均衡卷积 + 细节增益 | 原生 | 对照（和 `BalanceConv_Suite` 的 QG 相同） |
| `D_Decoder` | 原生 | 尺度感知 | 单独看解码器 |
| `QGD_BackboneDecoder` | 均衡卷积 + 细节增益 | 尺度感知 | 两个改进叠加 |

尺度感知解码器改了三处，层数、查询数、采样点数都不变：

1. **中心点按框的边长移动**：`c' = c + d · (w, h)`。原生做法在 logit 空间移动，同样大小的输出对小目标来说是好几个边长。编码器的候选框也这样算。
2. **查询位置编码用对数尺寸**：宽高换成 `log2(边长 / 8 px) / 4`。原生做法直接用归一化宽高，8 px 和 16 px 的目标几乎没有区别。
3. **按框的大小选特征层**：采样权重加上 `-γ (l - level)²`，`level = log2(边长 / 4 个 P3 格子)`，每个注意力头一个可学习的 γ。原生解码器读哪一层几乎和目标大小无关。

推理前 `fuse()` 会把第 3 点合并进 `attention_weights` 的偏置，只剩一次乘加。

**相关工作**：第 1 点和 Plain DETR 的框重参数化相同；AdaMixer 的查询带对数尺度，并按尺度给特征层加高斯权重，和第 2、3 点思路相近。论文里都要引用。

## 2. 短筛结果（val AP50:95，相对同种子对照的领先）

这些不是 200 轮的正式结果。

| 对照 | 训练方式 | 种子 | 第 8 / 16 / 24 / 32 / 40 / 48 轮 | 终点 |
|---|---|---|---|---|
| 原生 R18 | 学习率 ×3，72 轮，最后三分之一退火 | 8 | +4.65 / +2.53 / +3.28 / +2.91 / +2.90 / +2.80 | +1.62（72 轮） |
| 原生 R18 | 同上 | 9 | +6.56 / +3.69 / +2.79 / +2.68 / +2.07 / +1.84 | 未到 |
| QG | 正式学习率，只看前 56 轮 | 8 | +2.53 / +0.58 / +0.89 / +1.49 / +0.90 / +0.47 | 未到 |

领先随训练在缩小，叠在 QG 上时更小，最终以 150、200 轮为准。

延迟（RTX 5060 Ti，FP16）：批量 8 约 +2%，批量 1 约 +8%～+10%；参数量和原生相同。

## 3. 训练

`JOBS=GPU:实验,...`，每张卡最多 2 个实验。不加 `APPROVE_RUN=1` 只做检查。

```bash
JOBS=4:QGD_s8 SMOKE=1 APPROVE_RUN=1 PROJECT=runs/SizeWise/smoke bash SizeWise_Suite/launch.sh      # 试跑 2 轮
JOBS=4:QGD_s8,4:QGD_s9,5:D_s8,5:D_s9 APPROVE_RUN=1 nohup bash SizeWise_Suite/launch.sh > sizewise.out 2>&1 &
```

输出在 `runs/SizeWise/round_main/<实验>_native_e200/`，第 150 轮另存 `weights/best_e150.pt`。已有同名目录时会报错，不会覆盖。

## 4. 看结果

```bash
python SizeWise_Suite/tools/compare.py                                                        # 相对原生 R18，每 10 轮的领先
python SizeWise_Suite/tools/compare.py --control QG_Backbone                                  # 相对 QG，看解码器在 QG 上还加多少
python SizeWise_Suite/tools/compare.py --judge QGD_BackboneDecoder --control QG_Backbone --epochs 41 50   # 按规则判定
```

同一台服务器上 `runs/BalanceConv/round_main` 里的 `B_Baseline` 和 `QG_Balance_DetailGain` 会自动读取。

## 5. 测试和测速

```bash
python -m unittest SizeWise_Suite.tests.test_core -v
python SizeWise_Suite/tools/speed.py --out SizeWise_Suite/speed.json
```
