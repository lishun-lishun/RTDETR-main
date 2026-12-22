# PhaseStem_Suite：针对小目标采样相位的四个结构

基线 = 原生 RT-DETR-R18，原生训练增强，从零训练 200 个 epoch，锁定配方（FP32、batch 8、AdamW、EMA、`best_e150.pt` 在 val 上判定）。
对照**不在本套件里重跑**：直接用 PhaseConv_Suite round_main 的 `B_Baseline_s8_native_e200`。两边入口、配方、种子相同，初始 R18 权重也相同：`recipe_check.json` 里的 `initial_sha256` 必须一致，种子 8 为 `e95bc014…e64de64b`。

所有结构只改变计算方式，不新增参数，参数名和初始值都与原生相同。

## 1. 依据（`reports/sampling_consistent_20261221`，36 个 epoch 从零筛选，原生增强，val）

| 结构 | 种子 0 AP50:95 | 相对原生 58.40 | A30 FP16 b8 延迟 |
|---|---:|---:|---:|
| 第一层卷积稠密 + 模糊下采样（S） | 59.92 | +1.52（种子 1 第 18 个 epoch +1.18） | +9.1% |
| 第一层稠密 + 池化也模糊（PSD 全套） | 60.15 | +1.75（种子 1 +1.18） | +16.9% |
| 双相位，S3 后合并（PhaseConv 的 D） | 60.41 | +2.01（种子 1 +1.92） | +29.2% |
| 只在池化层取两个相位 | 59.14 | +0.74 | — |

**结论：** 增益来自第一次步长 2 的采样。小目标只有几个像素，步长 2 的卷积只在 4 个相位中的 1 个上取样，会命中或错过它的峰值。

各结构在第 18 个 epoch 的值（种子 0；同期原生 54.33，D 56.07），第 36 个 epoch 的结果另行补上：

| 结构 | 第 18 个 epoch | 相对原生 |
|---|---:|---:|
| 第一层稠密 + 最大值下采样（X） | **56.58** | +2.25 |
| 双相位，S2 后合并（E2） | 55.78 | +1.45（第 24 个 epoch 58.30，与 D 的 58.18 持平） |
| S3 入口稠密下采样（T） | 55.10 | +0.77 |

## 2. 四个实验（`ROUND=main`，各一个种子：8）

| 实验 | 结构 | `core.py` 配置 | 本机 / A30 FP16 b8 延迟 |
|---|---|---|---|
| **X_MaxStem_s8** | 第一层卷积在步长 1 上算，BN、ReLU 后取 3×3 最大值，再步长 2。每个相位上目标的最强响应都会保留下来，而不是被平均掉 | `stem="max"` | 本机 +13.9% / A30 约 +10%（估算） |
| **S_DenseStem_s8** | 同一位置，改用 [1,2,1]² 低通后步长 2（先例：BlurPool 的 ConvBlurPool，Zhang 2019）。与 X 互为对照：保留峰值还是取平均 | `stem="blur"` | 本机 +12.4% / A30 +9.1% |
| **T_DenseS3_s8** | S3（输出 P3 的那一段）第一个步长 2 的卷积改为稠密计算 + 低通 + 步长 2 | `down3=True` | 本机 +5.0% / A30 约 +4%（估算） |
| **E2_DualPhase_S2_s8** | 原图与沿对角线错开 1 像素的副本共享权重，一起通过 Stem 和 S2（拼在同一个 batch 里），在 S2 之后平均。PhaseConv D 是在 S3 之后平均，这里省掉了 S3 的那一份 | `dual="s2"` | 本机 +38.5% / A30 +24.2% |

**备选**（已注册，可用 `ONLY` 选择）：

| 实验 | 内容 |
|---|---|
| `XT_MaxStem_S3` | X + T，用于检验二者能否叠加 |
| `ST_DenseStem_S3` | S + T |
| `P_PSD` | PSD 全套 |
| `E_DualPhase_S21` | 在 S2 的第一个块后合并，A30 +20.7% |
| `B_Baseline` | 仅在 PhaseConv 的对照缺失时才需要跑 |

```bash
GPUS=0,1,2,3 bash PhaseStem_Suite/launch.sh                                    # 只检查
GPUS=0,1,2,3 SMOKE=1 APPROVE_RUN=1 bash PhaseStem_Suite/launch.sh              # 试跑 2 轮
GPUS=0,1,2,3 APPROVE_RUN=1 nohup bash PhaseStem_Suite/launch.sh > phasestem.out 2>&1 &
ONLY=XT_MaxStem_S3_s8 GPUS=4 APPROVE_RUN=1 nohup bash PhaseStem_Suite/launch.sh > phasestem_xt.out 2>&1 &   # 备选
```

**中断后续跑**（从 `weights/last.pt` 在原目录接着训练，用法同 PhaseConv_Suite，已完成的跳过）：

```bash
GPUS=0,1,2,3 bash PhaseStem_Suite/resume.sh
GPUS=0,1,2,3 APPROVE_RUN=1 nohup bash PhaseStem_Suite/resume.sh > phasestem_resume.out 2>&1 &
```

**评估**（与对照一起，val，`best_e150.pt`）：

```bash
python PhaseConv_Suite/tools/evaluate.py --file runs/PhaseConv/round_main/B_Baseline_s8_native_e200/weights/best_e150.pt \
  runs/PhaseStem/round_main/*_s8_native_e200/weights/best_e150.pt --out runs/PhaseStem/eval_main.json > eval_phasestem.txt 2>&1
```

**延迟**（独占一张卡运行）：

```bash
python PhaseStem_Suite/tools/speed.py --exps B_s8 X_s8 S_s8 T_s8 E2_s8 --batch 1 8 --out runs/PhaseStem/_speed.json
```

## 3. 注意

- **只有一个种子：** 单次 AP50:95 的标准差约 0.33，一对差值约 0.47，所以小于约 +0.5 的差别不能下结论，需要补种子 9（已注册）。
- **增益可能缩水：** 36 个 epoch 的增益到 200 个 epoch 往往会变小。PSD 在 OneWarp 上就从筛选时的 +1.49 降到了约 +0.5。
- **新颖性还不足以单独成文：** 低通稠密首层就是 BlurPool；稠密卷积加最大值下采样、双相位共享权重（Parallel Grid Pooling，arXiv 1803.11370）也都有先例。投稿前必须细查文献，并把"小目标采样相位"的分析作为主线。
- **测试：** `python -m unittest PhaseStem_Suite.tests.test_core -v`，在 CPU 上运行。覆盖内容：初始权重与原生一致、各结构的等价式、训练损失、融合后的特征一致、注册表。
