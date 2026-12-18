# PhaseFDR_Suite：PSD 主干 + FDR/LQE 解码器

依据和判定规则见 [docs/arch_exploration_v2.md](../docs/arch_exploration_v2.md)。这里是正式训练代码，**目前没有启动任何正式训练**。

| 模块 | 做什么 | 改动位置 |
|---|---|---|
| PSD | stem 首层卷积和 MaxPool 先按步长 1 计算，再用固定 [1,2,1] 低通做步长 2 采样 | 第 0、3 层，不加参数 |
| FDR | 首层预测参考框，各层累加四条边的残差分布（33 档） | 解码器，无 GO-LSD |
| LQE | 用分布形状（每边前 4 个概率和均值）修正分类分数 | 解码器，零初始化 |

与原生相同的参数逐位一致。新模块用独立随机数流初始化，不改变原生的随机数状态。

## 损失

原生各项不变，只新增两类，匹配查询和去噪查询各算一份：

- `loss_fgl`、`loss_fgl_dn`：三层解码器都算，权重 0.15。分配与同一层原生框损失完全相同，去噪部分只用正样本。
- `loss_bbox_ref`、`loss_giou_ref` 及其 `_dn`：首层参考框的独立监督（5·L1 + 2·GIoU）。参考框在分布分支里被 detach，没有这一项就没有梯度。

每轮均值写入 `added_losses.jsonl`。`results.csv` 只有原生三项。

## 实验

| 组 | 内容 | 轮次 |
|---|---|---|
| B | 原生 R18 | 1 |
| P | B + PSD 完整版 | 1、2 |
| PF | P + FDR | 2 |
| PFL | P + FDR + LQE | 2 |
| F / FL | 不带 PSD 的 FDR / FDR+LQE | 2b，仅当第 1 轮不通过时使用 |
| P1 | 只改首层卷积 | 延迟消融，完整版通过后再跑 |

后缀 `_s0`、`_s1` 为 seed。16 通道版还没有进入正式代码，通过后再加。

`AUG` 是基线 B 的训练增强，没有默认值：OneWarp 达标填 `onewarp`，否则填 `native`。

## 运行（服务器，项目根目录）

**第 0 步：W0–W3 判定后，先在基线 B 上重跑抖动表。** 下面以回退到原生为例，`W` 取 W0、W1 的权重；若采用 OneWarp 则取 W2、W3。

```bash
W=runs/OneWarp/W0_R18_Baseline_seed0_e200/weights/best_e150.pt   # 再对 W1_R18_Baseline_Seed1_seed1_e200 跑一遍
python reports/arch_v2_20261218/collect.py $W b_preds.npz
python reports/arch_v2_20261218/phase_run.py $W b_preds.npz b_phase.npz
python reports/arch_v2_20261218/phase_eval.py b_phase.npz B_s0
```

对照值（shift 1/2/3 px 的 log 宽抖动，以及相位平均的 AP50:95 收益）：E0 为 .043/.031/.045、+0.92；B1 见报告第 2 节。

**第 1 轮：** B 和 P，双 seed，同批 4 卡。

```bash
AUG=native bash PhaseFDR_Suite/launch.sh                       # 只检查，不训练
AUG=native SMOKE=1 APPROVE_RUN=1 bash PhaseFDR_Suite/launch.sh   # 试跑 2 轮
AUG=native APPROVE_RUN=1 GPUS=0,1,2,3 nohup bash PhaseFDR_Suite/launch.sh > phase_r1.out 2>&1 &
python PhaseFDR_Suite/tools/evaluate.py --round 1 --aug native --out phase_r1.json
python PhaseFDR_Suite/tools/evaluate.py --round 1 --aug native --weights best   # 200 轮结果，方向应一致
```

**第 2 轮：** 4 张卡放不下 6 组，按 seed 分两批，保证每个配对都在同一批。

```bash
ROUND=2 ONLY=P_s0,PF_s0,PFL_s0 GPUS=0,1,2 AUG=native APPROVE_RUN=1 nohup bash PhaseFDR_Suite/launch.sh > phase_r2a.out 2>&1 &
ROUND=2 ONLY=P_s1,PF_s1,PFL_s1 GPUS=0,1,2 AUG=native APPROVE_RUN=1 nohup bash PhaseFDR_Suite/launch.sh > phase_r2b.out 2>&1 &   # 上一批结束后
python PhaseFDR_Suite/tools/evaluate.py --round 2 --aug native --out phase_r2.json
```

## 评估输出

`tools/evaluate.py` 只读 val，用原生评估预处理，没有滤波。输出不是每图 300 框就直接报错。每个权重打印：

- AP50 / AP75 / AP50:95，先是 Ultralytics 口径，再是 COCO 口径；
- < 16 px 目标在 1/2/3/8 px 平移下的抖动，以及相位平均还剩多少收益（只作诊断，不计入 AP）；
- < 16 px 尺寸误差、3–8 px 偏差、Gap75、Inv75，以及 FDR 分布宽度与真实误差的 Spearman；
- 最佳 F1 阈值下的背景误报数，分已见场景和新场景。

判定自动套用报告第 6 节的规则（`stats.py` 的 `RULES` 和 `judge`），使用 Ultralytics 口径；另外要求 COCO 口径的 AP50:95 平均增益也为正，防止只在一种口径下涨分。

精度达标但机制指标不成立时，输出 `ACCURACY ONLY`，不能按该机制写论文。

COCO 口径是自行实现的，本机没有 pycocotools，只与照其算法逐句写的慢速版本核对过。

## 训练前验证（本机 RTX 5060 Ti，2026-12-18）

- `python -m unittest PhaseFDR_Suite.tests.test_phase_fdr PhaseFDR_Suite.tests.test_stats`：26/26 通过，包括：
  - 把低通换成单位脉冲后，PSD stem 与原生逐层一致（误差 < 1e-5），说明采样网格没有偏移；
  - FGL 的梯度恰好落在每个目标的匹配查询和全部去噪正样本上，数值与逐条循环重算一致；
  - 去掉参考框监督后，首层框头没有梯度；加上后所有参数都有有限梯度，空标注图和整批无目标也一样；
  - AMP 训练和 `.half()` 推理时，框解码的输入输出都是 FP32。
- 试跑 2 轮：B、P、PFL（原生增强）和 PF（单次插值，seed 1）均为 `[VERIFIED]`；同 seed 各组的原生初始权重哈希相同。
- 评估脚本在 E0 上复现 94.14/74.55/65.39 和抖动表 .043/.031/.045；冻结 PSD 的抖动降到约一半，也与报告一致。
- 延迟（融合后，中位数，相对原生；原始数据 `speed_5060ti.json`）：

| 组 | FP32 b1 | FP32 b8 | FP16 b1 | FP16 b8 |
|---|---:|---:|---:|---:|
| 原生 | 18.26 ms | 80.09 ms | 10.61 ms | 30.33 ms |
| PSD 完整版 | +5.7% | +10.0% | +5.8% | +19.2% |
| PSD 首层版 | +4.4% | +7.3% | +3.0% | +12.5% |
| FDR+LQE | +5.1% | +0.8% | +10.7% | +1.7% |
| **PSD 完整版+FDR+LQE** | **+11.3%** | **+10.8%** | **+16.0%** | **+20.8%** |

以上只说明代码正确、延迟在预算内。**PSD 和 FDR 能否涨点要等正式训练。**
