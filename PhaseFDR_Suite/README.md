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
| B | 原生 R18 | 1、2×2 |
| P | B + PSD 完整版 | 1、2×2 |
| PF | P + FDR | LQE 的单独消融，FDR+LQE 达标后再跑 |
| PFL | P + FDR + LQE | 2×2 |
| FL | B + FDR + LQE | 2×2 |
| F | B + FDR | LQE 的单独消融，FDR+LQE 达标后再跑 |
| T / PT / FLT / PFLT | B / P / FL / PFL 去掉 PAN（TDN） | tdn_* |
| P1 | 只改首层卷积 | 延迟消融，完整版通过后再跑 |

后缀 `_s0` ～ `_s7` 为 seed。16 通道版还没有进入正式代码，通过后再加。

`AUG` 是基线 B 的训练增强，没有默认值：OneWarp 达标填 `onewarp`，否则填 `native`。

## 运行（服务器，项目根目录）

**第 1 轮（8 卡，2026-12-18 修订，W0–W3 出结果之前）：** 两种基线一起跑，共 8 组。

| | B，seed 0 / 1 | B+PSD 完整版，seed 0 / 1 |
|---|---|---|
| 原生增强 | GPU 0 / 1（等同 W0 / W1） | GPU 2 / 3 |
| 单次插值 | GPU 4 / 5（等同 W2 / W3） | GPU 6 / 7 |

```bash
AUG=native  GPUS=0,1,2,3 bash PhaseFDR_Suite/launch.sh       # 只检查，不训练
AUG=onewarp GPUS=4,5,6,7 bash PhaseFDR_Suite/launch.sh
AUG=native  GPUS=0,1,2,3 APPROVE_RUN=1 nohup bash PhaseFDR_Suite/launch.sh > r1_native.out 2>&1 &
AUG=onewarp GPUS=4,5,6,7 APPROVE_RUN=1 nohup bash PhaseFDR_Suite/launch.sh > r1_onewarp.out 2>&1 &
```

全部完成后，先用其中 4 个 B 组判定 OneWarp（只建链接，不复制权重），再判定 PSD：

```bash
R=$PWD/runs/PhaseFDR/round1; V=runs/PhaseFDR/w_view; mkdir -p $V
ln -s $R/B_Baseline_s0_native_e200  $V/W0_R18_Baseline_seed0_e200
ln -s $R/B_Baseline_s1_native_e200  $V/W1_R18_Baseline_Seed1_seed1_e200
ln -s $R/B_Baseline_s0_onewarp_e200 $V/W2_OneWarp_seed0_e200
ln -s $R/B_Baseline_s1_onewarp_e200 $V/W3_OneWarp_Seed1_seed1_e200
python OneWarp_Suite/tools/evaluate.py --project $V --out onewarp_val.json
python PhaseFDR_Suite/tools/evaluate.py --round 1 --aug native  --out r1_native.json
python PhaseFDR_Suite/tools/evaluate.py --round 1 --aug onewarp --out r1_onewarp.json
```

**两条基线怎么下结论（训练前写定）：**

1. 基线 B 只由 OneWarp 规则决定，不看 PSD 的结果。
2. PSD 是否通过，只看 B 那一侧的判定。
3. 另一侧只作复现证据，**不能挑两侧中较好的一侧报告**。若 B 侧通过而另一侧 AP50:95 平均 ≤ 0，要如实写明结果依赖训练增强。
4. 原定的“先在 B 上重跑抖动表，再启动第 1 轮”改为事后诊断：`evaluate.py` 会直接打印 B 和 P 的抖动与剩余相位收益。

**第 1 轮结果（2026-12-19，`best_e150.pt`，val）：** OneWarp 达标（对“原生+滤波”平均 +0.21），定为基线 B。PSD 在 B 上为 `ACCURACY ONLY`：AP50:95 +0.38 / +0.63，AP75 +1.36 / +0.91，抖动只降 27% / 30%。数值存于 `round1_onewarp.json`。

**第 2 轮：2×2（2026-12-19 修订，训练前写定，替代原来的第 2 / 2b 轮）。** 全部用单次插值，新 seed 2 / 3，8 组同批。

| | 不加 FDR+LQE | 加 FDR+LQE |
|---|---|---|
| 不加 PSD | B：GPU 0 / 1 | FL：GPU 4 / 5 |
| 加 PSD | P：GPU 2 / 3 | PFL：GPU 6 / 7 |

```bash
ROUND=2x2 AUG=onewarp GPUS=0,1,2,3,4,5,6,7 bash PhaseFDR_Suite/launch.sh                              # 只检查
ROUND=2x2 AUG=onewarp GPUS=0,1,2,3,4,5,6,7 SMOKE=1 APPROVE_RUN=1 bash PhaseFDR_Suite/launch.sh          # 试跑 2 轮
ROUND=2x2 AUG=onewarp GPUS=0,1,2,3,4,5,6,7 APPROVE_RUN=1 nohup bash PhaseFDR_Suite/launch.sh > r2x2.out 2>&1 &
python PhaseFDR_Suite/tools/evaluate.py --round 2x2 --aug onewarp --out r2x2.json > eval_2x2.txt 2>&1      # 8 组都 [DONE] 之后
```

判定规则（val，`best_e150.pt`，脚本自动执行；门槛沿用原来的 AP50:95 ≥ +0.5、AP75 ≥ +0.8、AP50 ≥ −0.1，COCO 口径 AP50:95 也要为正）：

1. **FDR+LQE：** 用 4 个同批配对（FL−B、PFL−P，各两个 seed）的平均值，且每个 seed 的平均都 > 0。机制：每个 seed 的 < 16 px 尺寸误差下降；4 个带 FDR 的模型 Spearman 都 ≥ 0.3。
2. **PSD：** 用 P−B 的 4 个 seed（第 1 轮的 0 / 1 加本轮的 2 / 3）平均值，且两个新 seed 都 > 0。机制：4 个 seed 的抖动平均降低 ≥ 40%。
3. **保留哪种结构：** FDR+LQE、PSD 各自精度达标才保留。两者都达标时，还要 PFL−FL 平均 > 0，否则只留 FL。
4. 机制不成立时判为 `ACCURACY ONLY`：可以用，但论文不能按该机制解释。
5. 交互项只报告，不参与判定。`--weights best` 只看 200 轮方向，不给判定。

需要注意：第 1 轮 PSD 的结果在写这条规则时已经知道，且抖动比只有 0.73 / 0.70，所以第 2 条的机制项很难通过。FDR 和 LQE 在这里作为整体判断；达标后要补 PF 或 F，才能单独说明 LQE 的作用。

**第 3 轮：去掉 PAN 的 Neck（TDN，2026-12-19 登记，2×2 出结果之前写定）。**

依据：冻结两个原生 R18，切断 PAN 的输出后 AP50:95 只变 +0.01 / −0.07；真正删掉后微调 3 轮为 −0.10 / −0.04（[报告](../reports/neck_paths_20261219/README.md)）。**TDN 的目标是省算力，不是涨点**，所以用“不掉点”规则。

结构：删掉层 20–25；解码器第 2、3 层输入各换成一个全局 token（自顶向下的 P4、P5 → 全局池化 → 线性层 → LayerNorm）。token 绕开解码器输入投影的 BN，因为 1×1 图在 batch 8 下只有 8 个值可统计。筛选时用的是“可学习向量 + 零初始化投影 + 冻结 BN”，**正式版的 token 写法与筛选版不同**，精度只能由本轮训练确认。

2×2 判定的 `keep:` 决定跑哪一轮，8 组同批。seed 用 4 ～ 7，没有参与过 2×2 的选择：

| `keep:` | ROUND | 8 组（GPU 0 ～ 7） |
|---|---|---|
| P | `tdn_P` | B、T、P、PT，各 seed 4 / 5 |
| FL | `tdn_FL` | B、T、FL、FLT，各 seed 4 / 5 |
| PFL | `tdn_PFL` | B、T、PFL、PFLT，各 seed 4 / 5 |
| B | `tdn_B` | B、T，各 seed 4 / 5 / 6 / 7 |

```bash
R=tdn_FL   # 按上表填写
ROUND=$R AUG=onewarp GPUS=0,1,2,3,4,5,6,7 bash PhaseFDR_Suite/launch.sh                              # 只检查
ROUND=$R AUG=onewarp GPUS=0,1,2,3,4,5,6,7 SMOKE=1 APPROVE_RUN=1 bash PhaseFDR_Suite/launch.sh          # 试跑 2 轮
ROUND=$R AUG=onewarp GPUS=0,1,2,3,4,5,6,7 APPROVE_RUN=1 nohup bash PhaseFDR_Suite/launch.sh > $R.out 2>&1 &
python PhaseFDR_Suite/tools/evaluate.py --round $R --aug onewarp --out $R.json > eval_$R.txt 2>&1      # 8 组都 [DONE] 之后
```

判定规则（val，`best_e150.pt`，4 个同 seed、同批配对的平均）：

1. **不掉点：** AP50:95 ≥ −0.3，AP75 ≥ −0.8，AP50 ≥ −0.3，COCO 口径 AP50:95 ≥ −0.3。
2. **大目标：** ≥ 64 px 的 AP50:95 平均 ≥ −1.0，否则判为 `PASS EXCEPT LARGE TARGETS`，论文必须写明这一损失。
3. 同时给出 AP50:95 平均值的标准误。

按已知噪声估算（单次 AP50:95 标准差约 0.33），4 对平均的标准误约 0.23。TDN 真的无损时约有 90% 的概率通过第 1 条的 AP50:95 门槛；真的掉 0.5 时约有 20% 的概率误判通过。所以结论只能写成“没有测到超过 0.3 的损失”，不能写成“完全等价”。

延迟（RTX 5060 Ti，相对 B，`speed_tdn_5060ti.json`）：

| 组 | 参数 M | GFLOPs | FP32 b1 | FP32 b8 | FP16 b1 | FP16 b8 |
|---|---:|---:|---:|---:|---:|---:|
| B | 19.87 | 58.0 | 18.34 ms | 79.99 ms | 10.83 ms | 30.37 ms |
| **T** | 17.48 | 51.9 | −6.7% | −8.7% | −8.2% | **−8.8%** |
| P | 19.87 | 58.6 | +6.4% | +10.0% | +3.9% | +19.0% |
| PT | 17.48 | 52.5 | −0.6% | +1.2% | −3.4% | +10.0% |
| FL | 20.11 | 58.1 | +6.4% | +0.8% | +8.9% | +1.6% |
| **FLT** | 17.71 | 52.1 | −1.2% | −8.0% | +1.8% | **−6.2%** |
| PFL | 20.11 | 58.8 | +11.6% | +10.8% | +16.1% | +20.6% |
| PFLT | 17.71 | 52.7 | +5.3% | +2.0% | +7.4% | +12.5% |

**训练不是逐位可复现的：** 同一条命令跑两次，2 轮后权重最大就差约 5e-7（本机实测），之后会逐渐放大。B 组与 W 组的最大差值同样约 5e-7，所以两者等同，但同 seed 重跑的最终 AP 不会完全一样。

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
