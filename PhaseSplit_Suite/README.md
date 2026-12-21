# PhaseSplit_Suite：相位分组卷积（PSC）与去 PAN 的 Neck（TDN）

基线 B = 原生 RT-DETR-R18，训练增强也保持原生。从零训练，单帧 640，原始标签，同一划分。本套件只导入 `PhaseFDR_Suite`，不修改它。

设计与依据见 `reports/paper_mechanisms_20261221/report_zh.md`。

## 1. 结构

| 组 | 前端（stem、S2、S3） | Neck | 作用 |
|---|---|---|---|
| **B** | 原生 | 原生 | 基线 |
| **PT** | PSC，1/2 通道看两个相位 | TDN | 主方案 |
| **XT** | 与 PT 相同，但两个相位都取相位 0 | TDN | 对照：增益是否来自采样相位 |
| **QT** | PSC，1/4 通道看两个相位 | TDN | 低延迟版本 |

备用组，本轮不训练：P（只有 PSC）、T（只有 TDN）、XQT（QT 的同相位对照）、PTFL（PT + FDR + LQE）。

**PSC：** 步长 8 的特征每 64 个位置只保留 1 个，目标移动 1 像素，小目标的框就会变。前端的每个卷积把通道分成两组：

- a 组（C − C/R 个通道）只看原图，并读取全部通道。
- b 组（C/R 个通道）用共享权重看原图和错开 1 像素的图。
- S3 后，b 组对两个相位取平均，再与 a 组拼接。

相对普通卷积，乘加量为 1 − 1/R + 2/R²，激活量为 1 + 1/R。R = 2 时乘加量不变，但激活量是 1.5 倍，所以**不能写成“零开销”**。

**TDN：** 删除 P3 之后的自底向上通路，解码器的另外两层改用全局 token。

同一 seed 下，S4、S5 和其他保留的模块与 B 的初始权重完全相同；PT 与 XT 的全部初始权重相同。

相关工作必须引用：Parallel Grid Pooling（arXiv 1803.11370）、APS / LPS / TIPS、OctConv、BlurPool。新颖性只做了初步检索，投稿前要细查。

## 2. 已有证据与限制

- 官方仓库中的短程微调：第二个相位相对同相位对照为 +0.71 / +0.56（E0 / B1，AP50:95）。
- **没有证据证明 PSC 优于原生 R18**，这正是本轮要回答的问题。
- TDN 为 −0.10 / −0.04，B1 上 ≥ 64 px 为 −0.44。
- **QT 没有做过任何精度筛选。**

## 3. 延迟（RTX 5060 Ti，PyTorch eager，BN 已融合，相对 B，`speed_5060ti.json`）

| 组 | 参数 M | GFLOPs | FP16 b1 | FP16 b8 |
|---|---:|---:|---:|---:|
| B | 19.87 | 58.0 | 基线 | 基线 (30.37 ms) |
| **PT** | 17.30 | 52.0 | +1.8% | +19.5% |
| XT | 17.30 | 46.9 | +1.2% | -3.7% |
| **QT** | 17.35 | 49.4 | +2.9% | +11.7% |
| P | 19.70 | 58.1 | +10.7% | +28.0% |
| T | 17.48 | 51.9 | -9.8% | -8.3% |
| PTFL | 17.54 | 52.1 | +11.9% | +21.7% |

PT 的批量 8 延迟接近 +20% 的红线。这次单帧的绝对时间（B 为 22.9 ms）约为设计报告中的两倍，原因没有查，所以单帧只列相对值；两次的相对值接近。FP32 单帧和 R34 的数字见设计报告第 7 节。

FP32 批量 8 的训练峰值显存（日志读数）：B 6.5 GB，PT 8.0 GB，QT 8.1 GB，XT 6.5 GB。

## 4. 训练：`main`，seed 8 / 9，8 组

8 张卡：

```bash
GPUS=0,1,2,3,4,5,6,7 bash PhaseSplit_Suite/launch.sh                         # 只检查，不训练
GPUS=0,1,2,3,4,5,6,7 APPROVE_RUN=1 nohup bash PhaseSplit_Suite/launch.sh > phasesplit.out 2>&1 &
```

4 张卡，按 seed 分两批，每批包含自己的 B：

```bash
ONLY=B_s8,PT_s8,XT_s8,QT_s8 GPUS=4,5,6,7 APPROVE_RUN=1 nohup bash PhaseSplit_Suite/launch.sh > phasesplit_s8.out 2>&1 &
ONLY=B_s9,PT_s9,XT_s9,QT_s9 GPUS=4,5,6,7 APPROVE_RUN=1 nohup bash PhaseSplit_Suite/launch.sh > phasesplit_s9.out 2>&1 &   # 上一批结束后
```

加 `SMOKE=1` 可先试跑 2 轮。结果在 `runs/PhaseSplit/round_main/`。

两个 seed 都完成后评估（只用 val）：

```bash
python PhaseSplit_Suite/tools/evaluate.py --round main --out phasesplit_main.json > eval_phasesplit.txt 2>&1
```

## 5. 判定规则（训练前写定，val，`best_e150.pt`，两个 seed）

1. **PT、QT 相对 B：** AP50:95 平均 ≥ +0.5，两个 seed 都为正，COCO 口径平均为正。
2. **PT 相对 XT：** 平均 ≥ +0.3，其余同上。不通过就不能说增益来自采样相位。
3. ≥ 64 px 平均低于 −0.3 时判为 `PASS EXCEPT LARGE TARGETS`，论文必须写明。
4. PT 和 QT 都不高于 B，就停止这条路线，转向 FDR+LQE。
5. 只有 QT 通过时，要补 XQT 对照才能归因。

单次 AP50:95 的标准差约 0.33，两个 seed 平均差的标准误也约 0.33，因此通过后还要补第三个 seed。

## 6. 测试

```bash
python -m unittest PhaseSplit_Suite.tests.test_core PhaseSplit_Suite.tests.test_rules -v
```

其中一项把 PSC 的权重填入原生 R18 的卷积，验证两者在两个相位上的输出一致。
